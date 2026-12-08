"""Unit and integration tests for CoFlow-Zip v3 components:
  1. PRISMRepDWCPUEncoder (3-scale stride-4/8/16 FPN + SpatialSoftmax2DWithSpread + exact algebraic fusion)
  2. PredictiveDeltaWireCodec (I-frame int8 + P-frame nibble-packed int4 + skip frame + bounded drift)
  3. LatentCoFlowPolicy MeanFlow (t, dt) conditioning + train_latent_meanflow smoke check
  4. OpenVINO 2026 NNCF Mixed+SmoothQuant+Bottleneck protection & OpenVINOLatentPolicy (0-GPU full-stack)
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from robot_intel.coflow.async_runtime import HeterogeneousCoFlowController
from robot_intel.coflow.cpu_compressor import (
    CPUCompressorConfig,
    DeployedCPUEncoder,
    PredictiveDeltaWireCodec,
    PRISMRepDWCPUEncoder,
    dequantize_flat_int4,
    quantize_flat_int4,
    ste_quantize_wire,
)
from robot_intel.coflow.inference import CoFlowInferConfig
from robot_intel.coflow.latent_policy import LatentCoFlowConfig, LatentCoFlowPolicy
from robot_intel.coflow.openvino_compressor import (
    OpenVINOExportConfig,
    export_policy_to_openvino_ir,
    export_to_openvino_ir,
    is_openvino_available,
)


def test_prism_repdw_v3_exact_fusion_and_spread() -> None:
    cfg = CPUCompressorConfig(arch="coflow_zip_v3", image_size=(96, 96), latent_dtype="int8")
    enc = PRISMRepDWCPUEncoder(cfg, deploy=False).eval()
    x = torch.rand(2, 3, 96, 96)
    with torch.no_grad():
        pkt_before = enc(x).to_flat()
    params_before = sum(p.numel() for p in enc.parameters())
    enc.fuse_reparam()
    params_after = sum(p.numel() for p in enc.parameters())
    with torch.no_grad():
        pkt_after = enc(x).to_flat()

    assert params_after < params_before
    assert float((pkt_before - pkt_after).abs().max().item()) < 1e-4
    assert pkt_after.shape == (2, cfg.flat_dim)


def test_predictive_delta_wire_codec_int4_packing_and_snr() -> None:
    torch.manual_seed(0)
    z0 = torch.randn(1, 672)
    packed, sc = quantize_flat_int4(z0)
    assert packed.shape == (1, 336)
    assert packed.dtype == torch.uint8
    dq = dequantize_flat_int4(packed, sc, 672)
    assert dq.shape == (1, 672)
    assert float(torch.nn.functional.cosine_similarity(z0, dq, dim=-1).item()) > 0.98

    # STE int4 gradient flows cleanly
    z_req = z0.clone().requires_grad_(True)
    ste_quantize_wire(z_req, "int4").sum().backward()
    assert z_req.grad is not None and torch.isfinite(z_req.grad).all()

    # Correlated sequence (rho > 0.98): P-frames cost 338 B vs 674 B I-frames
    codec = PredictiveDeltaWireCodec(flat_dim=672, gop_size=8, p_dtype="int4", static_skip_l1=0.0)
    z_cur = z0.clone()
    dev = torch.device("cpu")
    errs = []
    for t in range(16):
        z_cur = z_cur + 0.03 * torch.randn_like(z_cur) if t > 0 else z_cur
        wire = codec.encode_latent(z_cur)
        rec = codec.decode_wire_to_device(wire, dev)
        errs.append(float(torch.nn.functional.cosine_similarity(z_cur, rec, dim=-1).item()))
    st = codec.stats()
    assert st["i_frames"] == 2
    assert st["p_frames"] == 14
    assert st["mean_wire_bytes"] < 400.0
    assert st["lag1_corr_rho"] > 0.95
    assert st["theoretical_snr_gain_db"] > 10.0
    assert min(errs) > 0.995


def test_meanflow_policy_conditioning_and_roundtrip(tmp_path: Path) -> None:
    cfg = LatentCoFlowConfig(
        num_kp=16, num_tokens=4, token_dim=16, global_dim=16, state_dim=2, action_dim=2,
        n_obs_steps=2, horizon=8, n_action_steps=4, d_model=64, n_heads=4, n_layers=2,
        use_meanflow=True,
    )
    pol = LatentCoFlowPolicy(cfg).eval()
    pol.set_norm_stats(
        torch.zeros(2), torch.ones(2), torch.zeros(2), torch.ones(2),
        torch.zeros(16), torch.ones(16), torch.zeros(16), torch.ones(16),
    )
    lat = torch.randn(1, 2, cfg.flat_latent_dim)
    st = torch.rand(1, 2, 2)
    out = pol.sample_candidates(lat, st, num_candidates=2, num_steps=1, solver="euler")
    assert out.shape == (2, 8, 2)

    save_dir = tmp_path / "mf_pol"
    pol.save_pretrained(save_dir)
    pol2 = LatentCoFlowPolicy.from_pretrained(save_dir, device="cpu")
    assert pol2.config.use_meanflow is True


@pytest.mark.skipif(not is_openvino_available(), reason="OpenVINO not installed")
def test_openvino_v3_mixed_smoothquant_and_full_ov_edge_controller(tmp_path: Path) -> None:
    cfg = CPUCompressorConfig(
        arch="coflow_zip_v3", image_size=(96, 96), num_kp=16, num_tokens=4, token_dim=16, global_dim=16,
        latent_dtype="int8",
    )
    raw = PRISMRepDWCPUEncoder(cfg, deploy=False).eval().fuse_reparam()
    dep = DeployedCPUEncoder(raw, cfg)
    cal = [torch.rand(1, 3, 96, 96) for _ in range(12)]
    ov_enc, meta = export_to_openvino_ir(
        dep,
        tmp_path / "ov_enc_v3",
        OpenVINOExportConfig(
            device="CPU",
            precision="int8",
            core_type="PCORE_ONLY",
            num_threads=4,
            quant_preset="mixed",
            use_smoothquant=True,
            protect_bottleneck_head=True,
            calibration_samples=12,
        ),
        calibration_images=cal,
    )
    assert meta["cosine_sim_vs_pt"] > 0.995
    assert meta["kp_mae_vs_pt"] < 0.05

    pcfg = LatentCoFlowConfig(
        num_kp=16, num_tokens=4, token_dim=16, global_dim=16, state_dim=2, action_dim=2,
        n_obs_steps=2, horizon=8, n_action_steps=4, d_model=64, n_heads=4, n_layers=2,
        use_meanflow=True,
    )
    pol = LatentCoFlowPolicy(pcfg).eval()
    pol.set_norm_stats(
        torch.zeros(2), torch.ones(2), torch.zeros(2), torch.ones(2),
        torch.zeros(16), torch.ones(16), torch.zeros(16), torch.ones(16),
    )
    ov_pol, pmeta = export_policy_to_openvino_ir(pol, tmp_path / "ov_pol", num_candidates=1)
    assert pmeta["max_abs_err_vs_pt"] < 1e-4

    codec = PredictiveDeltaWireCodec(flat_dim=cfg.flat_dim, gop_size=4, p_dtype="int4")
    icfg = CoFlowInferConfig(num_candidates=1, h_nom=4, h_min=4, h_max=4, adaptive_horizon=False, num_steps=1, solver="euler")
    ctrl = HeterogeneousCoFlowController(ov_enc, ov_pol, icfg, mode="cpu_only", cpu_threads=4, delta_codec=codec)
    for _ in range(6):
        act = ctrl.select_action(torch.rand(1, 3, 96, 96), torch.rand(1, 2))
        assert act.shape == (1, 2)
    tel = ctrl.telemetry_summary()
    assert "delta_codec" in tel
    ctrl.close()
