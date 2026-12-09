"""Unit & integration tests for CoFlow-Zip v4 (OmniRepDW-v4, TR-DA-CoFlow, OpenVINO zero-copy, native async DeltaCodec)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from robot_intel.coflow.async_runtime import HeterogeneousCoFlowController
from robot_intel.coflow.cpu_compressor import (
    CPUCompressorConfig,
    DeployedCPUEncoder,
    OmniRepDWCPUEncoder,
    PredictiveDeltaWireCodec,
)
from robot_intel.coflow.inference import CoFlowInferConfig, select_coherent_chunk
from robot_intel.coflow.latent_policy import LatentCoFlowConfig, LatentCoFlowPolicy
from robot_intel.coflow.openvino_compressor import (
    OpenVINOExportConfig,
    export_policy_to_openvino_ir,
    export_to_openvino_ir,
    is_openvino_available,
)


@pytest.mark.parametrize("hw,expect_hires", [((96, 96), False), ((240, 320), True)])
def test_omni_repdw_v4_exact_fusion_and_resolution_adaptation(
    hw: tuple[int, int], expect_hires: bool, tmp_path: Path
) -> None:
    torch.manual_seed(7)
    cfg = CPUCompressorConfig(
        arch="coflow_zip_v4",
        image_size=hw,
        num_kp=48,
        num_tokens=8,
        token_dim=64,
        global_dim=64,
        latent_dtype="int8",
    )
    enc = OmniRepDWCPUEncoder(cfg, deploy=False).eval()
    assert enc.use_hires_kp is expect_hires
    assert hasattr(enc, "static_coords")

    x = torch.rand(2, 3, hw[0], hw[1])
    with torch.inference_mode():
        out_unfused = enc(x).to_flat()
    params_before = sum(p.numel() for p in enc.parameters())
    enc.fuse_reparam()
    params_after = sum(p.numel() for p in enc.parameters())
    assert params_after < params_before
    with torch.inference_mode():
        out_fused = enc(x).to_flat()

    max_diff = float((out_unfused - out_fused).abs().max().item())
    assert max_diff < 1e-4, f"OmniRepDW fusion mismatch: {max_diff}"

    dep = DeployedCPUEncoder(enc, cfg, precision="fp32")
    dep.save_pretrained(tmp_path / "omni_enc")
    reloaded = DeployedCPUEncoder.from_pretrained(tmp_path / "omni_enc")
    with torch.inference_mode():
        out_reload = reloaded.encode(x, apply_transport_quant=False).to_flat()
    assert float((out_fused - out_reload).abs().max().item()) < 1e-5


def test_latent_policy_v4_grouped_kp_accel_and_horizon_decay(tmp_path: Path) -> None:
    torch.manual_seed(11)
    cfg = LatentCoFlowConfig(
        num_kp=48,
        num_tokens=8,
        token_dim=64,
        global_dim=64,
        state_dim=2,
        action_dim=2,
        n_obs_steps=4,
        horizon=16,
        n_action_steps=4,
        d_model=64,
        n_heads=4,
        n_layers=2,
        use_meanflow=True,
        kp_groups=8,
        use_accel_tokens=True,
        action_horizon_decay=0.95,
        use_identity_latent_norm=True,
    )
    pol = LatentCoFlowPolicy(cfg)
    lat = torch.randn(3, 4, cfg.flat_latent_dim)
    st = torch.randn(3, 4, 2)
    act = torch.randn(3, 16, 2)
    loss, stats = pol.compute_loss(lat, st, act)
    assert torch.isfinite(loss)
    assert stats["loss"] > 0.0

    # Save & reload backward/forward compat check
    pol.save_pretrained(tmp_path / "pol_v4")
    reloaded = LatentCoFlowPolicy.from_pretrained(tmp_path / "pol_v4", device="cpu")
    g1 = torch.Generator().manual_seed(0)
    g2 = torch.Generator().manual_seed(0)
    c1 = pol.eval().sample_candidates(lat[:1], st[:1], num_candidates=4, num_steps=1, solver="euler", generator=g1)
    c2 = reloaded.sample_candidates(lat[:1], st[:1], num_candidates=4, num_steps=1, solver="euler", generator=g2)
    assert c1.shape == (4, 16, 2)
    assert float((c1 - c2).abs().max().item()) < 1e-5


def test_trust_region_coherent_blending_preserves_modes() -> None:
    # Mode A centered at +0.50 (4 slightly noisy samples), Mode B far away at -0.50 (4 samples)
    # Previous overlap tail is near +0.50 -> Mode A MUST be selected and Mode B MUST be excluded!
    mode_a = torch.tensor(
        [
            [[0.50, 0.50]] * 8,
            [[0.52, 0.48]] * 8,
            [[0.49, 0.51]] * 8,
            [[0.51, 0.49]] * 8,
        ],
        dtype=torch.float32,
    )
    mode_b = torch.full((4, 8, 2), -0.50, dtype=torch.float32)
    cands = torch.cat([mode_a, mode_b], dim=0)
    prev = torch.full((8, 2), 0.50, dtype=torch.float32)

    cfg = CoFlowInferConfig(
        num_candidates=8,
        h_nom=4,
        h_min=4,
        h_max=4,
        adaptive_horizon=False,
        dispersion_adaptive=True,
        blend_steps=0,
        trust_region_radius=0.08,
        trust_region_temp=0.05,
    )
    chosen, h_exec, diag = select_coherent_chunk(cands, prev, cfg)
    assert h_exec == 4
    assert diag["tr_members"] == 4.0, f"Expected strictly 4 Mode-A members, got {diag['tr_members']}"
    assert float((chosen - 0.50).abs().max().item()) < 0.025


@pytest.mark.skipif(not is_openvino_available(), reason="OpenVINO not installed")
def test_openvino_v4_zero_copy_native_async_deltacodec_and_multistep_policy(tmp_path: Path) -> None:
    torch.manual_seed(19)
    comp_cfg = CPUCompressorConfig(
        arch="coflow_zip_v4",
        image_size=(96, 96),
        num_kp=48,
        num_tokens=8,
        token_dim=64,
        global_dim=64,
        latent_dtype="int8",
    )
    enc = OmniRepDWCPUEncoder(comp_cfg, deploy=False).eval()
    enc.fuse_reparam()
    dep = DeployedCPUEncoder(enc, comp_cfg, precision="fp32")

    ov_enc, emeta = export_to_openvino_ir(
        dep,
        tmp_path / "ov_omni_v4",
        OpenVINOExportConfig(
            device="CPU",
            precision="bf16",
            core_type="PCORE_ONLY",
            num_threads=4,
            cache_dir=str(tmp_path / "ov_cache"),
        ),
    )
    assert emeta["cosine_sim_vs_pt"] > 0.999

    pol_cfg = LatentCoFlowConfig(
        num_kp=48,
        num_tokens=8,
        token_dim=64,
        global_dim=64,
        state_dim=2,
        action_dim=2,
        n_obs_steps=4,
        horizon=16,
        n_action_steps=4,
        d_model=64,
        n_heads=4,
        n_layers=2,
        use_meanflow=True,
        kp_groups=8,
        use_accel_tokens=True,
    )
    pol = LatentCoFlowPolicy(pol_cfg).eval()
    ov_pol, pmeta = export_policy_to_openvino_ir(
        pol,
        tmp_path / "ov_pol_v4",
        OpenVINOExportConfig(
            device="CPU",
            precision="fp32",
            core_type="PCORE_ONLY",
            num_threads=4,
            protect_keypoint_head=False,
            cache_dir=str(tmp_path / "ov_cache"),
        ),
        num_candidates=4,
        num_steps=2,
        solver="euler",
    )
    assert pmeta["max_abs_err_vs_pt"] < 1e-3

    # Native C++ OpenVINO async + PredictiveDeltaWireCodec + TR-DA-CoFlow end-to-end
    dcodec = PredictiveDeltaWireCodec(flat_dim=comp_cfg.flat_dim, gop_size=4, p_dtype="int4")
    icfg = CoFlowInferConfig(
        num_candidates=4,
        h_nom=4,
        h_min=4,
        h_max=4,
        adaptive_horizon=False,
        dispersion_adaptive=True,
        trust_region_radius=0.08,
        num_steps=2,
        solver="euler",
    )
    ctrl = HeterogeneousCoFlowController(
        ov_enc, ov_pol, icfg, mode="async_pipelined", cpu_threads=4, delta_codec=dcodec
    )
    assert ctrl._use_native_ov_async is True
    try:
        ctrl.reset()
        for step in range(6):
            img = torch.rand(1, 3, 96, 96)
            st = torch.zeros(1, 2)
            if step > 0:
                ctrl.submit_async_frame(img)
            act = ctrl.select_action(img, st)
            assert act.shape == (1, 2)
            assert torch.isfinite(act).all()
        tel = ctrl.telemetry_summary()
        assert tel["delta_codec"]["p_frames"] >= 1
    finally:
        ctrl.close()
