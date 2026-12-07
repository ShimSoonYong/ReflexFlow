"""Unit and integration tests for CPU compressors, LatentCoFlowPolicy, Async runtime, and VLA token compression."""

from __future__ import annotations

import torch

from robot_intel.coflow.async_runtime import HeterogeneousCoFlowController
from robot_intel.coflow.cpu_compressor import (
    AsymmetricCompressorModel,
    CPUCompressorConfig,
    DeployedCPUEncoder,
    LatentPacket,
    build_raw_cpu_encoder,
    dequantize_flat_int8,
    quantize_flat_int8,
)
from robot_intel.coflow.inference import CoFlowInferConfig
from robot_intel.coflow.latent_policy import LatentCoFlowConfig, LatentCoFlowPolicy
from robot_intel.coflow.vla_cpu_compress import compress_visual_tokens_training_free


def test_training_free_and_learned_cpu_compressors_shapes_and_bytes() -> None:
    img = torch.rand(2, 3, 96, 96)
    for arch in ("tf_dct", "tf_haar", "tf_frozen_r18", "naive_mse_ae", "coord_ae", "coflow_zip"):
        cfg = CPUCompressorConfig(
            arch=arch,
            image_size=(96, 96),
            num_kp=48,
            num_tokens=8,
            token_dim=64,
            global_dim=64,
            latent_dtype="fp16",
        )
        enc = build_raw_cpu_encoder(cfg, pretrained_r18=False)
        dep = DeployedCPUEncoder(enc, cfg, precision="fp32")
        pkt = dep.encode(img)
        assert pkt.kp_xy.shape == (2, 48, 2)
        assert pkt.feat_tokens.shape == (2, 8, 64)
        assert pkt.global_vec.shape == (2, 64)
        assert pkt.to_flat().shape == (2, cfg.flat_dim)
        assert cfg.packet_bytes("fp16") == 672 * 2
        assert cfg.packet_bytes("int8") == 672 + 12
        assert cfg.compression_ratio("fp16") > 20.0


def test_asymmetric_decoder_stripped_on_export() -> None:
    cfg = CPUCompressorConfig(
        arch="coflow_zip",
        image_size=(96, 96),
        state_dim=2,
        action_dim=2,
        w_rec_l1=1.0,
        w_sobel_edge=0.5,
        w_inv_dyn=1.0,
        w_fwd_dyn=0.5,
        w_kd_r18=0.0,
    )
    model = AsymmetricCompressorModel(cfg)
    img_t = torch.rand(4, 3, 96, 96)
    img_n = torch.rand(4, 3, 96, 96)
    st_t = torch.randn(4, 2)
    act_seq = torch.randn(4, 4, 2)

    loss, stats = model.compute_stage_a_loss(img_t, img_n, st_t, act_seq)
    assert torch.isfinite(loss)
    loss.backward()
    assert "rec_l1" in stats and "sobel" in stats and "inv_dyn" in stats and "fwd_dyn" in stats

    total_stage_a = sum(p.numel() for p in model.parameters())
    deployed = model.export_cpu_encoder(precision="fp32")
    deployed_params = sum(p.numel() for p in deployed.encoder.parameters())
    # Decoder + InvDyn + FwdDyn must be completely stripped!
    assert deployed_params < total_stage_a * 0.25
    sd_keys = list(deployed.encoder.state_dict().keys())
    assert not any("decoder" in k or "inv_dyn" in k or "fwd_dyn" in k or "teacher" in k for k in sd_keys)


def test_int8_latent_quantization_roundtrip_error_bounded() -> None:
    x = torch.randn(16, 672) * 0.5
    q, sc = quantize_flat_int8(x)
    assert q.dtype == torch.int8
    assert sc.dtype == torch.float16
    recon = dequantize_flat_int8(q, sc)
    max_err = (x - recon).abs().max().item()
    assert max_err < 0.03


def test_latent_coflow_policy_zero_vision_vram_and_sampling() -> None:
    lcfg = LatentCoFlowConfig(
        num_kp=48, num_tokens=8, token_dim=64, global_dim=64,
        state_dim=14, action_dim=14, n_obs_steps=4, horizon=64, n_action_steps=50,
        d_model=256, n_heads=8, n_layers=6,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    pol = LatentCoFlowPolicy(lcfg).to(device)
    assert not hasattr(pol, "vision_encoder")
    opt = torch.optim.AdamW(pol.parameters(), lr=3e-4)

    lat = torch.randn(64, 4, lcfg.flat_latent_dim, device=device)
    st = torch.randn(64, 4, 14, device=device)
    act = torch.randn(64, 64, 14, device=device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        loss, stats = pol.compute_loss(lat, st, act)
    loss.backward()
    opt.step()
    assert torch.isfinite(loss) and stats["loss"] > 0.0

    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / 1e6
        # Must stay well below 800 MB even at bs=64, T_obs=4 (vs 17.66 GB bare GPU at 480p!)
        assert peak_mb < 800.0, f"Unexpectedly high LatentCoFlow VRAM: {peak_mb:.1f} MB"

    pol.eval()
    cands = pol.sample_candidates(lat[:1], st[:1], num_candidates=8, num_steps=2, solver="midpoint")
    assert cands.shape == (8, 64, 14)


def test_heterogeneous_sync_and_async_controller_parity() -> None:
    ccfg = CPUCompressorConfig(arch="tf_dct", image_size=(96, 96), latent_dtype="fp16")
    enc = DeployedCPUEncoder(build_raw_cpu_encoder(ccfg), ccfg, precision="fp32")
    lcfg = LatentCoFlowConfig(
        num_kp=48, num_tokens=8, token_dim=64, global_dim=64,
        state_dim=2, action_dim=2, n_obs_steps=2, horizon=16, n_action_steps=8,
        d_model=64, n_heads=4, n_layers=2,
    )
    pol = LatentCoFlowPolicy(lcfg).eval()
    icfg = CoFlowInferConfig(num_candidates=4, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, num_steps=2, solver="euler")

    img = torch.rand(1, 3, 96, 96)
    st = torch.randn(1, 2)

    ctrl_sync = HeterogeneousCoFlowController(enc, pol, icfg, mode="sync_cpu_gpu")
    ctrl_async = HeterogeneousCoFlowController(enc, pol, icfg, mode="async_pipelined")
    try:
        g1 = torch.Generator().manual_seed(7)
        g2 = torch.Generator().manual_seed(7)
        a_sync = ctrl_sync.select_action(img, st, generator=g1)
        ctrl_async.submit_async_frame(img)
        a_async = ctrl_async.select_action(img, st, generator=g2)
        assert a_sync.shape == (1, 2)
        assert torch.allclose(a_sync, a_async, atol=1e-5)
        tel = ctrl_async.telemetry_summary()
        assert tel["compression_ratio"] > 20.0
    finally:
        ctrl_sync.close()
        ctrl_async.close()


def test_vla_training_free_token_compression_methods() -> None:
    toks = torch.randn(2, 64, 960)
    for method, keep, expected_n in [
        ("none", 1.0, 64),
        ("spatial_pool", 0.25, 16),
        ("tome", 0.5, 32),
        ("tome", 0.25, 16),
        ("salience_merge", 0.5, 32),
        ("salience_merge", 0.25, 16),
        ("svd_r16", 1.0, 64),
        ("svd_r8", 1.0, 64),
    ]:
        out = compress_visual_tokens_training_free(toks, method=method, keep_ratio=keep)
        assert out.shape == (2, expected_n, 960), f"{method} {keep} -> {out.shape}"
        assert torch.isfinite(out).all()
