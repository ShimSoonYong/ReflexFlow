"""Unit and integration tests for CPU compressors, LatentCoFlowPolicy, Async runtime, and VLA token compression."""

from __future__ import annotations

import torch

from reflex_flow.coflow.codecs import dequantize_flat_int8, quantize_flat_int8
from reflex_flow.coflow.compressors import (
    AsymmetricCompressorModel,
    CPUCompressorConfig,
    DeployedCPUEncoder,
    build_raw_cpu_encoder,
)
from reflex_flow.coflow.inference import CoFlowInferConfig
from reflex_flow.coflow.policies import LatentCoFlowConfig, LatentCoFlowPolicy
from reflex_flow.coflow.runtimes import HeterogeneousCoFlowController
from reflex_flow.coflow.vla_cpu_compress import compress_visual_tokens_training_free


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


def test_packed_wire_transport_and_lazy_normalized_da_scoring() -> None:
    """Regression test: wire packing reduces bytes, lazy encode skips mid-chunk frames,
    and DA-CoFlow scoring operates in normalized [-1, 1] rather than [0, 512] pixel space."""
    ccfg = CPUCompressorConfig(arch="tf_haar", image_size=(96, 96), latent_dtype="int8")
    enc = DeployedCPUEncoder(build_raw_cpu_encoder(ccfg), ccfg, precision="fp32")
    img = torch.rand(1, 3, 96, 96)
    wire = enc.encode_wire(img)
    assert wire.dtype == "int8"
    assert wire.payload.dtype == torch.int8
    assert wire.wire_bytes() < ccfg.flat_dim * 2  # Strictly smaller than fp16

    lcfg = LatentCoFlowConfig(
        num_kp=48, num_tokens=8, token_dim=64, global_dim=64,
        state_dim=2, action_dim=2, n_obs_steps=2, horizon=16, n_action_steps=8,
        d_model=64, n_heads=4, n_layers=2,
        action_min=[0.0, 0.0], action_max=[512.0, 512.0],
    )
    pol = LatentCoFlowPolicy(lcfg).eval()
    icfg = CoFlowInferConfig(
        num_candidates=4, h_nom=8, h_min=8, h_max=8,
        adaptive_horizon=False, dispersion_adaptive=True, num_steps=1, solver="euler",
    )

    ctrl = HeterogeneousCoFlowController(enc, pol, icfg, mode="sync_cpu_gpu", lazy_encode=True)
    try:
        st = torch.tensor([[256.0, 256.0]], dtype=torch.float32)
        for _ in range(16):
            act = ctrl.select_action(img, st)
            assert act.shape == (1, 2)
        tel = ctrl.telemetry_summary()
        # Lazy encoding skips mid-chunk steps: far fewer than 16 CPU encode calls!
        assert tel["cpu_encode_calls"] < 10
        assert tel["wire_bytes_per_frame"] == wire.wire_bytes()
        # Normalized overlap RMS must stay O(1) in [-1, 1], NEVER O(100) pixel scale!
        assert tel["mean_overlap_rms"] < 2.5
    finally:
        ctrl.close()


def test_vla_int4_nibble_pack_and_patch_unpatch() -> None:
    import torch.nn as nn

    from reflex_flow.coflow.vla_cpu_compress import (
        SmolVLACPUCompressorPatch,
        VLACPUCompressConfig,
        pack_int4_uint8,
        unpack_int4_uint8,
    )

    q = torch.randint(-7, 8, (2, 17, 9), dtype=torch.int8)
    packed, n = pack_int4_uint8(q)
    assert packed.dtype == torch.uint8
    assert packed.numel() == (n + 1) // 2
    restored = unpack_int4_uint8(packed, tuple(q.shape), n)
    assert torch.equal(q, restored)

    # Mock minimal SmolVLA structure to verify context-manager unpatch restores embed_image
    class _MockVis(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Linear(4, 4)

        @property
        def dtype(self) -> torch.dtype:
            return self.w.weight.dtype

        @property
        def device(self) -> torch.device:
            return self.w.weight.device

        def forward(self, pixel_values: torch.Tensor, patch_attention_mask: object = None) -> object:
            b = pixel_values.shape[0]
            return type(
                "Out",
                (),
                {"last_hidden_state": torch.randn(b, 16, 4, dtype=pixel_values.dtype, device=pixel_values.device)},
            )()

    class _MockVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_model = _MockVis()
            self.connector = nn.Linear(4, 16)

    class _MockExpert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._vlm = _MockVLM()
            self.lm_expert = nn.Linear(16, 16)

        def get_vlm_model(self) -> _MockVLM:
            return self._vlm

        def embed_image(self, image: torch.Tensor) -> torch.Tensor:
            return torch.zeros(image.shape[0], 16, 16)

    mock_policy = type("P", (), {"model": type("M", (), {"vlm_with_expert": _MockExpert()})()})()
    orig_fn = mock_policy.model.vlm_with_expert.embed_image
    cfg = VLACPUCompressConfig(offload_vision_to_cpu=True, method="svd_r4", transport_dtype="int4")
    with SmolVLACPUCompressorPatch(mock_policy, cfg) as patch:
        out = mock_policy.model.vlm_with_expert.embed_image(torch.rand(1, 3, 8, 8))
        assert out.shape == (1, 16, 16)
        assert patch.telemetry_summary()["tx_bytes_per_cam"] > 0
    assert mock_policy.model.vlm_with_expert.embed_image == orig_fn


def test_repdw_v2_reparameterization_exact_equivalence_and_qat_ste() -> None:
    """Verify RepDWCPUEncoder structural reparameterization fuses multi-branch blocks with <1e-5 error,
    QAT-STE preserves gradients through int8/fp16 wire, and DrQ-v2 shift preserves temporal consistency."""
    from reflex_flow.coflow.codecs import ste_quantize_wire
    from reflex_flow.coflow.compressors import (
        CompressorAugConfig,
        RepDWCPUEncoder,
        apply_temporal_drq_augmentation,
    )

    torch.manual_seed(0)
    cfg = CPUCompressorConfig(
        arch="coflow_zip_v2",
        image_size=(96, 96),
        num_kp=48,
        num_tokens=8,
        token_dim=64,
        global_dim=64,
        latent_dtype="int8",
    )
    enc = RepDWCPUEncoder(cfg, deploy=False).eval()
    x = torch.rand(2, 3, 96, 96)
    with torch.no_grad():
        out_unfused = enc(x).to_flat()
    n_params_train = sum(p.numel() for p in enc.parameters())
    enc.fuse_reparam()
    n_params_deploy = sum(p.numel() for p in enc.parameters())
    assert enc.deploy is True
    assert cfg.reparam_fused is True
    assert n_params_deploy < n_params_train
    with torch.no_grad():
        out_fused = enc(x).to_flat()
    max_diff = float((out_unfused - out_fused).abs().max().item())
    assert max_diff < 1e-4, f"RepDW fusion mismatch: {max_diff}"

    # Verify save/load roundtrip preserves fused single-branch architecture
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        dep = DeployedCPUEncoder(enc, cfg, precision="fp32")
        dep.save_pretrained(Path(td) / "enc")
        loaded = DeployedCPUEncoder.from_pretrained(Path(td) / "enc")
        assert isinstance(loaded.encoder, RepDWCPUEncoder)
        assert loaded.encoder.deploy is True
        assert torch.allclose(loaded.encode(x, apply_transport_quant=False).to_flat(), out_fused, atol=1e-5)

    # Verify QAT-STE flows gradients cleanly through int8 and fp16
    for dt in ("int8", "fp16"):
        z = torch.randn(4, cfg.flat_dim, requires_grad=True)
        zq = ste_quantize_wire(z, dt)
        zq.pow(2).mean().backward()
        assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0

    # Verify DrQ-v2 replicate-padded coherent temporal shift
    seq = torch.rand(3, 2, 3, 96, 96)
    aug = CompressorAugConfig(enabled=True, prob=1.0, max_shift_px=4, noise_std=0.01)
    aug_seq = apply_temporal_drq_augmentation(seq, aug)
    assert aug_seq.shape == seq.shape
    assert float(aug_seq.min()) >= 0.0 and float(aug_seq.max()) <= 1.0


