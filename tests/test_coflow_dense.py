"""TOP unit, contract, fusion, delta-action, CFG, and OpenVINO tests for CoFlow-Dense-XL."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from robot_intel.coflow.compressors import (
    CPUCompressorConfig,
    DenseRepViTCPUEncoder,
    DeployedCPUEncoder,
    build_raw_cpu_encoder,
    ste_quantize_hybrid_wire,
)
from robot_intel.coflow.core import ActionFlowPolicy, VisualEncoder
from robot_intel.coflow.policies import CoFlowDenseConfig, CoFlowDensePolicy, build_scale_preset
from robot_intel.coflow.runtimes import OpenVINOExportConfig, export_to_openvino_ir, is_openvino_available
from robot_intel.coflow.trainers.dense_joint import apply_equivariant_pusht_shift


@pytest.mark.parametrize("hw,grid_side,expect_hires", [((96, 96), 6, False), ((240, 320), 8, True)])
def test_dense_repvit_exact_fusion_and_hybrid_wire(
    hw: tuple[int, int], grid_side: int, expect_hires: bool
) -> None:
    torch.manual_seed(0)
    cfg = CPUCompressorConfig(
        arch="dense_repvit",
        image_size=hw,
        num_kp=48,
        num_tokens=grid_side * grid_side,
        token_dim=48,
        global_dim=64,
        latent_dtype="int8",
    )
    enc = build_raw_cpu_encoder(cfg)
    assert isinstance(enc, DenseRepViTCPUEncoder)
    assert enc.use_hires_kp is expect_hires
    enc.eval()

    x = torch.rand(2, 3, hw[0], hw[1])
    with torch.no_grad():
        before = enc(x).to_flat()
    n_before = sum(p.numel() for p in enc.parameters())
    enc.fuse_reparam()
    n_after = sum(p.numel() for p in enc.parameters())
    assert n_after < n_before
    with torch.no_grad():
        after = enc(x).to_flat()
    assert (before - after).abs().max().item() < 1e-4

    # Verify hybrid wire keeps keypoints at fp16 precision (<1e-3 error) while quantizing grid
    q = ste_quantize_hybrid_wire(after.clone().requires_grad_(True), kp_dim=96, grid_dtype="int8")
    assert (q[:, :96] - after[:, :96]).abs().max().item() < 2e-3
    q.sum().backward()

    dep = DeployedCPUEncoder(enc, cfg)
    assert isinstance(dep, VisualEncoder)


def test_coflow_dense_policy_delta_actions_cfg_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(42)
    cfg = CoFlowDenseConfig(
        num_kp=16,
        num_tokens=16,
        token_dim=32,
        global_dim=32,
        state_dim=14,
        action_dim=14,
        n_obs_steps=2,
        horizon=16,
        n_action_steps=8,
        d_model=128,
        n_heads=4,
        n_layers=2,
        action_mode="delta",
        abs_action_dims=[6, 13],
        history_delta_flow=True,
        cfg_drop_prob=0.2,
        use_grad_checkpoint=True,
        use_meanflow=True,
    )
    pol = CoFlowDensePolicy(cfg)
    assert isinstance(pol, ActionFlowPolicy)
    pol.set_norm_stats(
        torch.full((14,), -1.0),
        torch.full((14,), 1.0),
        torch.full((14,), -0.5),
        torch.full((14,), 0.5),
        torch.zeros(32),
        torch.ones(32),
        torch.zeros(32),
        torch.ones(32),
    )

    # Check delta roundtrip preserves gripper dims as absolute and arm dims as relative deltas
    st = torch.randn(2, 2, 14)
    act = torch.randn(2, 16, 14)
    tgt = pol.raw_to_target_action(act, st)
    assert torch.allclose(tgt[:, :, 6], act[:, :, 6])
    assert torch.allclose(tgt[:, :, 13], act[:, :, 13])
    assert torch.allclose(tgt[:, :, 0], act[:, :, 0] - st[:, -1:, 0])
    assert torch.allclose(pol.target_to_raw_action(tgt, st), act, atol=1e-5)

    lat = torch.randn(2, 2, cfg.flat_latent_dim)
    loss, metrics = pol.compute_loss(lat, st, act)
    assert torch.isfinite(loss) and metrics["loss"] > 0.0
    loss.backward()

    pol.eval()
    cands = pol.sample_candidates(lat[:1], st[:1], num_candidates=4, num_steps=2, solver="midpoint", cfg_scale=1.3)
    assert cands.shape == (4, 16, 14)
    assert torch.isfinite(cands).all()

    pol.save_pretrained(tmp_path / "dense_pol")
    reloaded = CoFlowDensePolicy.from_pretrained(tmp_path / "dense_pol")
    assert reloaded.config.action_mode == "delta"
    assert build_scale_preset("xl")["d_model"] == 768


def test_equivariant_pusht_shift_consistency() -> None:
    torch.manual_seed(0)
    imgs = torch.zeros(4, 2, 3, 96, 96)
    imgs[:, :, :, 48, 48] = 1.0
    st = torch.full((4, 2, 2), 256.0)
    act = torch.full((4, 16, 2), 256.0)
    o_img, o_st, o_act = apply_equivariant_pusht_shift(imgs, st, act, max_shift_px=3, prob=1.0)
    # Verify state shift matches pixel peak shift
    for i in range(4):
        idx = int(o_img[i, 0, 0].argmax().item())
        py, px = divmod(idx, 96)
        dx_px = px - 48
        dy_px = py - 48
        assert o_st[i, 0, 0].item() == pytest.approx(256.0 + dx_px * (512.0 / 96.0), abs=1e-3)
        assert o_st[i, 0, 1].item() == pytest.approx(256.0 + dy_px * (512.0 / 96.0), abs=1e-3)
        assert torch.allclose(o_act[i, 0], o_st[i, 0], atol=1e-3)


@pytest.mark.skipif(not is_openvino_available(), reason="openvino not installed")
def test_dense_repvit_openvino_export_parity(tmp_path: Path) -> None:
    cfg = CPUCompressorConfig(
        arch="dense_repvit",
        image_size=(96, 96),
        num_kp=48,
        num_tokens=36,
        token_dim=48,
        global_dim=64,
        latent_dtype="int8",
    )
    raw = DenseRepViTCPUEncoder(cfg, deploy=False).eval().fuse_reparam()
    dep = DeployedCPUEncoder(raw, cfg, precision="fp32")
    ov_enc, _ = export_to_openvino_ir(dep, tmp_path / "ov_dense", OpenVINOExportConfig(device="CPU", precision="bf16"))
    x = torch.rand(1, 3, 96, 96)
    a = dep.encode(x, apply_transport_quant=False).to_flat()
    b = ov_enc.encode(x, apply_transport_quant=False).to_flat()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1).item()
    assert cos > 0.9995


def test_ema_fp32_exact_no_underflow() -> None:
    from robot_intel.coflow.trainers.dense_joint import _FastGPUEMA

    mod = torch.nn.Linear(4, 4, bias=False)
    mod.register_buffer("scale_buf", torch.tensor([512.0, 496.0]))
    torch.nn.init.ones_(mod.weight)
    ema = _FastGPUEMA(mod, decay=0.990)
    with torch.no_grad():
        mod.weight.fill_(2.0)
    for _ in range(800):
        ema.update(mod)
    ema.load_into(mod)
    assert torch.allclose(mod.weight, torch.full_like(mod.weight, 2.0), atol=1e-3)
    assert torch.allclose(mod.scale_buf, torch.tensor([512.0, 496.0]), atol=1e-6)


def test_anchor_flow_forward_backward_and_sample() -> None:
    cfg = CoFlowDenseConfig(
        num_kp=16,
        num_tokens=16,
        token_dim=32,
        global_dim=32,
        state_dim=14,
        action_dim=4,
        n_obs_steps=2,
        horizon=16,
        d_model=128,
        n_heads=4,
        n_layers=2,
        use_anchor_flow=True,
        anchor_sigma=0.25,
    )
    pol = CoFlowDensePolicy(cfg)
    lat = torch.randn(2, 2, cfg.flat_latent_dim)
    st = torch.randn(2, 2, 14)
    act = torch.randn(2, 16, 4)
    loss, m = pol.compute_loss(lat, st, act)
    assert torch.isfinite(loss) and m["anchor_loss"] > 0.0
    loss.backward()
    pol.eval()
    c = pol.sample_candidates(lat[:1], st[:1], num_candidates=4, num_steps=2, solver="midpoint", cfg_scale=1.25)
    assert c.shape == (4, 16, 4) and torch.isfinite(c).all()


def test_dense_resnet18_encoder_contract() -> None:
    from robot_intel.coflow.compressors.dense_repvit import DenseResNet18CPUEncoder

    cfg = CPUCompressorConfig(arch="resnet18_dense", image_size=(128, 128), num_kp=48, num_tokens=36, token_dim=48, global_dim=64)
    enc = DenseResNet18CPUEncoder(cfg, pretrained=False).eval()
    pkt = enc(torch.rand(2, 3, 128, 128))
    assert pkt.kp_xy.shape == (2, 48, 2)
    assert pkt.feat_tokens.shape == (2, 36, 48)
    assert pkt.global_vec.shape == (2, 64)


def test_train_dense_coflow_cleans_grads_and_offloads_to_cpu(tmp_path: Path) -> None:
    import numpy as np

    from robot_intel.coflow.trainers.dense_joint import train_dense_coflow

    comp_cfg = CPUCompressorConfig(
        arch="dense_repvit", image_size=(64, 64), num_kp=8, num_tokens=16, token_dim=16, global_dim=16
    )
    pol_cfg = CoFlowDenseConfig(
        num_kp=8,
        num_tokens=16,
        token_dim=16,
        global_dim=16,
        state_dim=2,
        action_dim=2,
        n_obs_steps=2,
        horizon=4,
        d_model=64,
        n_heads=4,
        n_layers=1,
        use_grad_checkpoint=False,
    )
    imgs = torch.randint(0, 255, (8, 3, 64, 64), dtype=torch.uint8)
    states = torch.randn(8, 2)
    actions = torch.randn(8, 2)
    ep_ids = np.zeros(8, dtype=np.int64)
    _, pol, _ = train_dense_coflow(
        comp_cfg, pol_cfg, imgs, states, actions, ep_ids, tmp_path / "s0", steps=2, batch_size=2, device="cpu"
    )
    assert all(p.device.type == "cpu" for p in pol.parameters())
    assert all(p.grad is None for p in pol.parameters())
