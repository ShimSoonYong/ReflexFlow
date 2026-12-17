"""Contract, OpenVINO parity/latency, and baseline integration tests for ReflexFlow System-1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from reflex_flow.benchmarks.a2c2 import A2C2Config, A2C2ResidualPolicy
from reflex_flow.benchmarks.dual_system import _align_s2_slice
from reflex_flow.coflow.compressors import CPUCompressorConfig, DeployedCPUEncoder, build_raw_cpu_encoder
from reflex_flow.coflow.runtimes import OpenVINOExportConfig, is_openvino_available
from reflex_flow.system1 import (
    OpenVINOReflexFlowRuntime,
    ReflexFlowConfig,
    ReflexFlowPolicy,
    export_reflexflow_bundle_to_openvino,
)


def test_reflexflow_zero_init_identity_and_loss() -> None:
    cfg = ReflexFlowConfig()
    pol = ReflexFlowPolicy(cfg).eval()
    assert sum(p.numel() for p in pol.parameters()) < 6_000_000

    b = 2
    lat = torch.randn(b, cfg.n_obs_steps * cfg.n_cameras, cfg.flat_latent_dim)
    st = torch.randn(b, cfg.n_obs_steps, cfg.state_dim)
    s2 = torch.rand(b, cfg.horizon, cfg.action_dim) * 0.4 - 0.2
    mask = torch.ones(b, 1)
    delay = torch.full((b, 1), 0.5)

    # Zero-initialized residual head reproduces valid bounded S2 anchor identically
    with torch.no_grad():
        pred = pol(lat, st, s2, mask, delay)
    assert pred.shape == (b, cfg.horizon, cfg.action_dim)
    assert torch.allclose(pred, s2, atol=1e-5)

    # Mask=0 supports System-1 ReflexFlow-Alone fallback with valid gradients
    pol.train()
    gt = torch.rand(b, cfg.horizon, cfg.action_dim) * 0.4 - 0.2
    mask_mixed = torch.tensor([[1.0], [0.0]])
    loss, stats = pol.compute_loss(lat, st, gt, s2, mask_mixed, delay)
    loss.backward()
    assert torch.isfinite(loss)
    assert stats["one_step_loss"] >= 0.0


def test_a2c2_gpu_residual_contract() -> None:
    cfg = A2C2Config()
    pol = A2C2ResidualPolicy(cfg)
    imgs = torch.rand(2, cfg.n_obs_steps * cfg.n_cameras, 3, 96, 96)
    st = torch.randn(2, cfg.n_obs_steps, cfg.state_dim)
    s2 = torch.randn(2, cfg.horizon, cfg.action_dim) * 0.2
    gt = torch.randn(2, cfg.horizon, cfg.action_dim) * 0.2
    mask = torch.ones(2, 1)
    delay = torch.full((2, 1), 0.25)

    loss, stats = pol.compute_loss(imgs, st, gt, s2, mask, delay)
    loss.backward()
    assert torch.isfinite(loss)
    assert "l1" in stats


def test_s2_slice_alignment_bounds() -> None:
    chunk = np.arange(10 * 7, dtype=np.float32).reshape(10, 7)
    sl = _align_s2_slice(chunk, offset=6, horizon=8)
    assert sl.shape == (1, 8, 7)
    assert np.allclose(sl[0, 0], chunk[6])
    assert np.allclose(sl[0, -1], chunk[-1])
    empty = _align_s2_slice(None, offset=0, horizon=8)
    assert np.allclose(empty, 0.0)


@pytest.mark.skipif(not is_openvino_available(), reason="OpenVINO runtime not installed")
def test_reflexflow_openvino_export_parity_and_100hz(tmp_path: Path) -> None:
    comp_cfg = CPUCompressorConfig(
        arch="coflow_zip_v4",
        image_size=(96, 96),
        state_dim=8,
        action_dim=7,
        reparam_fused=True,
    )
    raw_enc = build_raw_cpu_encoder(comp_cfg, pretrained_r18=False)
    dep_enc = DeployedCPUEncoder(raw_enc, comp_cfg, precision="fp32")
    pol_cfg = ReflexFlowConfig()
    pol = ReflexFlowPolicy(pol_cfg).eval()
    # Perturb action_out slightly so parity test verifies non-zero flow output
    with torch.no_grad():
        pol.action_out.weight.normal_(std=0.02)

    bundle = tmp_path / "ov_bundle"
    export_reflexflow_bundle_to_openvino(
        dep_enc, pol, bundle, OpenVINOExportConfig(device="CPU", precision="fp32")
    )
    rt = OpenVINOReflexFlowRuntime(bundle)

    imgs = np.random.default_rng(7).random((2, 3, 96, 96), dtype=np.float32)
    lat_prev = np.zeros((1, 4, pol_cfg.flat_latent_dim), dtype=np.float32)
    st = np.zeros((1, 2, 8), dtype=np.float32)
    s2 = np.ones((1, 8, 7), dtype=np.float32) * 0.15

    # Compare OpenVINO output against PyTorch reference
    with torch.no_grad():
        pt_enc = dep_enc.encode(torch.from_numpy(imgs), apply_transport_quant=False).to_flat().numpy()
        pt_lat = np.concatenate([lat_prev[:, 2:], pt_enc[None, :, :]], axis=1)
        pt_act = pol(
            torch.from_numpy(pt_lat),
            torch.from_numpy(st),
            torch.from_numpy(s2),
            torch.ones(1, 1),
            torch.full((1, 1), 0.25),
        )[0].numpy()

    ov_act, ov_enc, vis_ms, pol_ms = rt.step_profiled(imgs, lat_prev, st, s2, 1.0, 0.25)
    assert np.allclose(pt_enc, ov_enc, atol=5e-4)
    assert np.allclose(pt_act, ov_act, atol=5e-4)

    # Verify sub-10ms (>=100 Hz) steady-state latency locally (relaxed bound on shared CI vCPUs)
    import os

    times = [rt.step_profiled(imgs, lat_prev, st, s2, 1.0, 0.25)[2:] for _ in range(15)]
    mean_total_ms = float(np.mean([v + p for v, p in times]))
    budget_ms = 50.0 if os.environ.get("CI") else 10.0
    assert mean_total_ms < budget_ms, f"Expected <{budget_ms:.0f}ms, got {mean_total_ms:.2f}ms"


def test_method_spec_resolution_and_action_jerk_metric() -> None:
    """Verify canonical method flag resolution (including composed schedulers) and jerk RMS."""
    import pytest

    from reflex_flow.benchmarks.dual_system import (
        SUPPORTED_METHODS,
        _compute_action_jerk_rms,
        resolve_method_spec,
    )

    for method in SUPPORTED_METHODS:
        spec = resolve_method_spec(method)
        assert spec.name == method

    rtc_rf = resolve_method_spec("smolvla_rtc_reflexflow")
    assert rtc_rf.needs_s2 and rtc_rf.use_rtc and rtc_rf.use_reflexflow and not rtc_rf.use_da and rtc_rf.delay_aligned

    da_rf = resolve_method_spec("smolvla_da_coflow_reflexflow")
    assert da_rf.needs_s2 and da_rf.use_da and da_rf.use_reflexflow and not da_rf.use_rtc and da_rf.delay_aligned

    alone = resolve_method_spec("reflexflow_alone")
    assert not alone.needs_s2 and alone.use_reflexflow and not alone.delay_aligned

    with pytest.raises(ValueError, match="Unsupported method"):
        resolve_method_spec("unknown_method")

    assert _compute_action_jerk_rms([np.zeros(7), np.ones(7)]) is None
    linear_traj = [np.full(7, float(k), dtype=np.float32) for k in range(5)]
    assert _compute_action_jerk_rms(linear_traj) == pytest.approx(0.0, abs=1e-6)
