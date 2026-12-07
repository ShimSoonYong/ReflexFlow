from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from robot_intel.coflow.fast_baselines import FastBaselinePolicy
from robot_intel.coflow.inference import CoFlowInferConfig, CoFlowWrapper, select_coherent_chunk
from robot_intel.coflow.model import CoFlowConfig, CoFlowPolicy
from robot_intel.coflow.sim2real_bench import Sim2RealStressConfig, _perturb_image


def _tiny_cfg() -> CoFlowConfig:
    return CoFlowConfig(
        state_dim=2,
        action_dim=2,
        n_obs_steps=2,
        horizon=16,
        n_action_steps=8,
        image_size=(96, 96),
        crop_size=(84, 84),
        pretrained_vision=False,
        d_model=64,
        n_heads=4,
        n_layers=2,
        num_ode_steps=2,
    )


def test_fast_baselines_loss_sample_and_roundtrip(tmp_path: Path) -> None:
    imgs = torch.rand(4, 2, 3, 96, 96)
    states = torch.rand(4, 2, 2) * 512.0
    actions = torch.rand(4, 16, 2) * 512.0

    for algo in ("consistency", "flowpolicy", "shortcut"):
        pol = FastBaselinePolicy(_tiny_cfg(), algo=algo)
        pol.set_norm_stats(torch.zeros(2), torch.ones(2) * 512.0, torch.zeros(2), torch.ones(2) * 512.0)
        ema = copy.deepcopy(pol).eval()
        loss, stats = pol.compute_baseline_loss(imgs, states, actions, ema, step_frac=0.5)
        assert torch.isfinite(loss), f"{algo} loss not finite"
        assert stats["loss"] >= 0.0

        ckpt = pol.save_pretrained(tmp_path / algo)
        loaded = FastBaselinePolicy.from_pretrained(ckpt, device="cpu")
        for k in (1, 2):
            out = loaded.sample_baseline(imgs[:1], states[:1], num_steps=k, num_candidates=2)
            assert out.shape == (2, 16, 2)
            assert torch.isfinite(out).all()


def test_dispersion_adaptive_coflow_infer_gating() -> None:
    cfg = CoFlowInferConfig(
        num_candidates=8,
        h_nom=8,
        h_min=8,
        h_max=8,
        adaptive_horizon=False,
        dispersion_adaptive=True,
        disp_gate_center=0.025,
        disp_gate_slope=120.0,
        overlap_weight=1.0,
        consensus_weight=1.0,
        jerk_weight=0.05,
        blend_steps=0,
    )
    # Low-dispersion (unimodal) pool -> gate near 0
    low_disp = torch.zeros(8, 16, 2) + torch.randn(8, 16, 2) * 0.001
    _, _, diag_lo = select_coherent_chunk(low_disp, None, cfg)
    assert diag_lo["disp_gate"] < 0.15

    # High-dispersion (multimodal) pool -> gate near 1
    high_disp = torch.zeros(8, 16, 2)
    high_disp[:4] = 0.5
    high_disp[4:] = -0.5
    _, _, diag_hi = select_coherent_chunk(high_disp, None, cfg)
    assert diag_hi["disp_gate"] > 0.95


def test_rtc_wrapper_runs_cleanly_on_coflow() -> None:
    pol = CoFlowPolicy(_tiny_cfg()).eval()
    cfg = CoFlowInferConfig(
        num_candidates=1,
        h_nom=8,
        h_min=8,
        h_max=8,
        adaptive_horizon=False,
        use_rtc=True,
        rtc_guidance_weight=0.8,
        num_steps=2,
        solver="euler",
    )
    wrapper = CoFlowWrapper(pol, cfg)
    wrapper.reset()
    for _ in range(18):
        act = wrapper.select_action(torch.rand(1, 3, 96, 96), state=torch.rand(1, 2))
        assert act.shape == (1, 2)
        assert torch.isfinite(act).all()


def test_sim2real_perturbation_bounds() -> None:
    rng = np.random.default_rng(0)
    raw = np.full((96, 96, 3), 128, dtype=np.uint8)
    cfg = Sim2RealStressConfig(name="stress", img_noise_std=0.05, brightness_jitter=0.15, cam_jitter_px=3)
    out = _perturb_image(raw, cfg, rng)
    assert out.shape == (96, 96, 3)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
