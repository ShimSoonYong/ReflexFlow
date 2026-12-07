from __future__ import annotations

from pathlib import Path

import torch

from robot_intel.coflow.inference import CoFlowInferConfig, CoFlowWrapper, select_coherent_chunk
from robot_intel.coflow.model import CoFlowConfig, CoFlowPolicy
from robot_intel.coflow.perceiver_flow import CoFlowPPConfig, CoFlowPPPolicy


def test_coflow_policy_forward_sample_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    cfg = CoFlowConfig(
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
    policy = CoFlowPolicy(cfg)
    policy.set_norm_stats(
        state_min=torch.zeros(2),
        state_max=torch.ones(2) * 512.0,
        action_min=torch.zeros(2),
        action_max=torch.ones(2) * 512.0,
    )

    imgs = torch.rand(4, 2, 3, 96, 96)
    states = torch.rand(4, 2, 2) * 512.0
    actions = torch.rand(4, 16, 2) * 512.0
    loss, stats = policy.compute_loss(imgs, states, actions)
    assert torch.isfinite(loss)
    assert stats["flow_loss"] >= 0.0
    assert stats["vel_loss"] >= 0.0

    ckpt = policy.save_pretrained(tmp_path / "ckpt")
    loaded = CoFlowPolicy.from_pretrained(ckpt, device="cpu")
    cands = loaded.sample_candidates(imgs[:1], states[:1], num_candidates=4, num_steps=2)
    assert cands.shape == (4, 16, 2)
    assert torch.isfinite(cands).all()


def test_select_coherent_chunk_prefers_overlap_consistent_candidate() -> None:
    # Construct 4 candidates where candidate 2 matches prev_overlap exactly
    prev = torch.linspace(0.0, 1.0, 8).unsqueeze(-1).repeat(1, 2)  # (8, 2)
    cands = torch.zeros(4, 16, 2)
    cands[0] = 2.0
    cands[1] = -2.0
    cands[2, :8] = prev
    cands[2, 8:] = 1.0
    cands[3] = 5.0

    cfg = CoFlowInferConfig(
        num_candidates=4,
        h_nom=8,
        h_min=4,
        h_max=8,
        overlap_weight=1.0,
        jerk_weight=0.05,
        consensus_weight=0.01,
        blend_steps=0,
        adaptive_horizon=True,
        mode_dispersion_thresh=0.5,
    )
    chosen, exec_h, diag = select_coherent_chunk(cands, prev, cfg)
    assert int(diag["best_idx"]) == 2
    assert torch.allclose(chosen[:8], prev, atol=1e-5)
    assert exec_h == 8  # high dispersion triggers mode commitment h_max


def test_coflow_wrapper_steps_cleanly() -> None:
    cfg = CoFlowConfig(
        state_dim=2,
        action_dim=2,
        n_obs_steps=2,
        horizon=16,
        n_action_steps=8,
        pretrained_vision=False,
        d_model=64,
        n_heads=4,
        n_layers=2,
        num_ode_steps=2,
    )
    policy = CoFlowPolicy(cfg).eval()
    wrapper = CoFlowWrapper(policy, CoFlowInferConfig(num_candidates=4, h_nom=4, h_min=2, h_max=8))
    wrapper.reset()
    for _ in range(10):
        act = wrapper.select_action(torch.rand(1, 3, 96, 96), state=torch.rand(1, 2))
        assert act.shape == (1, 2)
    diag = wrapper.diagnostics_summary()
    assert "mean_overlap_rms" in diag
    assert "mean_exec_horizon" in diag


def test_coflow_pp_policy_roundtrip_ablations_and_coords(tmp_path: Path) -> None:
    for stem, use_coord, use_motion in [
        ("conv_pyramid", True, True),
        ("patch_unfold", False, False),
    ]:
        cfg = CoFlowPPConfig(
            state_dim=2,
            action_dim=2,
            n_obs_steps=2,
            horizon=16,
            n_action_steps=8,
            image_size=(96, 96),
            crop_size=(84, 84),
            vision_stem=stem,
            patch_size=12,
            patch_stride=8,
            num_latents=6,
            d_model=64,
            n_heads=4,
            n_layers=2,
            use_coord_readout=use_coord,
            use_motion_tokens=use_motion,
        )
        pol = CoFlowPPPolicy(cfg)
        pol.set_norm_stats(
            state_min=torch.zeros(2),
            state_max=torch.ones(2) * 512.0,
            action_min=torch.zeros(2),
            action_max=torch.ones(2) * 512.0,
        )
        imgs = torch.rand(4, 2, 3, 96, 96)
        states = torch.rand(4, 2, 2) * 512.0
        actions = torch.rand(4, 16, 2) * 512.0
        loss, stats = pol.compute_loss(imgs, states, actions)
        assert torch.isfinite(loss)
        assert stats["flow_loss"] >= 0.0

        ckpt = pol.save_pretrained(tmp_path / f"pp_{stem}_{use_coord}_{use_motion}")
        loaded = CoFlowPPPolicy.from_pretrained(ckpt, device="cpu")
        cands = loaded.sample_candidates_norm(imgs[:1], states[:1], num_candidates=4, num_steps=2)
        assert cands.shape == (4, 16, 2)
        assert torch.isfinite(cands).all()

        attn, exp_h, exp_m = loaded.vision.extract_attention_coords(imgs[:1, 0, :, :84, :84])
        assert attn.shape[:3] == (1, 4, 6)
        assert exp_h.shape == (1, 6, 4, 2)
        assert exp_m.shape == (1, 6, 2)
        assert (exp_m >= -1.01).all() and (exp_m <= 1.01).all()
