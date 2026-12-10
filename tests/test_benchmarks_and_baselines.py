"""Unit and contract tests for Meta-World MT10 wrapper and head-to-head baseline models."""

from __future__ import annotations

import numpy as np
import torch

from robot_intel.benchmarks.baselines import ACTBaselinePolicy, BareGPUDiTPolicy, VQBeTBaselinePolicy
from robot_intel.benchmarks.metaworld_suite import MT10_TASKS, build_proprio_task_state


def test_metaworld_proprio_state_has_no_oracle_object_coords() -> None:
    obs = np.arange(39, dtype=np.float32)
    st = build_proprio_task_state(obs, task_idx=3, num_tasks=len(MT10_TASKS))
    assert st.shape == (14,)
    assert np.allclose(st[:4], [0.0, 1.0, 2.0, 3.0])
    assert st[4 + 3] == 1.0
    assert float(st[4:].sum()) == 1.0


def test_vqbet_dit_and_act_baseline_contracts() -> None:
    torch.manual_seed(0)
    imgs = torch.rand(2, 2, 3, 96, 96)
    st = torch.rand(2, 2, 14)
    act = torch.rand(2, 16, 4)

    for cls in (VQBeTBaselinePolicy, BareGPUDiTPolicy, ACTBaselinePolicy):
        m = cls(state_dim=14, action_dim=4, horizon=16)
        loss = m.compute_loss(imgs, st, act)
        assert torch.isfinite(loss)
        loss.backward()
        m.eval()
        out = m.sample(imgs[:1], st[:1])
        assert out.shape == (1, 16, 4)
        assert torch.isfinite(out).all()
