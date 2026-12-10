from __future__ import annotations

import json
from pathlib import Path

import pytest

from robot_intel.config import load_config
from robot_intel.data_subsets import select_episode_indices
from robot_intel.metrics import (
    EpisodeResult,
    InferenceProfiler,
    SeedEvalMetrics,
    aggregate_seed_metrics,
)
from robot_intel.reporting import (
    append_summary_csv,
    render_markdown_summary,
    write_run_metrics,
)
from robot_intel.trainer import build_train_command

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "config_name",
    [
        "pusht_diffusion.yaml",
        "pusht_act.yaml",
        "aloha_act.yaml",
        "libero_smolvla.yaml",
    ],
)
def test_load_all_shipped_configs(config_name: str) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "benchmarks" / config_name)
    assert cfg.name
    assert cfg.protocol.episodes_for("fast") == 10
    assert cfg.protocol.seeds_for("fast") == [42]
    assert len(cfg.protocol.seeds_for("benchmark")) == 3


def test_select_episode_indices_deterministic_and_stratified() -> None:
    idx_a = select_episode_indices(200, 0.10, seed=42)
    idx_b = select_episode_indices(200, 0.10, seed=42)
    assert idx_a == idx_b
    assert len(idx_a) == 20
    assert idx_a == sorted(set(idx_a))

    labels = ["task_a"] * 10 + ["task_b"] * 10 + ["task_c"] * 10
    strat = select_episode_indices(30, 0.20, seed=7, stratify_labels=labels)
    assert len(strat) == 6
    assert sum(1 for i in strat if i < 10) == 2
    assert sum(1 for i in strat if 10 <= i < 20) == 2
    assert sum(1 for i in strat if i >= 20) == 2


def test_inference_profiler_stats() -> None:
    prof = InferenceProfiler(device="cpu")
    for ms in [10.0, 20.0, 30.0, 40.0, 50.0]:
        prof.record_ms(ms)
    stats = prof.summarize()
    assert stats.count == 5
    assert stats.mean_ms == pytest.approx(30.0)
    assert stats.p50_ms == pytest.approx(30.0)
    assert stats.p95_ms == pytest.approx(48.0)
    assert stats.control_hz == pytest.approx(1000.0 / 30.0)


def test_reporting_and_multi_seed_aggregation(tmp_path: Path) -> None:
    runs = []
    for seed, sr in [(42, 0.6), (100, 0.8)]:
        m = SeedEvalMetrics(
            run_id=f"test_s{seed}",
            experiment_name="pusht_diffusion",
            tier="tier1",
            policy_family="diffusion",
            policy_source="lerobot/diffusion_pusht",
            env_type="pusht",
            env_task="PushT-v0",
            mode="fast",
            seed=seed,
            data_fraction=1.0,
            n_episodes=10,
            success_rate=sr,
            mean_max_reward=0.85,
            std_max_reward=0.05,
            mean_sum_reward=120.0,
            mean_episode_steps=180.0,
            latency_mean_ms=5.0,
            latency_p50_ms=4.8,
            latency_p95_ms=6.2,
            control_hz=200.0,
            peak_vram_mb=512.0,
            device_name="RTX 5070",
            eval_wall_seconds=12.5,
            timestamp_utc="2026-12-03T10:55:00+00:00",
            failure_episodes=[1, 3],
            episodes=[
                EpisodeResult(
                    episode_idx=0,
                    seed=seed,
                    success=True,
                    sum_reward=140.0,
                    max_reward=0.98,
                    steps=150,
                )
            ],
        )
        runs.append(m)
        mpath = write_run_metrics(tmp_path / f"s{seed}", m)
        assert json.loads(mpath.read_text(encoding="utf-8"))["seed"] == seed
        append_summary_csv(tmp_path / "summary.csv", m)

    agg = aggregate_seed_metrics(runs)
    assert agg["n_seeds"] == 2
    assert agg["success_rate"]["mean"] == pytest.approx(0.7)
    assert agg["success_rate"]["std"] == pytest.approx(0.1)

    md = render_markdown_summary(tmp_path / "summary.csv", tmp_path / "summary.md")
    assert "pusht_diffusion" in md
    assert "60.0%" in md
    assert "80.0%" in md


def test_build_train_command_includes_subset_and_vram_flags(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "benchmarks" / "libero_smolvla.yaml")
    cmd = build_train_command(
        cfg,
        output_dir=tmp_path / "run",
        seed=42,
        episodes=[0, 2, 5],
        steps_override=500,
    )
    joined = " ".join(cmd)
    assert "--dataset.repo_id=HuggingFaceVLA/libero" in joined
    assert "--dataset.episodes=[0, 2, 5]" in joined
    assert "--policy.path=lerobot/smolvla_libero" in joined
    assert "--policy.freeze_vision_encoder=true" in joined
    assert "--trackio.enable=false" in joined
    assert "--save_checkpoint_to_hub=false" in joined
