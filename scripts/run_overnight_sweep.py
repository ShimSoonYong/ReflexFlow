"""Unattended, resumable, 100%-local multi-seed training & benchmark sweep runner.

All caches, datasets, checkpoints, videos, and structured JSON/CSV outputs stay
strictly inside this repository directory (with HF_HUB_OFFLINE=1).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

# Force fully local & offline operation before importing ML libraries
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import robot_intel  # noqa: F401 - initializes local ./.cache/ and EGL settings
from robot_intel.config import load_config
from robot_intel.evaluator import evaluate_experiment
from robot_intel.metrics import SeedEvalMetrics, aggregate_seed_metrics
from robot_intel.trainer import build_train_command, resolve_subset_episodes


SEEDS = [42, 100, 2026]
SWEEP_RESULTS_DIR = Path("results/overnight")
SWEEP_OUTPUT_ROOT = Path("outputs/overnight_sweep")


def _record_path(study: str, key: str) -> Path:
    return SWEEP_RESULTS_DIR / study / f"{key}.json"


def _is_done(study: str, key: str) -> bool:
    return _record_path(study, key).exists()


def _save_record(study: str, key: str, payload: dict[str, Any]) -> Path:
    path = _record_path(study, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _summarize_eval(
    study: str,
    key: str,
    seed_runs: list[SeedEvalMetrics],
    aggregate: dict[str, Any],
    group_dir: Path,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "study": study,
        "key": key,
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "group_dir": str(group_dir),
        "aggregate": aggregate,
        "seeds": [r.to_dict() for r in seed_runs],
    }
    if extra:
        payload["meta"] = extra
    _save_record(study, key, payload)
    sr = aggregate["success_rate"]
    print(
        f"[DONE {study}/{key}] SR={sr['mean']*100:.1f}% ± {sr['std']*100:.1f}% | "
        f"p50={aggregate['latency_p50_ms']['mean']:.2f}ms | "
        f"p95={aggregate['latency_p95_ms']['mean']:.2f}ms | "
        f"Hz={aggregate['control_hz']['mean']:.1f} | "
        f"VRAM={aggregate['peak_vram_mb']['mean']:.1f}MB",
        flush=True,
    )
    return payload


def _parse_training_log(log_text: str) -> list[dict[str, float]]:
    """Extract step/loss/lr/mem_gb metrics from lerobot-train stdout logs."""
    pattern = re.compile(
        r"step:(\d+).*?loss:([0-9.eE+-]+).*?lr:([0-9.eE+-]+).*?step_s:([0-9.]+).*?mem_gb:([0-9.]+)"
    )
    points: list[dict[str, float]] = []
    for match in pattern.finditer(log_text):
        points.append(
            {
                "step": int(match.group(1)),
                "loss": float(match.group(2)),
                "lr": float(match.group(3)),
                "step_s": float(match.group(4)),
                "mem_gb": float(match.group(5)),
            }
        )
    return points


def run_study_latency_pareto() -> None:
    """Study 2: Denoising steps, action chunk horizon, and temporal ensembling Pareto frontier."""
    study = "latency_pareto"
    summary_csv = str(SWEEP_RESULTS_DIR / "benchmark_summary.csv")

    # 2A. PushT Diffusion: Denoising scheduler & num_inference_steps sweep
    diffusion_step_configs = [
        ("pusht_diff_ddpm100_h8", {"noise_scheduler_type": "DDPM", "num_inference_steps": 100, "n_action_steps": 8}),
        ("pusht_diff_ddim100_h8", {"noise_scheduler_type": "DDIM", "num_inference_steps": 100, "n_action_steps": 8}),
        ("pusht_diff_ddim50_h8", {"noise_scheduler_type": "DDIM", "num_inference_steps": 50, "n_action_steps": 8}),
        ("pusht_diff_ddim25_h8", {"noise_scheduler_type": "DDIM", "num_inference_steps": 25, "n_action_steps": 8}),
        ("pusht_diff_ddim10_h8", {"noise_scheduler_type": "DDIM", "num_inference_steps": 10, "n_action_steps": 8}),
        ("pusht_diff_ddim5_h8", {"noise_scheduler_type": "DDIM", "num_inference_steps": 5, "n_action_steps": 8}),
    ]
    for key, overrides in diffusion_step_configs:
        if _is_done(study, key):
            print(f"[SKIP] {study}/{key} already complete.", flush=True)
            continue
        cfg = load_config("configs/pusht_diffusion.yaml")
        cfg.tracking.output_root = str(SWEEP_OUTPUT_ROOT / study)
        cfg.tracking.summary_csv = summary_csv
        cfg.protocol.max_failure_videos = 4
        cfg.protocol.save_success_videos = 1
        runs, agg, gdir = evaluate_experiment(
            cfg,
            mode="benchmark",
            n_episodes_override=20,
            seeds_override=SEEDS,
            policy_config_overrides=overrides,
            experiment_name_override=key,
        )
        _summarize_eval(study, key, runs, agg, gdir, extra={"ablation": "diffusion_steps", "overrides": overrides})

    # 2B. PushT Diffusion: Action execution horizon sweep (with fast DDIM-10)
    for horizon in (1, 2, 4, 8, 16):
        key = f"pusht_diff_ddim10_h{horizon}"
        if _is_done(study, key):
            print(f"[SKIP] {study}/{key} already complete.", flush=True)
            continue
        overrides = {
            "noise_scheduler_type": "DDIM",
            "num_inference_steps": 10,
            "n_action_steps": horizon,
        }
        cfg = load_config("configs/pusht_diffusion.yaml")
        cfg.tracking.output_root = str(SWEEP_OUTPUT_ROOT / study)
        cfg.tracking.summary_csv = summary_csv
        cfg.protocol.max_failure_videos = 3
        cfg.protocol.save_success_videos = 1
        runs, agg, gdir = evaluate_experiment(
            cfg,
            mode="benchmark",
            n_episodes_override=20,
            seeds_override=SEEDS,
            policy_config_overrides=overrides,
            experiment_name_override=key,
        )
        _summarize_eval(study, key, runs, agg, gdir, extra={"ablation": "diffusion_horizon", "overrides": overrides})

    # 2C. ALOHA TransferCube ACT: Action chunk horizon & temporal ensembling sweep
    aloha_act_configs = [
        ("aloha_transfer_act_h100", {"n_action_steps": 100, "temporal_ensemble_coeff": None}),
        ("aloha_transfer_act_h50", {"n_action_steps": 50, "temporal_ensemble_coeff": None}),
        ("aloha_transfer_act_h25", {"n_action_steps": 25, "temporal_ensemble_coeff": None}),
        ("aloha_transfer_act_h10", {"n_action_steps": 10, "temporal_ensemble_coeff": None}),
        ("aloha_transfer_act_h1_te001", {"n_action_steps": 1, "temporal_ensemble_coeff": 0.01}),
    ]
    for key, overrides in aloha_act_configs:
        if _is_done(study, key):
            print(f"[SKIP] {study}/{key} already complete.", flush=True)
            continue
        cfg = load_config("configs/aloha_transfer_act.yaml")
        cfg.tracking.output_root = str(SWEEP_OUTPUT_ROOT / study)
        cfg.tracking.summary_csv = summary_csv
        cfg.protocol.max_failure_videos = 3
        cfg.protocol.save_success_videos = 1
        runs, agg, gdir = evaluate_experiment(
            cfg,
            mode="benchmark",
            n_episodes_override=10,
            seeds_override=SEEDS,
            policy_config_overrides=overrides,
            experiment_name_override=key,
        )
        _summarize_eval(study, key, runs, agg, gdir, extra={"ablation": "act_horizon_te", "overrides": overrides})


def run_study_tier1_bimanual() -> None:
    """Study 3: Tier-1 bimanual ALOHA-Sim multi-seed baselines (Insertion + TransferCube)."""
    study = "tier1_bimanual"
    summary_csv = str(SWEEP_RESULTS_DIR / "benchmark_summary.csv")

    bimanual_runs = [
        ("aloha_insertion_act_h100", "configs/aloha_act.yaml", {"n_action_steps": 100, "temporal_ensemble_coeff": None}),
        ("aloha_insertion_act_h50", "configs/aloha_act.yaml", {"n_action_steps": 50, "temporal_ensemble_coeff": None}),
        ("aloha_insertion_act_h1_te001", "configs/aloha_act.yaml", {"n_action_steps": 1, "temporal_ensemble_coeff": 0.01}),
    ]
    for key, cfg_path, overrides in bimanual_runs:
        if _is_done(study, key):
            print(f"[SKIP] {study}/{key} already complete.", flush=True)
            continue
        cfg = load_config(cfg_path)
        cfg.tracking.output_root = str(SWEEP_OUTPUT_ROOT / study)
        cfg.tracking.summary_csv = summary_csv
        cfg.protocol.max_failure_videos = 4
        cfg.protocol.save_success_videos = 2
        runs, agg, gdir = evaluate_experiment(
            cfg,
            mode="benchmark",
            n_episodes_override=10,
            seeds_override=SEEDS,
            policy_config_overrides=overrides,
            experiment_name_override=key,
        )
        _summarize_eval(study, key, runs, agg, gdir, extra={"overrides": overrides})


def run_study_data_efficiency() -> None:
    """Study 1: 3-seed x 3-fraction (10%/25%/100%) x 2-policy (ACT, Diffusion) training & eval on PushT."""
    study = "data_efficiency"
    summary_csv = str(SWEEP_RESULTS_DIR / "benchmark_summary.csv")

    # Reference pretrained upper bound (3 seeds x 50 episodes = 150 episodes)
    ref_key = "pusht_diffusion_pretrained_ref"
    if not _is_done(study, ref_key):
        cfg = load_config("configs/pusht_diffusion.yaml")
        cfg.tracking.output_root = str(SWEEP_OUTPUT_ROOT / study)
        cfg.tracking.summary_csv = summary_csv
        cfg.protocol.max_failure_videos = 5
        cfg.protocol.save_success_videos = 2
        runs, agg, gdir = evaluate_experiment(
            cfg,
            mode="benchmark",
            n_episodes_override=50,
            seeds_override=SEEDS,
            policy_config_overrides={"noise_scheduler_type": "DDIM", "num_inference_steps": 25, "n_action_steps": 8},
            experiment_name_override=ref_key,
        )
        _summarize_eval(study, ref_key, runs, agg, gdir, extra={"reference": True})

    # Trained from-scratch matrix: 2 policies x 3 fractions x 3 seeds = 18 models
    matrix = [
        # (policy_family, config_path, batch_size, steps, eval_overrides)
        ("act", "configs/pusht_act.yaml", 64, 8000, None),
        (
            "diffusion",
            "configs/pusht_diffusion.yaml",
            32,
            6000,
            {"noise_scheduler_type": "DDIM", "num_inference_steps": 25, "n_action_steps": 8},
        ),
    ]
    fractions = [0.10, 0.25, 1.00]

    for policy_family, cfg_path, batch_size, steps, eval_overrides in matrix:
        for frac in fractions:
            frac_pct = int(round(frac * 100))
            group_key = f"pusht_{policy_family}_d{frac_pct}pct"
            if _is_done(study, group_key):
                print(f"[SKIP] {study}/{group_key} already complete.", flush=True)
                continue

            seed_runs: list[SeedEvalMetrics] = []
            train_summaries: list[dict[str, Any]] = []
            group_dir = SWEEP_OUTPUT_ROOT / study / group_key

            for seed in SEEDS:
                seed_key = f"{group_key}_s{seed}"
                seed_rec_path = _record_path(study, seed_key)
                train_out = group_dir / f"train_s{seed}"
                ckpt_dir = train_out / "checkpoints" / "last" / "pretrained_model"

                if seed_rec_path.exists():
                    print(f"[SKIP SEED] {study}/{seed_key} already complete.", flush=True)
                    saved = json.loads(seed_rec_path.read_text(encoding="utf-8"))
                    train_summaries.append(saved["train"])
                    # Reconstruct SeedEvalMetrics for group aggregation
                    s_dict = saved["eval"]
                    from robot_intel.metrics import EpisodeResult

                    eps = [EpisodeResult(**e) for e in s_dict.pop("episodes", [])]
                    seed_runs.append(SeedEvalMetrics(**s_dict, episodes=eps))
                    continue

                cfg = load_config(cfg_path)
                cfg.dataset.data_fraction = frac
                cfg.dataset.subset_seed = 42
                cfg.training.eval_freq = 0
                cfg.training.save_freq = steps
                cfg.tracking.output_root = str(group_dir)
                cfg.tracking.summary_csv = summary_csv

                episodes = resolve_subset_episodes(
                    repo_id=cfg.dataset.repo_id,
                    data_fraction=frac,
                    subset_seed=cfg.dataset.subset_seed,
                )

                train_wall_s = 0.0
                loss_curve: list[dict[str, float]] = []
                if not ckpt_dir.exists():
                    if train_out.exists():
                        import shutil

                        shutil.rmtree(train_out)
                    cmd = build_train_command(
                        cfg=cfg,
                        output_dir=train_out,
                        seed=seed,
                        episodes=episodes,
                        steps_override=steps,
                        batch_size_override=batch_size,
                    )
                    print(
                        f"[TRAIN START] {seed_key} ({'all' if episodes is None else len(episodes)} eps, "
                        f"{steps} steps, bs={batch_size})",
                        flush=True,
                    )
                    t0 = time.perf_counter()
                    proc = subprocess.run(
                        cmd,
                        check=True,
                        capture_output=True,
                        text=True,
                        env=os.environ.copy(),
                    )
                    train_wall_s = time.perf_counter() - t0
                    full_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
                    (train_out / "train.log").write_text(full_log, encoding="utf-8")
                    loss_curve = _parse_training_log(full_log)
                    print(
                        f"[TRAIN DONE] {seed_key} in {train_wall_s/60:.1f} min | "
                        f"final_loss={loss_curve[-1]['loss'] if loss_curve else 'n/a'}",
                        flush=True,
                    )
                else:
                    log_file = train_out / "train.log"
                    if log_file.exists():
                        loss_curve = _parse_training_log(log_file.read_text(encoding="utf-8"))

                # Closed-loop evaluation (30 episodes on PushT)
                eval_cfg = load_config(cfg_path)
                eval_cfg.tracking.output_root = str(group_dir / f"eval_s{seed}")
                eval_cfg.tracking.summary_csv = summary_csv
                eval_cfg.protocol.max_failure_videos = 3
                eval_cfg.protocol.save_success_videos = 1
                runs, _, eval_gdir = evaluate_experiment(
                    eval_cfg,
                    mode="benchmark",
                    policy_path_override=str(ckpt_dir),
                    n_episodes_override=30,
                    seeds_override=[seed],
                    data_fraction_override=frac,
                    policy_config_overrides=eval_overrides,
                    experiment_name_override=group_key,
                )
                seed_metric = runs[0]
                train_info = {
                    "seed": seed,
                    "steps": steps,
                    "batch_size": batch_size,
                    "data_fraction": frac,
                    "n_train_episodes": 206 if episodes is None else len(episodes),
                    "train_wall_seconds": round(train_wall_s, 2),
                    "peak_train_mem_gb": max((p["mem_gb"] for p in loss_curve), default=0.0),
                    "final_loss": loss_curve[-1]["loss"] if loss_curve else None,
                    "loss_curve": loss_curve,
                    "checkpoint_dir": str(ckpt_dir),
                    "eval_dir": str(eval_gdir),
                }
                _save_record(
                    study,
                    seed_key,
                    {"study": study, "key": seed_key, "train": train_info, "eval": seed_metric.to_dict()},
                )
                train_summaries.append(train_info)
                seed_runs.append(seed_metric)

            agg = aggregate_seed_metrics(seed_runs)
            _summarize_eval(
                study,
                group_key,
                seed_runs,
                agg,
                group_dir,
                extra={"policy_family": policy_family, "data_fraction": frac, "train_runs": train_summaries},
            )


def run_study_libero_vla() -> None:
    """Study 4: Tier-2 multi-task language-conditioned SmolVLA across all 4 LIBERO suites + ODE step ablation."""
    study = "libero_vla"
    summary_csv = str(SWEEP_RESULTS_DIR / "benchmark_summary.csv")

    # 4A. All 4 LIBERO generalization suites (all 10 tasks each, 3 seeds x 2 eps/task = 60 eps/suite = 240 total eps)
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    for suite in suites:
        key = f"smolvla_{suite}"
        if _is_done(study, key):
            print(f"[SKIP] {study}/{key} already complete.", flush=True)
            continue
        cfg = load_config("configs/libero_smolvla.yaml")
        cfg.tracking.output_root = str(SWEEP_OUTPUT_ROOT / study)
        cfg.tracking.summary_csv = summary_csv
        cfg.protocol.max_failure_videos = 5
        cfg.protocol.save_success_videos = 2
        runs, agg, gdir = evaluate_experiment(
            cfg,
            mode="benchmark",
            n_episodes_override=2,
            seeds_override=SEEDS,
            env_task_override=suite,
            experiment_name_override=key,
        )
        _summarize_eval(study, key, runs, agg, gdir, extra={"suite": suite})

    # 4B. SmolVLA Flow-Matching ODE steps ablation on libero_spatial (tasks 0..4, 3 seeds x 2 eps/task = 30 eps/point)
    for num_steps in (2, 5, 10):
        key = f"smolvla_spatial_ode{num_steps}"
        if _is_done(study, key):
            print(f"[SKIP] {study}/{key} already complete.", flush=True)
            continue
        overrides = {"num_steps": num_steps}
        cfg = load_config("configs/libero_smolvla.yaml")
        cfg.tracking.output_root = str(SWEEP_OUTPUT_ROOT / study)
        cfg.tracking.summary_csv = summary_csv
        cfg.protocol.max_failure_videos = 3
        cfg.protocol.save_success_videos = 1
        runs, agg, gdir = evaluate_experiment(
            cfg,
            mode="benchmark",
            n_episodes_override=2,
            seeds_override=SEEDS,
            env_task_override="libero_spatial",
            task_ids=[0, 1, 2, 3, 4],
            policy_config_overrides=overrides,
            experiment_name_override=key,
        )
        _summarize_eval(study, key, runs, agg, gdir, extra={"ablation": "smolvla_ode_steps", "overrides": overrides})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unattended local multi-seed robotics sweep.")
    parser.add_argument(
        "--study",
        choices=("all", "latency_pareto", "tier1_bimanual", "data_efficiency", "libero_vla"),
        default="all",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.study in ("all", "latency_pareto"):
        run_study_latency_pareto()
    if args.study in ("all", "tier1_bimanual"):
        run_study_tier1_bimanual()
    if args.study in ("all", "libero_vla"):
        run_study_libero_vla()
    if args.study in ("all", "data_efficiency"):
        run_study_data_efficiency()

    print(f"\n=== SWEEP COMPLETE ({args.study}) in {(time.perf_counter() - t_start)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
