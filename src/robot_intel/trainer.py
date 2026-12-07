from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

from robot_intel.config import ExperimentConfig, save_config
from robot_intel.data_subsets import select_episode_indices
from robot_intel.env_paths import configure_local_env, local_dataset_root


def resolve_subset_episodes(
    repo_id: str,
    data_fraction: float,
    subset_seed: int,
) -> list[int] | None:
    """Resolve deterministic episode indices for <100% data-efficiency training runs."""
    if data_fraction >= 1.0:
        return None

    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    ds_root = local_dataset_root(repo_id)
    meta = LeRobotDatasetMetadata(repo_id, root=ds_root)
    total_episodes = int(meta.total_episodes)

    stratify_labels: list[str] | None = None
    if getattr(meta, "episodes", None) is not None:
        try:
            labels = []
            for ep in meta.episodes:
                tasks = ep.get("tasks") if isinstance(ep, dict) else None
                if isinstance(tasks, list) and tasks:
                    labels.append(str(tasks[0]))
                elif tasks is not None:
                    labels.append(str(tasks))
                else:
                    labels.append("default")
            if len(labels) == total_episodes and len(set(labels)) > 1:
                stratify_labels = labels
        except Exception:
            stratify_labels = None

    return select_episode_indices(
        total_episodes=total_episodes,
        fraction=data_fraction,
        seed=subset_seed,
        stratify_labels=stratify_labels,
    )


def build_train_command(
    cfg: ExperimentConfig,
    output_dir: Path,
    *,
    seed: int = 42,
    episodes: list[int] | None = None,
    steps_override: int | None = None,
    batch_size_override: int | None = None,
    wandb_override: bool | None = None,
    resume: bool = False,
) -> list[str]:
    """Construct a reproducible `lerobot-train` CLI invocation for 8 GB consumer GPUs."""
    steps = steps_override if steps_override is not None else cfg.training.steps
    batch_size = (
        batch_size_override if batch_size_override is not None else cfg.training.batch_size
    )
    wandb_enabled = (
        wandb_override if wandb_override is not None else cfg.tracking.wandb_enabled
    )

    train_bin = Path(sys.executable).parent / "lerobot-train"
    cmd_prefix = [str(train_bin)] if train_bin.exists() else [
        sys.executable,
        "-m",
        "lerobot.scripts.lerobot_train",
    ]

    cmd = [
        *cmd_prefix,
        f"--dataset.repo_id={cfg.dataset.repo_id}",
        f"--env.type={cfg.env.type}",
        f"--env.task={cfg.env.task}",
        f"--policy.type={cfg.policy.type}",
        f"--policy.device={cfg.policy.device}",
        f"--policy.use_amp={'true' if cfg.training.amp else 'false'}",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--num_workers={cfg.training.num_workers}",
        f"--env_eval_freq={min(cfg.training.eval_freq, steps) if cfg.training.eval_freq > 0 else 0}",
        f"--save_freq={min(cfg.training.save_freq, steps)}",
        f"--seed={seed}",
        f"--output_dir={output_dir}",
        "--save_checkpoint_to_hub=false",
        "--trackio.enable=false",
    ]

    ds_root = local_dataset_root(cfg.dataset.repo_id)
    if ds_root is not None:
        cmd.append(f"--dataset.root={ds_root}")

    if cfg.policy.pretrained_path and cfg.policy_family == "smolvla":
        cmd.append(f"--policy.path={cfg.policy.pretrained_path}")

    if episodes is not None:
        cmd.append(f"--dataset.episodes={json.dumps(episodes)}")

    if resume:
        cmd.append("--resume=true")

    for key, value in cfg.training.extra_args.items():
        cmd.append(f"--{key}={value}")

    return cmd


def run_training(
    cfg: ExperimentConfig,
    *,
    seed: int = 42,
    data_fraction_override: float | None = None,
    steps_override: int | None = None,
    batch_size_override: int | None = None,
    wandb_override: bool | None = None,
    dry_run: bool = False,
) -> tuple[list[str], Path]:
    if data_fraction_override is not None:
        cfg.dataset.data_fraction = data_fraction_override

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    frac_pct = int(round(cfg.dataset.data_fraction * 100))
    run_dir = (
        Path(cfg.tracking.output_root)
        / f"train_{cfg.name}_d{frac_pct}pct_s{seed}_{stamp}"
    )

    episodes = resolve_subset_episodes(
        repo_id=cfg.dataset.repo_id,
        data_fraction=cfg.dataset.data_fraction,
        subset_seed=cfg.dataset.subset_seed,
    )

    cmd = build_train_command(
        cfg=cfg,
        output_dir=run_dir,
        seed=seed,
        episodes=episodes,
        steps_override=steps_override,
        batch_size_override=batch_size_override,
        wandb_override=wandb_override,
    )

    if dry_run:
        return cmd, run_dir

    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config_resolved.yaml")
    if episodes is not None:
        (run_dir / "selected_episodes.json").write_text(
            json.dumps(
                {
                    "repo_id": cfg.dataset.repo_id,
                    "data_fraction": cfg.dataset.data_fraction,
                    "subset_seed": cfg.dataset.subset_seed,
                    "count": len(episodes),
                    "episodes": episodes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    configure_local_env()
    subprocess.run(cmd, check=True, env=os.environ.copy())
    return cmd, run_dir
