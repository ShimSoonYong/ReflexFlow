from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


EvalMode = Literal["fast", "benchmark"]


@dataclass
class EnvConfig:
    type: str
    task: str
    episode_length: int | None = None
    fps: int | None = None


@dataclass
class DatasetConfig:
    repo_id: str
    data_fraction: float = 1.0
    subset_seed: int = 42


@dataclass
class PolicyConfig:
    type: str
    pretrained_path: str | None = None
    device: str = "cuda"
    dtype: str = "float32"
    rename_map: dict[str, str] = field(default_factory=dict)


@dataclass
class TrainingConfig:
    steps: int = 20_000
    batch_size: int = 16
    eval_freq: int = 5_000
    save_freq: int = 5_000
    num_workers: int = 4
    amp: bool = True
    extra_args: dict[str, str] = field(default_factory=dict)


@dataclass
class ProtocolConfig:
    fast_episodes: int = 10
    benchmark_episodes: int = 50
    fast_seeds: list[int] = field(default_factory=lambda: [42])
    benchmark_seeds: list[int] = field(default_factory=lambda: [42, 100, 2026])
    save_failure_videos: bool = True
    save_success_videos: int = 2
    max_failure_videos: int = 10

    def episodes_for(self, mode: EvalMode) -> int:
        return self.fast_episodes if mode == "fast" else self.benchmark_episodes

    def seeds_for(self, mode: EvalMode) -> list[int]:
        return list(self.fast_seeds if mode == "fast" else self.benchmark_seeds)


@dataclass
class TrackingConfig:
    output_root: str = "outputs/runs"
    summary_csv: str = "results/benchmark_summary.csv"
    tensorboard: bool = True
    wandb_enabled: bool = False
    wandb_project: str = "robot-intel"


@dataclass
class ExperimentConfig:
    name: str
    tier: Literal["tier1", "tier2"]
    policy_family: str
    env: EnvConfig
    dataset: DatasetConfig
    policy: PolicyConfig
    training: TrainingConfig = field(default_factory=TrainingConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment configuration from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in config YAML, got {type(raw).__name__}")

    env = EnvConfig(**raw["env"])
    dataset = DatasetConfig(**raw["dataset"])
    policy = PolicyConfig(**raw["policy"])
    training = TrainingConfig(**raw.get("training", {}))
    protocol = ProtocolConfig(**raw.get("protocol", {}))
    tracking = TrackingConfig(**raw.get("tracking", {}))

    if not (0.0 < dataset.data_fraction <= 1.0):
        raise ValueError(
            f"dataset.data_fraction must be in (0, 1], got {dataset.data_fraction}"
        )

    tier = raw["tier"]
    if tier not in ("tier1", "tier2"):
        raise ValueError(f"tier must be 'tier1' or 'tier2', got {tier!r}")

    return ExperimentConfig(
        name=raw["name"],
        tier=tier,
        policy_family=raw["policy_family"],
        env=env,
        dataset=dataset,
        policy=policy,
        training=training,
        protocol=protocol,
        tracking=tracking,
    )


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=False),
        encoding="utf-8",
    )
