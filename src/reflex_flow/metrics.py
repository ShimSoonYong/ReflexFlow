from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class EpisodeResult:
    episode_idx: int
    seed: int
    success: bool
    sum_reward: float
    max_reward: float
    steps: int
    video_path: str | None = None


@dataclass
class LatencyStats:
    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float
    control_hz: float


@dataclass
class SeedEvalMetrics:
    run_id: str
    experiment_name: str
    tier: str
    policy_family: str
    policy_source: str
    env_type: str
    env_task: str
    mode: str
    seed: int
    data_fraction: float
    n_episodes: int
    success_rate: float
    mean_max_reward: float
    std_max_reward: float
    mean_sum_reward: float
    mean_episode_steps: float
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    control_hz: float
    peak_vram_mb: float
    device_name: str
    eval_wall_seconds: float
    timestamp_utc: str
    failure_episodes: list[int] = field(default_factory=list)
    episodes: list[EpisodeResult] = field(default_factory=list)
    per_task_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    policy_overrides: dict[str, Any] = field(default_factory=dict)

    def to_summary_row(self) -> dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "run_id": self.run_id,
            "experiment_name": self.experiment_name,
            "tier": self.tier,
            "policy_family": self.policy_family,
            "policy_source": self.policy_source,
            "env_type": self.env_type,
            "env_task": self.env_task,
            "mode": self.mode,
            "seed": self.seed,
            "data_fraction": self.data_fraction,
            "n_episodes": self.n_episodes,
            "success_rate": round(self.success_rate, 4),
            "mean_max_reward": round(self.mean_max_reward, 4),
            "std_max_reward": round(self.std_max_reward, 4),
            "mean_sum_reward": round(self.mean_sum_reward, 4),
            "mean_episode_steps": round(self.mean_episode_steps, 2),
            "latency_mean_ms": round(self.latency_mean_ms, 3),
            "latency_p50_ms": round(self.latency_p50_ms, 3),
            "latency_p95_ms": round(self.latency_p95_ms, 3),
            "control_hz": round(self.control_hz, 2),
            "peak_vram_mb": round(self.peak_vram_mb, 1),
            "device_name": self.device_name,
            "eval_wall_seconds": round(self.eval_wall_seconds, 2),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InferenceProfiler:
    """Measures per-step policy inference latency and peak GPU VRAM."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._latencies_ms: list[float] = []
        self._start_time: float | None = None
        self._use_cuda = False
        self._torch: Any = None

        try:
            import torch

            self._torch = torch
            self._use_cuda = device.startswith("cuda") and torch.cuda.is_available()
        except ImportError:
            self._use_cuda = False

    def reset_peak_memory(self) -> None:
        if self._use_cuda and self._torch is not None:
            self._torch.cuda.synchronize()
            self._torch.cuda.reset_peak_memory_stats()

    def __enter__(self) -> InferenceProfiler:
        if self._use_cuda and self._torch is not None:
            self._torch.cuda.synchronize()
        self._start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._use_cuda and self._torch is not None:
            self._torch.cuda.synchronize()
        if self._start_time is not None:
            elapsed_ms = (time.perf_counter() - self._start_time) * 1000.0
            self._latencies_ms.append(elapsed_ms)
            self._start_time = None

    def record_ms(self, latency_ms: float) -> None:
        self._latencies_ms.append(latency_ms)

    def summarize(self) -> LatencyStats:
        if not self._latencies_ms:
            return LatencyStats(
                count=0,
                mean_ms=0.0,
                p50_ms=0.0,
                p95_ms=0.0,
                max_ms=0.0,
                control_hz=0.0,
            )
        arr = np.asarray(self._latencies_ms, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        return LatencyStats(
            count=int(arr.size),
            mean_ms=mean_ms,
            p50_ms=float(np.percentile(arr, 50)),
            p95_ms=float(np.percentile(arr, 95)),
            max_ms=float(np.max(arr)),
            control_hz=float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
        )

    def peak_vram_mb(self) -> float:
        if self._use_cuda and self._torch is not None:
            return float(self._torch.cuda.max_memory_allocated() / (1024 * 1024))
        return 0.0


def aggregate_seed_metrics(runs: list[SeedEvalMetrics]) -> dict[str, Any]:
    """Aggregate multi-seed evaluation results into mean/std summary statistics."""
    if not runs:
        raise ValueError("Cannot aggregate empty list of runs")

    def _stats(values: list[float]) -> dict[str, float]:
        arr = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=0)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    ref = runs[0]
    return {
        "experiment_name": ref.experiment_name,
        "tier": ref.tier,
        "policy_family": ref.policy_family,
        "policy_source": ref.policy_source,
        "env_type": ref.env_type,
        "env_task": ref.env_task,
        "mode": ref.mode,
        "data_fraction": ref.data_fraction,
        "n_seeds": len(runs),
        "seeds": [r.seed for r in runs],
        "episodes_per_seed": ref.n_episodes,
        "success_rate": _stats([r.success_rate for r in runs]),
        "mean_max_reward": _stats([r.mean_max_reward for r in runs]),
        "mean_sum_reward": _stats([r.mean_sum_reward for r in runs]),
        "latency_p50_ms": _stats([r.latency_p50_ms for r in runs]),
        "latency_p95_ms": _stats([r.latency_p95_ms for r in runs]),
        "control_hz": _stats([r.control_hz for r in runs]),
        "peak_vram_mb": _stats([r.peak_vram_mb for r in runs]),
    }


def extract_success(info: dict[str, Any]) -> bool:
    """Extract boolean episode success flag from Gymnasium/LeRobot step info dicts."""
    if "final_info" in info:
        final_info = info["final_info"]
        if isinstance(final_info, dict):
            val = final_info.get("is_success", False)
            if hasattr(val, "tolist"):
                val = val.tolist()
            return bool(val[0]) if isinstance(val, list) else bool(val)
        if isinstance(final_info, (list, tuple, np.ndarray)) and len(final_info) > 0:
            item = final_info[0]
            if isinstance(item, dict) and "is_success" in item:
                return bool(item["is_success"])
    if "is_success" in info:
        val = info["is_success"]
        if hasattr(val, "tolist"):
            val = val.tolist()
        return bool(val[0]) if isinstance(val, list) else bool(val)
    return False
