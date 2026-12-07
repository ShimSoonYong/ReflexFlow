from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from robot_intel.metrics import SeedEvalMetrics


SUMMARY_FIELDS = [
    "timestamp_utc",
    "run_id",
    "experiment_name",
    "tier",
    "policy_family",
    "policy_source",
    "env_type",
    "env_task",
    "mode",
    "seed",
    "data_fraction",
    "n_episodes",
    "success_rate",
    "mean_max_reward",
    "std_max_reward",
    "mean_sum_reward",
    "mean_episode_steps",
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "control_hz",
    "peak_vram_mb",
    "device_name",
    "eval_wall_seconds",
]


def write_run_metrics(run_dir: Path, metrics: SeedEvalMetrics) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "metrics.json"
    out_path.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")
    return out_path


def write_aggregate_metrics(group_dir: Path, aggregate: dict[str, Any]) -> Path:
    group_dir.mkdir(parents=True, exist_ok=True)
    out_path = group_dir / "aggregate_metrics.json"
    out_path.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    return out_path


def log_tensorboard_eval(run_dir: Path, metrics: SeedEvalMetrics) -> None:
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        return

    tb_dir = run_dir / "tb"
    tb_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_dir))
    try:
        step = 0
        writer.add_scalar("eval/success_rate", metrics.success_rate, step)
        writer.add_scalar("eval/mean_max_reward", metrics.mean_max_reward, step)
        writer.add_scalar("eval/mean_sum_reward", metrics.mean_sum_reward, step)
        writer.add_scalar("eval/latency_p50_ms", metrics.latency_p50_ms, step)
        writer.add_scalar("eval/latency_p95_ms", metrics.latency_p95_ms, step)
        writer.add_scalar("eval/control_hz", metrics.control_hz, step)
        writer.add_scalar("eval/peak_vram_mb", metrics.peak_vram_mb, step)
    finally:
        writer.flush()
        writer.close()


def append_summary_csv(csv_path: Path, metrics: SeedEvalMetrics) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(metrics.to_summary_row())
    return csv_path


def render_markdown_summary(csv_path: Path, md_path: Path | None = None) -> str:
    if not csv_path.exists():
        return "# Benchmark Summary\n\nNo benchmark runs recorded yet.\n"

    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    if not rows:
        return "# Benchmark Summary\n\nNo benchmark runs recorded yet.\n"

    cols = [
        ("Experiment", "experiment_name"),
        ("Tier", "tier"),
        ("Policy", "policy_family"),
        ("Task", "env_task"),
        ("Mode", "mode"),
        ("Seed", "seed"),
        ("Data%", "data_fraction"),
        ("Success", "success_rate"),
        ("MaxRew", "mean_max_reward"),
        ("p50(ms)", "latency_p50_ms"),
        ("p95(ms)", "latency_p95_ms"),
        ("Hz", "control_hz"),
        ("VRAM(MB)", "peak_vram_mb"),
    ]

    lines = [
        "# Benchmark Summary",
        "",
        "| " + " | ".join(label for label, _ in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for row in rows:
        vals: list[str] = []
        for label, key in cols:
            val = row.get(key, "")
            if key == "data_fraction" and val:
                val = f"{float(val) * 100:.0f}%"
            elif key == "success_rate" and val:
                val = f"{float(val) * 100:.1f}%"
            vals.append(val)
        lines.append("| " + " | ".join(vals) + " |")

    content = "\n".join(lines) + "\n"
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(content, encoding="utf-8")
    return content
