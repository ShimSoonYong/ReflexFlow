from __future__ import annotations

import argparse
import importlib
import json
import platform
import shlex
import subprocess
import sys
from pathlib import Path

from robot_intel.config import load_config
from robot_intel.env_paths import configure_local_env, local_tex_bin, project_root
from robot_intel.evaluator import evaluate_experiment
from robot_intel.overnight.campaign import load_campaign
from robot_intel.overnight.io_utils import read_jsonl
from robot_intel.overnight.runner import render_campaign_summary, run_overnight_campaign
from robot_intel.provenance import capture_provenance
from robot_intel.reporting import render_markdown_summary
from robot_intel.trainer import run_training


def _cmd_doctor() -> int:
    local_env = configure_local_env()
    import torch

    info: dict[str, object] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "hf_home": local_env["HF_HOME"],
        "local_tex_bin": str(local_tex_bin()) if local_tex_bin() else None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["cuda_version"] = torch.version.cuda

    packages = {}
    for mod in ("lerobot", "gym_pusht", "gym_aloha", "mujoco", "libero", "tensorboard", "wandb", "openvino", "nncf"):
        try:
            loaded = importlib.import_module(mod)
            packages[mod] = getattr(loaded, "__version__", "installed")
        except ImportError:
            packages[mod] = "not installed"
    info["packages"] = packages
    try:
        from robot_intel.coflow.openvino_compressor import probe_openvino_devices

        ov_info = probe_openvino_devices()
        if ov_info.get("openvino_available"):
            info["openvino_devices"] = ov_info.get("devices", {})
    except Exception:
        pass

    print(json.dumps(info, indent=2))
    return 0


def _parse_policy_overrides(items: list[str] | None) -> dict[str, object] | None:
    if not items:
        return None
    overrides: dict[str, object] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected --policy-override key=value, got {item!r}")
        key, raw = item.split("=", 1)
        lower = raw.lower()
        if lower == "none":
            val: object = None
        elif lower == "true":
            val = True
        elif lower == "false":
            val = False
        else:
            try:
                val = int(raw)
            except ValueError:
                try:
                    val = float(raw)
                except ValueError:
                    val = raw
        overrides[key] = val
    return overrides


def _cmd_eval(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    task_ids = [int(t) for t in args.task_ids.split(",")] if args.task_ids else None
    overrides = _parse_policy_overrides(args.policy_override)

    seed_runs, aggregate, group_dir = evaluate_experiment(
        cfg=cfg,
        mode=args.mode,
        policy_path_override=args.policy_path,
        n_episodes_override=args.episodes,
        seeds_override=seeds,
        data_fraction_override=args.data_fraction,
        wandb_override=True if args.wandb else None,
        policy_config_overrides=overrides,
        task_ids=task_ids,
        experiment_name_override=args.name,
        env_task_override=args.task,
    )

    print(f"\nSaved evaluation artifacts to: {group_dir}")
    for run in seed_runs:
        print(
            f"  [seed={run.seed}] success={run.success_rate * 100:.1f}% "
            f"max_reward={run.mean_max_reward:.3f} "
            f"p50={run.latency_p50_ms:.2f}ms p95={run.latency_p95_ms:.2f}ms "
            f"hz={run.control_hz:.1f} peak_vram={run.peak_vram_mb:.1f}MB "
            f"failures={len(run.failure_episodes)}"
        )

    sr = aggregate["success_rate"]
    print(
        f"Aggregate ({aggregate['n_seeds']} seed(s), {aggregate['episodes_per_seed']} eps/seed): "
        f"success={sr['mean'] * 100:.1f}% ± {sr['std'] * 100:.1f}% | "
        f"p50={aggregate['latency_p50_ms']['mean']:.2f}ms | "
        f"p95={aggregate['latency_p95_ms']['mean']:.2f}ms | "
        f"peak_vram={aggregate['peak_vram_mb']['mean']:.1f}MB"
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    cmd, run_dir = run_training(
        cfg=cfg,
        seed=args.seed,
        data_fraction_override=args.data_fraction,
        steps_override=args.steps,
        batch_size_override=args.batch_size,
        wandb_override=True if args.wandb else None,
        dry_run=args.dry_run,
    )
    print(f"Training run dir: {run_dir}")
    print("Command:", shlex.join(cmd))
    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    csv_path = Path(args.summary_csv)
    md_path = Path(args.output_md) if args.output_md else csv_path.with_suffix(".md")
    md = render_markdown_summary(csv_path, md_path)
    print(md)
    if csv_path.exists():
        print(f"Updated Markdown summary: {md_path}")
    return 0


def _cmd_provenance() -> int:
    print(json.dumps(capture_provenance(), indent=2))
    return 0


def _cmd_overnight(args: argparse.Namespace) -> int:
    if args.overnight_cmd == "run":
        campaign = load_campaign(args.campaign)
        summary = run_overnight_campaign(
            campaign,
            max_hours=args.max_hours,
            git_tag=args.git_tag,
            sync_paper=args.sync_paper,
        )
        print(json.dumps(summary, indent=2))
        return 0
    if args.overnight_cmd == "status":
        cdir = Path(args.campaign_dir)
        ledger = read_jsonl(cdir / "ledger.jsonl")
        failures = read_jsonl(cdir / "failures.jsonl")
        print(
            json.dumps(
                {
                    "campaign_dir": str(cdir),
                    "completed_trials": len(ledger),
                    "failed_trials": len(failures),
                    "last_trial": ledger[-1]["trial_id"] if ledger else None,
                },
                indent=2,
            )
        )
        return 0
    if args.overnight_cmd == "report":
        campaign = load_campaign(args.campaign)
        cdir = Path(args.campaign_dir) if args.campaign_dir else (
            project_root() / campaign.output_root / campaign.campaign_id
        )
        print(render_campaign_summary(campaign, cdir))
        return 0
    return 2


def _cmd_paper(args: argparse.Namespace) -> int:
    root = project_root()
    scripts = {
        "sync": [sys.executable, str(root / "scripts" / "sync_paper_artifacts.py")],
        "figures": [sys.executable, str(root / "scripts" / "generate_unified_figures.py")],
        "build": [sys.executable, str(root / "scripts" / "build_paper.py")],
        "audit": [sys.executable, str(root / "scripts" / "audit_pdf.py")],
    }
    cmd = list(scripts[args.paper_cmd])
    if args.paper_cmd == "build":
        if args.audit_pages:
            cmd.append("--audit-pages")
        if args.check:
            cmd.append("--check")
    proc = subprocess.run(cmd, cwd=root, check=False)
    return int(proc.returncode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robot-intel",
        description="Open-dataset visuomotor manipulation and VLA benchmark harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check Python, PyTorch CUDA, GPU VRAM, and sim backends.")

    p_eval = sub.add_parser("eval", help="Run closed-loop simulation evaluation.")
    p_eval.add_argument("--config", required=True, help="Path to experiment YAML config.")
    p_eval.add_argument(
        "--mode",
        choices=("fast", "benchmark"),
        default="fast",
        help="Evaluation protocol mode (fast or benchmark).",
    )
    p_eval.add_argument("--policy-path", default=None, help="Override pretrained policy path/repo.")
    p_eval.add_argument("--episodes", type=int, default=None, help="Override episodes per task.")
    p_eval.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated seed list override (e.g. 42,100,2026).",
    )
    p_eval.add_argument(
        "--data-fraction",
        type=float,
        default=None,
        help="Tag the run with a dataset training fraction (e.g. 0.1, 0.25, 1.0).",
    )
    p_eval.add_argument("--name", default=None, help="Override experiment name tag.")
    p_eval.add_argument("--task", default=None, help="Override env task name.")
    p_eval.add_argument(
        "--task-ids",
        default=None,
        help="Comma-separated LIBERO task IDs subset (e.g. 0,1,2).",
    )
    p_eval.add_argument(
        "--policy-override",
        action="append",
        default=None,
        help="Override policy config field (repeatable, e.g. num_inference_steps=10).",
    )
    p_eval.add_argument("--wandb", action="store_true", help="Enable W&B logging for this run.")

    p_train = sub.add_parser("train", help="Run LeRobot training with data-efficiency subsets.")
    p_train.add_argument("--config", required=True, help="Path to experiment YAML config.")
    p_train.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_train.add_argument(
        "--data-fraction",
        type=float,
        default=None,
        help="Fraction of dataset episodes to use (e.g. 0.10, 0.25, 1.0).",
    )
    p_train.add_argument("--steps", type=int, default=None, help="Override training steps.")
    p_train.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    p_train.add_argument("--wandb", action="store_true", help="Enable W&B logging.")
    p_train.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved lerobot-train command without executing.",
    )

    p_sum = sub.add_parser("summarize", help="Render benchmark summary table from CSV.")
    p_sum.add_argument(
        "--summary-csv",
        default="results/benchmark_summary.csv",
        help="Path to benchmark summary CSV.",
    )
    p_sum.add_argument(
        "--output-md",
        default=None,
        help="Output path for Markdown table (defaults to <summary-csv>.md).",
    )

    sub.add_parser("provenance", help="Print Git, uv.lock, and hardware provenance JSON.")

    p_ov = sub.add_parser("overnight", help="Overnight performance testing & upgrading loop.")
    ov_sub = p_ov.add_subparsers(dest="overnight_cmd", required=True)
    p_ov_run = ov_sub.add_parser("run", help="Run a declarative + adaptive overnight campaign.")
    p_ov_run.add_argument("--campaign", required=True, help="Path to campaign YAML file.")
    p_ov_run.add_argument("--max-hours", type=float, default=None, help="Override time budget (hours).")
    p_ov_run.add_argument("--git-tag", action="store_true", help="Create annotated Git tag on champion promotion.")
    p_ov_run.add_argument("--sync-paper", action="store_true", help="Sync paper tables after each promotion.")

    p_ov_st = ov_sub.add_parser("status", help="Inspect overnight campaign ledger status.")
    p_ov_st.add_argument("--campaign-dir", required=True, help="Path to campaign output directory.")

    p_ov_rep = ov_sub.add_parser("report", help="Render Markdown report for an overnight campaign.")
    p_ov_rep.add_argument("--campaign", required=True, help="Path to campaign YAML file.")
    p_ov_rep.add_argument("--campaign-dir", default=None, help="Optional override campaign output dir.")

    p_pap = sub.add_parser("paper", help="Sync data tables, generate figures, and build unified LaTeX paper.")
    pap_sub = p_pap.add_subparsers(dest="paper_cmd", required=True)
    pap_sub.add_parser("sync", help="Generate paper/generated/ LaTeX tables & macros from results/.")
    pap_sub.add_parser("figures", help="Generate unified publication-grade PDF figures under paper/figures/.")
    p_pap_build = pap_sub.add_parser("build", help="Compile paper/main.tex with strict warning audit.")
    p_pap_build.add_argument("--audit-pages", action="store_true", help="Render PDF pages to PNG via pypdfium2.")
    p_pap_build.add_argument("--check", action="store_true", help="Strict CI check mode (fail on >6pt overfull).")
    pap_sub.add_parser("audit", help="Render compiled paper/main.pdf pages to PNG for visual inspection.")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        code = _cmd_doctor()
    elif args.command == "eval":
        code = _cmd_eval(args)
    elif args.command == "train":
        code = _cmd_train(args)
    elif args.command == "summarize":
        code = _cmd_summarize(args)
    elif args.command == "provenance":
        code = _cmd_provenance()
    elif args.command == "overnight":
        code = _cmd_overnight(args)
    elif args.command == "paper":
        code = _cmd_paper(args)
    else:
        parser.error(f"Unknown command: {args.command}")
        code = 2
    raise SystemExit(code)
