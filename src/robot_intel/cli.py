from __future__ import annotations

import argparse
import importlib
import json
import platform
import shlex
import subprocess
import sys
from pathlib import Path

from robot_intel.campaigns.runner import render_campaign_summary, run_campaign
from robot_intel.campaigns.spec import load_campaign
from robot_intel.campaigns.storage import read_jsonl
from robot_intel.config import load_config
from robot_intel.env_paths import configure_local_env, is_wsl_container, local_tex_bin, project_root
from robot_intel.evaluator import evaluate_experiment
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
        "wsl_container": is_wsl_container(),
        "hf_home": local_env["HF_HOME"],
        "local_tex_bin": str(local_tex_bin()) if local_tex_bin() else None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["cuda_version"] = torch.version.cuda

    packages = {}
    for mod in (
        "lerobot",
        "gym_pusht",
        "gym_aloha",
        "metaworld",
        "mujoco",
        "libero",
        "tensorboard",
        "wandb",
        "openvino",
        "nncf",
    ):
        try:
            loaded = importlib.import_module(mod)
            packages[mod] = getattr(loaded, "__version__", "installed")
        except ImportError:
            packages[mod] = "not installed"
    info["packages"] = packages
    try:
        from robot_intel.coflow.runtimes import probe_openvino_devices

        ov_info = probe_openvino_devices()
        if ov_info.get("openvino_available"):
            info["openvino_devices"] = ov_info.get("devices", {})
            if ov_info.get("wsl_notes"):
                info["openvino_wsl_notes"] = ov_info["wsl_notes"]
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


def _cmd_campaign(args: argparse.Namespace) -> int:
    if args.campaign_cmd == "run":
        campaign = load_campaign(args.campaign)
        summary = run_campaign(
            campaign,
            max_hours=args.max_hours,
            git_tag=args.git_tag,
            sync_paper=args.sync_paper,
        )
        print(json.dumps(summary, indent=2))
        return 0
    if args.campaign_cmd == "status":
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
    if args.campaign_cmd == "report":
        campaign = load_campaign(args.campaign)
        cdir = Path(args.campaign_dir) if args.campaign_dir else (
            project_root() / campaign.output_root / campaign.campaign_id
        )
        print(render_campaign_summary(campaign, cdir))
        return 0
    return 2


def _cmd_paper(args: argparse.Namespace) -> int:
    root = project_root()
    cmd = [sys.executable, str(root / "scripts" / "paper.py")]
    if args.paper_cmd == "sync":
        cmd.append("--sync")
    elif args.paper_cmd == "figures":
        cmd.append("--figures")
    elif args.paper_cmd == "audit":
        cmd.append("--audit")
    elif args.paper_cmd == "build":
        cmd.append("--build")
        if args.audit_pages:
            cmd.append("--audit")
        if args.check:
            cmd.append("--check")
    return int(subprocess.run(cmd, cwd=root, check=False).returncode)


def _cmd_analyze(args: argparse.Namespace) -> int:
    root = project_root()
    cmd = [sys.executable, str(root / "scripts" / "analyze.py"), "--suite", args.suite]
    if args.failure_forensics:
        cmd.append("--failure-forensics")
    if args.out:
        cmd.extend(["--out", args.out])
    return int(subprocess.run(cmd, cwd=root, check=False).returncode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robot-intel",
        description="Open-dataset visuomotor manipulation and VLA benchmark harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check Python, PyTorch CUDA, GPU VRAM, and sim backends.")

    p_eval = sub.add_parser("eval", help="Run closed-loop simulation evaluation.")
    p_eval.add_argument("--config", required=True, help="Path to experiment YAML config.")
    p_eval.add_argument("--mode", choices=("fast", "benchmark"), default="fast")
    p_eval.add_argument("--policy-path", default=None)
    p_eval.add_argument("--episodes", type=int, default=None)
    p_eval.add_argument("--seeds", default=None)
    p_eval.add_argument("--data-fraction", type=float, default=None)
    p_eval.add_argument("--name", default=None)
    p_eval.add_argument("--task", default=None)
    p_eval.add_argument("--task-ids", default=None)
    p_eval.add_argument("--policy-override", action="append", default=None)
    p_eval.add_argument("--wandb", action="store_true")

    p_train = sub.add_parser("train", help="Run LeRobot training with data-efficiency subsets.")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--data-fraction", type=float, default=None)
    p_train.add_argument("--steps", type=int, default=None)
    p_train.add_argument("--batch-size", type=int, default=None)
    p_train.add_argument("--wandb", action="store_true")
    p_train.add_argument("--dry-run", action="store_true")

    p_sum = sub.add_parser("summarize", help="Render benchmark summary table from CSV.")
    p_sum.add_argument("--summary-csv", default="results/benchmark_summary.csv")
    p_sum.add_argument("--output-md", default=None)

    sub.add_parser("provenance", help="Print Git, uv.lock, and hardware provenance JSON.")

    p_camp = sub.add_parser("campaign", help="Automated Champion-Challenger experiment campaigns.")
    camp_sub = p_camp.add_subparsers(dest="campaign_cmd", required=True)
    p_camp_run = camp_sub.add_parser("run", help="Run a declarative + adaptive campaign.")
    p_camp_run.add_argument("--campaign", required=True, help="Path to campaign YAML file.")
    p_camp_run.add_argument("--max-hours", type=float, default=None)
    p_camp_run.add_argument("--git-tag", action="store_true")
    p_camp_run.add_argument("--sync-paper", action="store_true")

    p_camp_st = camp_sub.add_parser("status", help="Inspect campaign ledger status.")
    p_camp_st.add_argument("--campaign-dir", required=True)

    p_camp_rep = camp_sub.add_parser("report", help="Render Markdown report for a campaign.")
    p_camp_rep.add_argument("--campaign", required=True)
    p_camp_rep.add_argument("--campaign-dir", default=None)

    p_an = sub.add_parser("analyze", help="Statistical hypothesis testing and failure forensics.")
    p_an.add_argument("--suite", choices=("all", "pusht", "aloha", "metaworld"), default="all")
    p_an.add_argument("--failure-forensics", action="store_true")
    p_an.add_argument("--out", default=None)

    p_pap = sub.add_parser("paper", help="Sync data tables, generate figures, and build LaTeX paper.")
    pap_sub = p_pap.add_subparsers(dest="paper_cmd", required=True)
    pap_sub.add_parser("sync", help="Generate paper/generated/ LaTeX tables and macros.")
    pap_sub.add_parser("figures", help="Generate publication PDF figures under paper/figures/.")
    p_pap_build = pap_sub.add_parser("build", help="Compile paper/main.tex with strict warning audit.")
    p_pap_build.add_argument("--audit-pages", action="store_true")
    p_pap_build.add_argument("--check", action="store_true")
    pap_sub.add_parser("audit", help="Render compiled paper/main.pdf pages to PNG.")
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
    elif args.command == "campaign":
        code = _cmd_campaign(args)
    elif args.command == "analyze":
        code = _cmd_analyze(args)
    elif args.command == "paper":
        code = _cmd_paper(args)
    else:
        parser.error(f"Unknown command: {args.command}")
        code = 2
    raise SystemExit(code)
