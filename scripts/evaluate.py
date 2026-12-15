"""Unified evaluation CLI for Dual-System LIBERO-40, Delay/Async/Dynamic Benchmarks, and PushT HIL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import reflex_flow  # noqa: F401 - pins local caches
from reflex_flow.benchmarks.dual_system import (
    SUPPORTED_METHODS,
    DualSystemEvalConfig,
    evaluate_dual_system_libero,
    run_pusht_hil_reflex_eval,
)
from reflex_flow.env_paths import project_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ReflexFlow dual-system collaborative evaluation entrypoint.")
    parser.add_argument(
        "--mode",
        choices=("libero", "pusht_hil"),
        default="libero",
        help="Evaluation benchmark mode.",
    )
    parser.add_argument("--method", choices=SUPPORTED_METHODS, default="smolvla_reflexflow")
    parser.add_argument(
        "--suite",
        choices=("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_40"),
        default="libero_spatial",
    )
    parser.add_argument("--task-ids", default=None, help="Comma-separated task indices (None for full suite).")
    parser.add_argument("--seeds", default="42,100,2026")
    parser.add_argument("--episodes-per-task", type=int, default=3)
    parser.add_argument("--s2-period", type=int, default=16)
    parser.add_argument("--obs-delay", type=int, default=0)
    parser.add_argument("--real-async", action="store_true")
    parser.add_argument("--svd-compress", action="store_true")
    parser.add_argument("--dynamic-perturb", action="store_true")
    parser.add_argument("--perturb-step", type=int, default=45)
    parser.add_argument("--perturb-shift-m", type=float, default=0.06)
    parser.add_argument("--hil-noise", action="store_true")
    parser.add_argument("--ckpt-root", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)

    root = project_root()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.mode == "pusht_hil":
        ckpt = args.ckpt_root or str(root / "outputs" / "reflexflow" / "pusht")
        res = run_pusht_hil_reflex_eval(ckpt, seeds=seeds, n_episodes=max(10, args.episodes_per_task * 10), out_dir=args.out_dir)
        print(json.dumps(res, indent=2))
        return 0

    task_ids = [int(t.strip()) for t in args.task_ids.split(",") if t.strip()] if args.task_ids else None
    suites = (
        ("libero_spatial", "libero_object", "libero_goal", "libero_10")
        if args.suite == "libero_40"
        else (args.suite,)
    )
    base_out = Path(args.out_dir) if args.out_dir else (
        root
        / "results"
        / "reflexflow"
        / args.suite
        / f"{args.method}_d{args.obs_delay}{'_dyn' if args.dynamic_perturb else ''}{'_svd' if args.svd_compress else ''}{'_async' if args.real_async else ''}"
    )

    all_res = {}
    for suite_name in suites:
        cfg = DualSystemEvalConfig(
            method=args.method,
            suite=suite_name,
            task_ids=task_ids,
            seeds=seeds,
            episodes_per_task=args.episodes_per_task,
            s2_period=args.s2_period,
            obs_delay_steps=args.obs_delay,
            real_async_thread=args.real_async,
            use_svd_compress=args.svd_compress,
            dynamic_perturb=args.dynamic_perturb,
            perturb_step=args.perturb_step,
            perturb_shift_m=args.perturb_shift_m,
            hil_sensor_noise=args.hil_noise,
            ckpt_root=args.ckpt_root,
        )
        all_res[suite_name] = evaluate_dual_system_libero(cfg, base_out / suite_name)

    if len(suites) > 1:
        import numpy as np

        agg = {
            "suite": "libero_40",
            "method": args.method,
            "sr_mean": round(float(np.mean([v["sr_mean"] for v in all_res.values()])), 2),
            "per_suite": {k: {"sr_mean": v["sr_mean"], "sr_std": v["sr_std"], "peak_vram_mb": v["peak_vram_mb"], "s1_hz": v["s1_hz"]} for k, v in all_res.items()},
        }
        (base_out / "libero_40_aggregate.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
        print(json.dumps(agg, indent=2))
    else:
        print(json.dumps({k: {"sr_mean": v["sr_mean"], "sr_std": v["sr_std"], "s1_hz": v["s1_hz"], "peak_vram_mb": v["peak_vram_mb"]} for k, v in all_res.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
