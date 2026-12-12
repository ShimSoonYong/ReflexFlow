"""Unified training CLI for CoFlow-Zip, CoFlow-Dense-XL, DINOv2 caching, and baselines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import robot_intel  # noqa: F401 - pins local caches
from robot_intel.env_paths import project_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified policy and compressor training entrypoint.")
    parser.add_argument(
        "--suite",
        choices=("pusht", "aloha_insertion", "aloha_transfer", "metaworld_mt10"),
        required=True,
        help="Target benchmark suite.",
    )
    parser.add_argument(
        "--arch",
        choices=("coflow_dense", "omni_repdw", "prism_repdw", "repdw", "act", "diffusion", "vqbet", "dit"),
        default="coflow_dense",
        help="Policy / visual architecture family.",
    )
    parser.add_argument("--scale", choices=("compact", "base", "xl"), default="xl", help="Model capacity tier.")
    parser.add_argument("--encoder", choices=("dense_repvit", "resnet18_dense"), default="dense_repvit", help="Host CPU/iGPU compressor backbone.")
    parser.add_argument("--seeds", default="42,100,2026", help="Comma-separated training seeds.")
    parser.add_argument("--steps", type=int, default=40_000, help="Primary optimization steps.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--distill-dinov2", action="store_true", help="Enable offline DINOv2 dense feature distillation.")
    parser.add_argument("--dino-weight", type=float, default=0.15, help="Initial annealed DINOv2 auxiliary weight.")
    parser.add_argument("--delta-actions", action="store_true", help="Predict chunk-relative delta actions.")
    parser.add_argument("--history-delta-flow", action="store_true", help="Enable history-anchored Delta-Flow prior.")
    parser.add_argument("--anchor-flow", action="store_true", help="Enable Anchor-Conditioned Residual OT-CFM (AnchorFlow).")
    parser.add_argument("--stage1b-steps", type=int, default=0, help="Stage-1B cached-latent XL convergence steps.")
    parser.add_argument("--resume-stage1b", action="store_true", help="Resume Stage-1B from saved cpu_encoder + ema_checkpoint.")
    parser.add_argument("--meanflow-steps", type=int, default=0, help="Stage-2 FP32 MeanFlow-EX distillation steps.")
    parser.add_argument("--cache-dinov2-only", action="store_true", help="Only extract offline DINOv2 spatial cache.")
    parser.add_argument("--out-dir", default=None, help="Output root directory.")
    args = parser.parse_args(argv)

    root = project_root()
    out_root = Path(args.out_dir) if args.out_dir else (root / "outputs" / "dense_sota" / args.suite / f"{args.arch}_{args.scale}")
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.cache_dinov2_only:
        from robot_intel.coflow.compressors.dinov2_teacher import cache_dinov2_features_for_suite

        meta = cache_dinov2_features_for_suite(args.suite, root=root)
        print(json.dumps(meta, indent=2))
        return 0

    if args.arch == "coflow_dense":
        from robot_intel.coflow.trainers.dense_joint import run_dense_suite_training

        summary = run_dense_suite_training(
            suite=args.suite,
            scale=args.scale,
            encoder_arch=args.encoder,
            seeds=seeds,
            steps=args.steps,
            batch_size=args.batch_size,
            distill_dinov2=args.distill_dinov2,
            dino_weight=args.dino_weight,
            delta_actions=args.delta_actions,
            history_delta_flow=args.history_delta_flow,
            anchor_flow=args.anchor_flow,
            stage1b_steps=args.stage1b_steps,
            resume_stage1b=args.resume_stage1b,
            meanflow_steps=args.meanflow_steps,
            out_root=out_root,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.arch in ("act", "diffusion", "vqbet", "dit"):
        from robot_intel.benchmarks.baselines import run_baseline_suite_training

        summary = run_baseline_suite_training(
            suite=args.suite,
            arch=args.arch,
            seeds=seeds,
            steps=args.steps,
            batch_size=args.batch_size,
            out_root=out_root,
        )
        print(json.dumps(summary, indent=2))
        return 0

    print(f"Unsupported architecture dispatch: {args.arch}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
