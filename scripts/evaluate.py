"""Unified evaluation CLI: closed-loop, 5-profile HIL, OpenVINO micro/parity, and VRAM scaling."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import robot_intel  # noqa: F401 - pins local caches
from robot_intel.env_paths import project_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified evaluation and hardware profiling entrypoint.")
    parser.add_argument(
        "--mode",
        choices=("closed_loop", "hil", "openvino_micro", "vram_scaling"),
        default="closed_loop",
        help="Evaluation mode.",
    )
    parser.add_argument(
        "--suite",
        choices=("pusht", "aloha_insertion", "aloha_transfer", "metaworld_mt10"),
        default="pusht",
        help="Target benchmark suite.",
    )
    parser.add_argument("--ckpt-root", default=None, help="Directory containing seed_<id> checkpoints.")
    parser.add_argument("--runtime", choices=("pytorch", "ov_cpu_fp32", "ov_cpu_bf16", "ov_cpu_int8", "ov_igpu", "ov_npu", "full_ov"), default="ov_cpu_bf16")
    parser.add_argument("--codec", choices=("intra_fp16", "intra_int8", "delta_p4", "delta_dense"), default="intra_int8")
    parser.add_argument("--solver", choices=("euler", "midpoint"), default="midpoint")
    parser.add_argument("--num-steps", type=int, default=2)
    parser.add_argument("--exec-horizon", type=int, default=None)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--consensus-mode", choices=("mean", "da_tr"), default="mean")
    parser.add_argument("--seeds", default="42,100,2026")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)

    root = project_root()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.mode == "openvino_micro":
        from robot_intel.coflow.runtimes.openvino_micro import run_openvino_micro_benchmark

        out_path = Path(args.out_dir) if args.out_dir else (root / "results" / "dense_sota" / "ov_micro" / "dense_repvit_micro.json")
        res = run_openvino_micro_benchmark(out_path=out_path)
        print(json.dumps(res, indent=2))
        return 0

    if args.mode in ("closed_loop", "hil"):
        if not args.ckpt_root:
            print("ERROR: --ckpt-root is required for closed_loop and hil modes.", file=sys.stderr)
            return 2
        from robot_intel.coflow.runtimes.dense_eval import run_dense_suite_eval

        out_dir = Path(args.out_dir) if args.out_dir else (root / "results" / "dense_sota" / args.suite / Path(args.ckpt_root).name)
        summary = run_dense_suite_eval(
            suite=args.suite,
            ckpt_root=Path(args.ckpt_root),
            out_dir=out_dir,
            seeds=seeds,
            n_episodes=args.episodes,
            runtime=args.runtime,
            codec=args.codec,
            solver=args.solver,
            num_steps=args.num_steps,
            exec_horizon=args.exec_horizon,
            num_candidates=args.num_candidates,
            cfg_scale=args.cfg_scale,
            consensus_mode=args.consensus_mode,
            run_hil=(args.mode == "hil"),
        )
        print(json.dumps(summary, indent=2))
        return 0

    print(f"Unsupported evaluation mode: {args.mode}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
