"""Unified training CLI for System-1 ReflexFlow (LIBERO), A2C2 comparator, and PushT CoFlow-Zip."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import reflex_flow  # noqa: F401 - pins local caches
from reflex_flow.env_paths import project_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ReflexFlow System-1 and CPU-compressor training entrypoint.")
    parser.add_argument(
        "--suite",
        choices=("libero", "pusht"),
        default="libero",
        help="Target training domain.",
    )
    parser.add_argument("--seeds", default="42,100,2026", help="Comma-separated training seeds.")
    parser.add_argument("--stage-a-steps", type=int, default=8000, help="OmniRepDW CPU compressor pretraining steps.")
    parser.add_argument("--stage-b-steps", type=int, default=30000, help="ReflexFlow System-1 training steps.")
    parser.add_argument("--a2c2-steps", type=int, default=12000, help="GPU A2C2 comparator training steps.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--no-a2c2", action="store_true", help="Skip training the GPU A2C2 comparator.")
    parser.add_argument("--out-dir", default=None, help="Output root directory.")
    args = parser.parse_args(argv)

    root = project_root()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    out_root = Path(args.out_dir) if args.out_dir else (root / "outputs" / "reflexflow" / args.suite)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.suite == "libero":
        from reflex_flow.system1.trainer import (
            TrainReflexFlowConfig,
            load_or_build_libero_memmap,
            train_reflexflow_libero_seed,
        )

        shared_ds = load_or_build_libero_memmap()
        shared_enc = out_root / f"seed_{seeds[0]}"
        summaries = []
        for s in seeds:
            cfg = TrainReflexFlowConfig(
                seed=s,
                stage_a_steps=args.stage_a_steps,
                stage_b_steps=args.stage_b_steps,
                a2c2_steps=args.a2c2_steps,
                batch_size=args.batch_size,
                a2c2_batch_size=min(32, args.batch_size),
                train_a2c2_comparator=not args.no_a2c2,
            )
            res = train_reflexflow_libero_seed(
                cfg,
                out_root / f"seed_{s}",
                dataset=shared_ds,
                shared_encoder_dir=shared_enc if s != seeds[0] else None,
            )
            summaries.append(res)
        (out_root / "all_seeds_train_summary.json").write_text(
            json.dumps({"seeds": summaries}, indent=2), encoding="utf-8"
        )
        print(json.dumps({"out_root": str(out_root), "n_seeds": len(summaries)}, indent=2))
        return 0

    # PushT CoFlow-Zip joint training continuity
    from reflex_flow.coflow.compressors import CompressorAugConfig, CPUCompressorConfig
    from reflex_flow.coflow.policies import LatentCoFlowConfig
    from reflex_flow.coflow.trainers import (
        TrainCompressorConfig,
        TrainLatentCoFlowConfig,
        train_joint_coflow_zip,
    )

    summaries = []
    for s in seeds:
        comp_cfg = CPUCompressorConfig(arch="coflow_zip_v4", image_size=(96, 96), latent_dtype="int8")
        pol_cfg = LatentCoFlowConfig(
            num_kp=comp_cfg.num_kp,
            num_tokens=comp_cfg.num_tokens,
            token_dim=comp_cfg.token_dim,
            global_dim=comp_cfg.global_dim,
            state_dim=2,
            action_dim=2,
            d_model=256,
            n_heads=8,
            n_layers=6,
        )
        t_comp = TrainCompressorConfig(
            repo_id="lerobot/pusht",
            image_key="observation.image",
            steps=args.stage_a_steps,
            batch_size=args.batch_size,
            seed=s,
            aug=CompressorAugConfig(),
        )
        t_pol = TrainLatentCoFlowConfig(
            repo_id="lerobot/pusht",
            image_key="observation.image",
            steps=args.stage_b_steps,
            batch_size=args.batch_size,
            seed=s,
        )
        res = train_joint_coflow_zip(comp_cfg, pol_cfg, t_comp, t_pol, out_root / f"seed_{s}")
        summaries.append(res)
    print(json.dumps({"out_root": str(out_root), "n_seeds": len(summaries)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
