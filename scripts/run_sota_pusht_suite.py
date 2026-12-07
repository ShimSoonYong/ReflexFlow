#!/usr/bin/env python3
"""Resumable multi-seed SOTA benchmark runner for CoFlow on PushT (Suite A: Scaling + Pareto, Suite B: Ablations)."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import torch

from robot_intel.coflow.inference import CoFlowInferConfig
from robot_intel.coflow.model import CoFlowConfig, CoFlowPolicy
from robot_intel.coflow.perceiver_flow import (
    CoFlowPPConfig,
    CoFlowPPPolicy,
    evaluate_coflow_pp_env,
    train_coflow_pp,
)
from robot_intel.coflow.train import TrainCoFlowConfig, evaluate_coflow_env, train_coflow
from robot_intel.env_paths import configure_local_env
from robot_intel.metrics import aggregate_seed_metrics

SEEDS = [42, 100, 2026]


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_or_train_coflow(
    exp_name: str,
    seed: int,
    model_cfg: CoFlowConfig,
    *,
    data_fraction: float,
    steps: int,
    ckpt_root: Path,
) -> tuple[CoFlowPolicy, dict[str, Any]]:
    out_dir = ckpt_root / exp_name / f"seed_{seed}"
    ckpt_dir = out_dir / "ema_checkpoint"
    meta_path = out_dir / "train_meta.json"
    if ckpt_dir.exists() and meta_path.exists():
        print(f"  [RESUME] Reusing checkpoint {ckpt_dir}", flush=True)
        pol = CoFlowPolicy.from_pretrained(ckpt_dir, device="cuda")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return pol, meta

    train_cfg = TrainCoFlowConfig(
        repo_id="lerobot/pusht",
        image_key="observation.image",
        data_fraction=data_fraction,
        subset_seed=seed,
        seed=seed,
        steps=steps,
        batch_size=128,
        lr=3e-4,
        vision_lr=1.5e-4,
        weight_decay=1e-4,
        warmup_steps=min(500, steps // 10),
        ema_decay=0.995,
        use_bf16=True,
        log_freq=max(1000, steps // 10),
        device="cuda",
    )
    return train_coflow(model_cfg, train_cfg, out_dir)


def _eval_and_save_seed(
    pol: CoFlowPolicy,
    infer_cfg: CoFlowInferConfig,
    *,
    res_path: Path,
    exp_name: str,
    seed: int,
    data_fraction: float,
    n_episodes: int,
    train_meta: dict[str, Any],
) -> dict[str, Any]:
    if res_path.exists():
        print(f"  [RESUME] Skipping completed eval {res_path}", flush=True)
        return json.loads(res_path.read_text(encoding="utf-8"))

    sm = evaluate_coflow_env(
        pol,
        infer_cfg,
        env_type="pusht",
        env_task="PushT-v0",
        experiment_name=exp_name,
        seeds=[seed],
        n_episodes=n_episodes,
        data_fraction=data_fraction,
    )[0]
    payload = dataclasses.asdict(sm)
    payload["train_meta"] = {
        "n_params": train_meta.get("n_params"),
        "train_wall_seconds": train_meta.get("train_wall_seconds"),
        "peak_train_mem_gb": train_meta.get("peak_train_mem_gb"),
        "final_loss": train_meta.get("final_loss"),
        "selected_episodes_count": train_meta.get("selected_episodes_count"),
    }
    _save_json(res_path, payload)
    return payload


def _base_model_cfg(**overrides: Any) -> CoFlowConfig:
    kw: dict[str, Any] = dict(
        state_dim=2,
        action_dim=2,
        n_obs_steps=2,
        horizon=16,
        n_action_steps=8,
        image_size=(96, 96),
        crop_size=(84, 84),
        pretrained_vision=True,
        spatial_softmax_kp=64,
        use_spatial_softmax=True,
        use_motion_tokens=True,
        d_model=256,
        n_heads=8,
        n_layers=6,
        use_logit_normal=True,
        logit_normal_uniform_mix=0.2,
        mask_padding=False,
        vel_consistency_weight=0.25,
        num_ode_steps=4,
        ode_solver="midpoint",
    )
    kw.update(overrides)
    return CoFlowConfig(**kw)


def run_suite_a(res_root: Path, ckpt_root: Path) -> None:
    """Suite A: PushT Data-Efficiency Scaling (10%, 25%, 100% x 3 seeds) + ODE/N Pareto."""
    print("\n=== SUITE A: PushT Data-Efficiency Scaling & ODE/CoFlow-Infer Pareto ===", flush=True)
    suite_dir = res_root / "exp1_pusht_scaling"

    scaling_specs = [
        ("pusht_coflow_d10pct", 0.10, 6_000),
        ("pusht_coflow_d25pct", 0.25, 10_000),
        ("pusht_coflow_d100pct", 1.00, 20_000),
    ]

    # Standard eval configs for 10% and 25%
    eval_basic = [
        ("mid4_N1", CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, num_steps=4, solver="midpoint")),
        ("mid4_N8", CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.1, blend_steps=0, num_steps=4, solver="midpoint")),
    ]
    # Rich ODE & CoFlow-Infer Pareto configs for 100%
    eval_full_pareto = [
        ("eul1_N1", CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, num_steps=1, solver="euler")),
        ("eul1_N8", CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.1, consensus_weight=0.2, blend_steps=0, num_steps=1, solver="euler")),
        ("mid2_N1", CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, num_steps=2, solver="midpoint")),
        ("mid2_N8", CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.1, blend_steps=0, num_steps=2, solver="midpoint")),
        ("mid4_N1", CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, num_steps=4, solver="midpoint")),
        ("mid4_N4", CoFlowInferConfig(num_candidates=4, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.1, blend_steps=0, num_steps=4, solver="midpoint")),
        ("mid4_N8", CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.1, blend_steps=0, num_steps=4, solver="midpoint")),
        ("mid4_N16", CoFlowInferConfig(num_candidates=16, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.1, blend_steps=0, num_steps=4, solver="midpoint")),
        ("eul8_N1", CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, num_steps=8, solver="euler")),
        ("eul8_N8", CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.1, blend_steps=0, num_steps=8, solver="euler")),
    ]

    for exp_name, frac, steps in scaling_specs:
        eval_list = eval_full_pareto if frac >= 0.99 else eval_basic
        for seed in SEEDS:
            print(f"\n--- [{exp_name}] seed={seed} frac={frac} steps={steps} ---", flush=True)
            pol, meta = _load_or_train_coflow(
                exp_name, seed, _base_model_cfg(), data_fraction=frac, steps=steps, ckpt_root=ckpt_root
            )
            for tag, icfg in eval_list:
                rp = suite_dir / f"{exp_name}__{tag}" / f"seed_{seed}.json"
                _eval_and_save_seed(
                    pol,
                    icfg,
                    res_path=rp,
                    exp_name=f"{exp_name}__{tag}",
                    seed=seed,
                    data_fraction=frac,
                    n_episodes=50,
                    train_meta=meta,
                )
            del pol
            torch.cuda.empty_cache()


def run_suite_b(res_root: Path, ckpt_root: Path) -> None:
    """Suite B: PushT 100% Component Ablations (compute-matched 10k steps ~15m x 3 seeds + CoFlow-PP 5.68M)."""
    print("\n=== SUITE B: PushT Component Ablations (3 seeds x 50 eps) ===", flush=True)
    suite_dir = res_root / "exp2_ablations"
    abl_steps = 10_000

    ablations: list[tuple[str, CoFlowConfig]] = [
        ("abl_full_10k", _base_model_cfg()),
        ("abl_no_spatial_softmax", _base_model_cfg(use_spatial_softmax=False)),
        ("abl_no_motion_tokens", _base_model_cfg(use_motion_tokens=False)),
        ("abl_no_vel_loss", _base_model_cfg(vel_consistency_weight=0.0)),
        ("abl_pure_logit_normal", _base_model_cfg(use_logit_normal=True, logit_normal_uniform_mix=0.0)),
        ("abl_uniform_time", _base_model_cfg(use_logit_normal=False, logit_normal_uniform_mix=0.0)),
        ("abl_mask_padding", _base_model_cfg(mask_padding=True)),
    ]

    eval_abl = [
        ("mid4_N1", CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, num_steps=4, solver="midpoint")),
        ("mid4_N8", CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.1, blend_steps=0, num_steps=4, solver="midpoint")),
        ("eul1_N1", CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, num_steps=1, solver="euler")),
    ]

    for exp_name, mcfg in ablations:
        for seed in SEEDS:
            print(f"\n--- [{exp_name}] seed={seed} steps={abl_steps} ---", flush=True)
            pol, meta = _load_or_train_coflow(
                exp_name, seed, mcfg, data_fraction=1.0, steps=abl_steps, ckpt_root=ckpt_root
            )
            for tag, icfg in eval_abl:
                rp = suite_dir / f"{exp_name}__{tag}" / f"seed_{seed}.json"
                _eval_and_save_seed(
                    pol,
                    icfg,
                    res_path=rp,
                    exp_name=f"{exp_name}__{tag}",
                    seed=seed,
                    data_fraction=1.0,
                    n_episodes=50,
                    train_meta=meta,
                )
            del pol
            torch.cuda.empty_cache()

    # Also evaluate zero-pretraining lightweight CoFlow-PP (5.68M ConvPyramid + CoordPerceiver, 3 seeds on GPU)
    for seed in SEEDS:
        exp_name = "abl_coflow_pp_5m"
        out_dir = ckpt_root / exp_name / f"seed_{seed}"
        ckpt_dir = out_dir / "ema_checkpoint"
        meta_path = out_dir / "train_meta.json"
        if ckpt_dir.exists() and meta_path.exists():
            print(f"  [RESUME] Reusing CoFlow-PP checkpoint {ckpt_dir}", flush=True)
            pol_pp = CoFlowPPPolicy.from_pretrained(ckpt_dir, device="cuda")
            meta_pp = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            pp_cfg = CoFlowPPConfig(
                state_dim=2,
                action_dim=2,
                n_obs_steps=2,
                horizon=16,
                n_action_steps=8,
                image_size=(96, 96),
                crop_size=(84, 84),
                vision_stem="conv_pyramid",
                num_latents=12,
                num_perceiver_layers=2,
                d_model=192,
                n_heads=6,
                n_layers=4,
                use_logit_normal=True,
                logit_normal_uniform_mix=0.2,
                mask_padding=False,
                vel_consistency_weight=0.25,
            )
            pol_pp, meta_pp = train_coflow_pp(
                pp_cfg,
                repo_id="lerobot/pusht",
                image_key="observation.image",
                output_dir=out_dir,
                data_fraction=1.0,
                subset_seed=seed,
                seed=seed,
                steps=20_000,
                batch_size=128,
                lr=4e-4,
                log_freq=2500,
                device="cuda",
            )

        for tag, icfg in [
            ("mid4_N1", CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, num_steps=4, solver="midpoint")),
            ("mid4_N8", CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, overlap_weight=0.2, jerk_weight=0.05, consensus_weight=1.0, blend_steps=0, num_steps=4, solver="midpoint")),
        ]:
            rp = suite_dir / f"{exp_name}__{tag}" / f"seed_{seed}.json"
            if rp.exists():
                continue
            sm = evaluate_coflow_pp_env(
                pol_pp,
                icfg,
                env_type="pusht",
                env_task="PushT-v0",
                experiment_name=f"{exp_name}__{tag}",
                seeds=[seed],
                n_episodes=50,
            )[0]
            payload = dataclasses.asdict(sm)
            payload["train_meta"] = {
                "n_params": meta_pp.get("n_params"),
                "train_wall_seconds": meta_pp.get("train_wall_seconds"),
                "final_loss": meta_pp.get("final_loss"),
            }
            _save_json(rp, payload)
        del pol_pp
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["a", "b", "all"], default="all")
    args = parser.parse_args()

    configure_local_env()
    res_root = Path("results/sota")
    ckpt_root = Path("outputs/sota")
    res_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    if args.suite in ("a", "all"):
        run_suite_a(res_root, ckpt_root)
    if args.suite in ("b", "all"):
        run_suite_b(res_root, ckpt_root)
    print("\nALL REQUESTED PUSHT SOTA SUITES COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
