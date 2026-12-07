#!/usr/bin/env python3
"""Resumable multi-seed SOTA benchmark runner for Suite C (ALOHA Insertion) & Suite D (Plug-In CoFlow-Infer)."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import torch

from robot_intel.coflow.eval_plugin import evaluate_plugin_coflow_infer
from robot_intel.coflow.inference import CoFlowInferConfig
from robot_intel.coflow.model import CoFlowConfig, CoFlowPolicy
from robot_intel.coflow.train import TrainCoFlowConfig, evaluate_coflow_env, train_coflow
from robot_intel.config import load_config
from robot_intel.env_paths import configure_local_env

SEEDS = [42, 100, 2026]


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_suite_c(res_root: Path, ckpt_root: Path) -> None:
    """Suite C: Bimanual 14-DoF ALOHA-Sim AlohaInsertion-v0 (CoFlowPolicy, 3 seeds x 20 eps)."""
    print("\n=== SUITE C: Bimanual 14-DoF ALOHA Insertion (3 seeds x 20 eps) ===", flush=True)
    suite_dir = res_root / "exp3_aloha_insertion"
    exp_name = "aloha_insertion_coflow"

    model_cfg = CoFlowConfig(
        state_dim=14,
        action_dim=14,
        n_obs_steps=2,
        horizon=64,
        n_action_steps=32,
        image_size=(120, 160),
        crop_size=(108, 144),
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

    eval_cfgs = [
        ("mid4_h32_N1", CoFlowInferConfig(num_candidates=1, h_nom=32, h_min=32, h_max=32, adaptive_horizon=False, num_steps=4, solver="midpoint")),
        ("mid4_h32_N8", CoFlowInferConfig(num_candidates=8, h_nom=32, h_min=32, h_max=32, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.1, blend_steps=0, num_steps=4, solver="midpoint")),
        ("mid4_h50_N1", CoFlowInferConfig(num_candidates=1, h_nom=50, h_min=50, h_max=50, adaptive_horizon=False, num_steps=4, solver="midpoint")),
        ("mid4_h50_N8", CoFlowInferConfig(num_candidates=8, h_nom=50, h_min=50, h_max=50, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.1, blend_steps=0, num_steps=4, solver="midpoint")),
    ]

    for seed in SEEDS:
        out_dir = ckpt_root / exp_name / f"seed_{seed}"
        ckpt_dir = out_dir / "ema_checkpoint"
        meta_path = out_dir / "train_meta.json"
        if ckpt_dir.exists() and meta_path.exists():
            print(f"  [RESUME] Reusing ALOHA checkpoint {ckpt_dir}", flush=True)
            pol = CoFlowPolicy.from_pretrained(ckpt_dir, device="cuda")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            train_cfg = TrainCoFlowConfig(
                repo_id="lerobot/aloha_sim_insertion_human",
                image_key="observation.images.top",
                resize_hw=(120, 160),
                data_fraction=1.0,
                subset_seed=seed,
                seed=seed,
                steps=15_000,
                batch_size=64,
                lr=3e-4,
                vision_lr=1.5e-4,
                weight_decay=1e-4,
                warmup_steps=500,
                ema_decay=0.995,
                use_bf16=True,
                log_freq=1500,
                device="cuda",
            )
            pol, meta = train_coflow(model_cfg, train_cfg, out_dir)

        for tag, icfg in eval_cfgs:
            rp = suite_dir / f"{exp_name}__{tag}" / f"seed_{seed}.json"
            if rp.exists():
                print(f"  [RESUME] Skipping completed ALOHA eval {rp}", flush=True)
                continue
            sm = evaluate_coflow_env(
                pol,
                icfg,
                env_type="aloha",
                env_task="AlohaInsertion-v0",
                experiment_name=f"{exp_name}__{tag}",
                seeds=[seed],
                n_episodes=20,
                data_fraction=1.0,
                resize_hw=(120, 160),
            )[0]
            payload = dataclasses.asdict(sm)
            payload["train_meta"] = {
                "n_params": meta.get("n_params"),
                "train_wall_seconds": meta.get("train_wall_seconds"),
                "peak_train_mem_gb": meta.get("peak_train_mem_gb"),
                "final_loss": meta.get("final_loss"),
            }
            _save_json(rp, payload)
        del pol
        torch.cuda.empty_cache()


def run_suite_d(res_root: Path) -> None:
    """Suite D: Zero-Retraining CoFlow-Infer Plug-In on Pretrained Hub DiffusionPolicy & SmolVLA."""
    print("\n=== SUITE D: Zero-Retraining CoFlow-Infer Plug-In (DiffusionPolicy & SmolVLA) ===", flush=True)
    suite_dir = res_root / "exp4_plugin_coflow_infer"

    # D1: Pretrained lerobot/diffusion_pusht (DDIM-10, 3 seeds x 20 eps)
    diff_specs = [
        ("plugin_diff_ddim10_N1", CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False)),
        ("plugin_diff_ddim10_N8_cons", CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, overlap_weight=0.2, jerk_weight=0.05, consensus_weight=1.0, blend_steps=0)),
        ("plugin_diff_ddim10_N8_ov", CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.1, blend_steps=0)),
    ]
    for name, icfg in diff_specs:
        pending = [s for s in SEEDS if not (suite_dir / name / f"seed_{s}.json").exists()]
        if not pending:
            print(f"  [RESUME] Skipping completed {name}", flush=True)
            continue
        cfg = load_config("configs/pusht_diffusion.yaml")
        seed_runs, _ = evaluate_plugin_coflow_infer(
            cfg,
            icfg,
            seeds=pending,
            n_episodes=20,
            experiment_name=name,
            policy_config_overrides={"noise_scheduler_type": "DDIM", "num_inference_steps": 10},
        )
        for sm in seed_runs:
            _save_json(suite_dir / name / f"seed_{sm.seed}.json", dataclasses.asdict(sm))
        torch.cuda.empty_cache()

    # D2: Pretrained lerobot/smolvla_libero (K=2 KV-cache broadcast, libero_spatial tasks 0-4, 3 seeds x 2 eps/task = 30 eps)
    vla_specs = [
        ("plugin_smolvla_spatial_K2_N1", CoFlowInferConfig(num_candidates=1, h_nom=50, h_min=50, h_max=50, adaptive_horizon=False, num_steps=2)),
        ("plugin_smolvla_spatial_K2_N4", CoFlowInferConfig(num_candidates=4, h_nom=50, h_min=50, h_max=50, adaptive_horizon=False, overlap_weight=0.2, jerk_weight=0.05, consensus_weight=1.0, blend_steps=0, num_steps=2)),
        ("plugin_smolvla_spatial_K2_N1_h25", CoFlowInferConfig(num_candidates=1, h_nom=25, h_min=25, h_max=25, adaptive_horizon=False, num_steps=2)),
        ("plugin_smolvla_spatial_K2_N4_h25", CoFlowInferConfig(num_candidates=4, h_nom=25, h_min=25, h_max=25, adaptive_horizon=False, overlap_weight=0.5, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0, num_steps=2)),
    ]
    for name, icfg in vla_specs:
        pending = [s for s in SEEDS if not (suite_dir / name / f"seed_{s}.json").exists()]
        if not pending:
            print(f"  [RESUME] Skipping completed {name}", flush=True)
            continue
        cfg = load_config("configs/libero_smolvla.yaml")
        seed_runs, _ = evaluate_plugin_coflow_infer(
            cfg,
            icfg,
            seeds=pending,
            n_episodes=2,
            experiment_name=name,
            env_task_override="libero_spatial",
            task_ids=[0, 1, 2, 3, 4],
            policy_config_overrides={"num_steps": 2},
        )
        for sm in seed_runs:
            _save_json(suite_dir / name / f"seed_{sm.seed}.json", dataclasses.asdict(sm))
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["c", "d", "all"], default="all")
    args = parser.parse_args()

    configure_local_env()
    res_root = Path("results/sota")
    ckpt_root = Path("outputs/sota")
    res_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    if args.suite in ("c", "all"):
        run_suite_c(res_root, ckpt_root)
    if args.suite in ("d", "all"):
        run_suite_d(res_root)
    print("\nALL REQUESTED ALOHA & PLUG-IN SUITES COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
