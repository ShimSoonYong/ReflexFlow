#!/usr/bin/env python3
"""Resumable overnight multi-seed runner completing SOTA Upgrades 1, 2, 3, and 4."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import torch

from robot_intel.coflow.eval_plugin import evaluate_plugin_coflow_infer
from robot_intel.coflow.fast_baselines import (
    FastBaselinePolicy,
    evaluate_fast_baseline_env,
    train_fast_baseline,
)
from robot_intel.coflow.inference import CoFlowInferConfig
from robot_intel.coflow.model import CoFlowConfig, CoFlowPolicy
from robot_intel.coflow.sim2real_bench import STRESS_PROFILES, evaluate_sim2real_stress
from robot_intel.coflow.train import (
    TrainCoFlowConfig,
    evaluate_coflow_env,
    train_coflow,
    train_coflow_reflow,
)
from robot_intel.config import load_config
from robot_intel.env_paths import configure_local_env

SEEDS = [42, 100, 2026]
RES_ROOT = Path("results/sota_v2")
CKPT_ROOT = Path("outputs/sota_v2")


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _pusht_sota_cfg() -> CoFlowConfig:
    return CoFlowConfig(
        state_dim=2,
        action_dim=2,
        n_obs_steps=2,
        horizon=16,
        n_action_steps=8,
        image_size=(96, 96),
        crop_size=(90, 90),  # Tighter +-3px crop for sharper final-mm alignment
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


def _eval_and_save_coflow(
    pol: CoFlowPolicy,
    icfg: CoFlowInferConfig,
    *,
    res_path: Path,
    exp_name: str,
    seed: int,
    env_type: str = "pusht",
    env_task: str = "PushT-v0",
    n_episodes: int = 50,
    resize_hw: tuple[int, int] | None = None,
    train_meta: dict[str, Any] | None = None,
) -> None:
    if res_path.exists():
        print(f"  [RESUME] Skipping completed {res_path}", flush=True)
        return
    sm = evaluate_coflow_env(
        pol,
        icfg,
        env_type=env_type,
        env_task=env_task,
        experiment_name=exp_name,
        seeds=[seed],
        n_episodes=n_episodes,
        resize_hw=resize_hw,
    )[0]
    payload = dataclasses.asdict(sm)
    if train_meta:
        payload["train_meta"] = {
            k: train_meta.get(k)
            for k in ("n_params", "train_wall_seconds", "peak_train_mem_gb", "final_loss", "stage")
        }
    _save_json(res_path, payload)


# ---------------------------------------------------------------------------
# STAGE 1: PushT SOTA CoFlow-2R (40k Stage 1 + 12k Reflow, drop_n_last_frames=7)
# ---------------------------------------------------------------------------
def run_stage1_pusht_2r() -> None:
    print("\n=== STAGE 1: PushT SOTA CoFlow-2R (40k + 12k Reflow, 3 seeds) ===", flush=True)
    out_suite = RES_ROOT / "stage1_pusht_2r"
    model_cfg = _pusht_sota_cfg()

    da_n8 = lambda k, s: CoFlowInferConfig(
        num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False,
        overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0,
        dispersion_adaptive=True, disp_gate_center=0.025, disp_gate_slope=100.0,
        num_steps=k, solver=s,
    )
    rtc_cfg = lambda k, s: CoFlowInferConfig(
        num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False,
        use_rtc=True, rtc_guidance_weight=0.6, rtc_soft_decay=0.75, blend_steps=0,
        num_steps=k, solver=s,
    )
    plain = lambda k, s: CoFlowInferConfig(
        num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False,
        blend_steps=0, num_steps=k, solver=s,
    )

    for seed in SEEDS:
        # Stage 1: 40k steps, drop_n_last_frames=7, ema_decay=0.998
        s1_dir = CKPT_ROOT / "pusht_coflow_s1_40k" / f"seed_{seed}"
        if (s1_dir / "ema_checkpoint").exists() and (s1_dir / "train_meta.json").exists():
            print(f"  [RESUME] Reusing Stage 1 {s1_dir}", flush=True)
            pol_s1 = CoFlowPolicy.from_pretrained(s1_dir / "ema_checkpoint", device="cuda")
            meta_s1 = json.loads((s1_dir / "train_meta.json").read_text(encoding="utf-8"))
        else:
            tcfg = TrainCoFlowConfig(
                repo_id="lerobot/pusht", image_key="observation.image",
                data_fraction=1.0, subset_seed=seed, seed=seed,
                steps=40_000, batch_size=128, lr=3e-4, vision_lr=1.5e-4,
                weight_decay=1e-4, warmup_steps=500, ema_decay=0.998,
                drop_n_last_frames=7, use_bf16=True, log_freq=4000, device="cuda",
            )
            pol_s1, meta_s1 = train_coflow(model_cfg, tcfg, s1_dir)

        for tag, icfg in [
            ("s1_40k__eul1_N1", plain(1, "euler")),
            ("s1_40k__mid2_N1", plain(2, "midpoint")),
            ("s1_40k__mid4_N1", plain(4, "midpoint")),
            ("s1_40k__mid4_DA_N8", da_n8(4, "midpoint")),
            ("s1_40k__mid4_RTC", rtc_cfg(4, "midpoint")),
        ]:
            _eval_and_save_coflow(
                pol_s1, icfg, res_path=out_suite / tag / f"seed_{seed}.json",
                exp_name=tag, seed=seed, n_episodes=50, train_meta=meta_s1,
            )
        del pol_s1
        torch.cuda.empty_cache()

        # Stage 2: 2-Rectification (Reflow, 12k steps)
        s2_dir = CKPT_ROOT / "pusht_coflow_2r_reflow" / f"seed_{seed}"
        if (s2_dir / "ema_checkpoint").exists() and (s2_dir / "train_meta.json").exists():
            print(f"  [RESUME] Reusing Stage 2 Reflow {s2_dir}", flush=True)
            pol_2r = CoFlowPolicy.from_pretrained(s2_dir / "ema_checkpoint", device="cuda")
            meta_2r = json.loads((s2_dir / "train_meta.json").read_text(encoding="utf-8"))
        else:
            rcfg = TrainCoFlowConfig(
                repo_id="lerobot/pusht", image_key="observation.image",
                data_fraction=1.0, subset_seed=seed, seed=seed,
                steps=12_000, batch_size=128, lr=1.5e-4, vision_lr=5e-5,
                weight_decay=1e-4, warmup_steps=300, ema_decay=0.996,
                drop_n_last_frames=7, use_bf16=True, log_freq=2000, device="cuda",
            )
            pol_2r, meta_2r = train_coflow_reflow(
                s1_dir / "ema_checkpoint", rcfg, s2_dir, teacher_steps=8, real_anchor_weight=0.25
            )

        for tag, icfg in [
            ("coflow_2r__eul1_N1", plain(1, "euler")),
            ("coflow_2r__eul1_DA_N8", da_n8(1, "euler")),
            ("coflow_2r__eul2_N1", plain(2, "euler")),
            ("coflow_2r__mid2_N1", plain(2, "midpoint")),
            ("coflow_2r__mid4_N1", plain(4, "midpoint")),
            ("coflow_2r__mid4_DA_N8", da_n8(4, "midpoint")),
            ("coflow_2r__mid4_RTC", rtc_cfg(4, "midpoint")),
        ]:
            _eval_and_save_coflow(
                pol_2r, icfg, res_path=out_suite / tag / f"seed_{seed}.json",
                exp_name=tag, seed=seed, n_episodes=50, train_meta=meta_2r,
            )
        del pol_2r
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# STAGE 2: Head-to-Head Fast 1-Step Baselines (ConsistencyPolicy, FlowPolicy, ShortcutPolicy)
# ---------------------------------------------------------------------------
def run_stage2_fast_baselines() -> None:
    print("\n=== STAGE 2: Fast 1-Step Baselines on PushT (20k steps x 3 seeds) ===", flush=True)
    out_suite = RES_ROOT / "stage2_fast_baselines"
    model_cfg = _pusht_sota_cfg()

    for algo in ("flowpolicy", "shortcut", "consistency"):
        for seed in SEEDS:
            ckpt_dir = CKPT_ROOT / f"pusht_{algo}_20k" / f"seed_{seed}"
            if (ckpt_dir / "ema_checkpoint").exists() and (ckpt_dir / "train_meta.json").exists():
                print(f"  [RESUME] Reusing {algo} {ckpt_dir}", flush=True)
                pol = FastBaselinePolicy.from_pretrained(ckpt_dir / "ema_checkpoint", device="cuda")
                meta = json.loads((ckpt_dir / "train_meta.json").read_text(encoding="utf-8"))
            else:
                tcfg = TrainCoFlowConfig(
                    repo_id="lerobot/pusht", image_key="observation.image",
                    data_fraction=1.0, subset_seed=seed, seed=seed,
                    steps=20_000, batch_size=128, lr=3e-4, vision_lr=1.5e-4,
                    weight_decay=1e-4, warmup_steps=500, ema_decay=0.996,
                    drop_n_last_frames=7, use_bf16=True, log_freq=2500, device="cuda",
                )
                pol, meta = train_fast_baseline(algo, model_cfg, tcfg, ckpt_dir)

            for k_steps in (1, 2, 4):
                tag = f"baseline_{algo}__K{k_steps}"
                rp = out_suite / tag / f"seed_{seed}.json"
                if rp.exists():
                    print(f"  [RESUME] Skipping {rp}", flush=True)
                    continue
                sm = evaluate_fast_baseline_env(
                    pol, num_steps=k_steps, h_exec=8, experiment_name=tag, seeds=[seed], n_episodes=50
                )[0]
                payload = dataclasses.asdict(sm)
                payload["train_meta"] = {
                    k: meta.get(k) for k in ("n_params", "train_wall_seconds", "peak_train_mem_gb", "final_loss")
                }
                _save_json(rp, payload)
            del pol
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# STAGE 3: High-Resolution (240x320) Bimanual 14-DoF ALOHA Insertion
# ---------------------------------------------------------------------------
def run_stage3_aloha_hi() -> None:
    print("\n=== STAGE 3: High-Res (240x320) Bimanual 14-DoF ALOHA Insertion (3 seeds) ===", flush=True)
    out_suite = RES_ROOT / "stage3_aloha_hires"
    model_cfg = CoFlowConfig(
        state_dim=14,
        action_dim=14,
        n_obs_steps=2,
        horizon=64,
        n_action_steps=50,
        image_size=(240, 320),
        crop_size=(216, 288),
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
        ("aloha_240p__mid4_h50_N1", CoFlowInferConfig(num_candidates=1, h_nom=50, h_min=50, h_max=50, adaptive_horizon=False, blend_steps=0, num_steps=4, solver="midpoint")),
        ("aloha_240p__mid4_h50_DA_N8", CoFlowInferConfig(num_candidates=8, h_nom=50, h_min=50, h_max=50, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0, dispersion_adaptive=True, disp_gate_center=0.025, num_steps=4, solver="midpoint")),
        ("aloha_240p__mid4_h50_RTC", CoFlowInferConfig(num_candidates=1, h_nom=50, h_min=50, h_max=50, adaptive_horizon=False, use_rtc=True, rtc_guidance_weight=0.6, rtc_soft_decay=0.75, blend_steps=0, num_steps=4, solver="midpoint")),
    ]

    for seed in SEEDS:
        out_dir = CKPT_ROOT / "aloha_240p_coflow" / f"seed_{seed}"
        if (out_dir / "ema_checkpoint").exists() and (out_dir / "train_meta.json").exists():
            print(f"  [RESUME] Reusing ALOHA 240p {out_dir}", flush=True)
            pol = CoFlowPolicy.from_pretrained(out_dir / "ema_checkpoint", device="cuda")
            meta = json.loads((out_dir / "train_meta.json").read_text(encoding="utf-8"))
        else:
            tcfg = TrainCoFlowConfig(
                repo_id="lerobot/aloha_sim_insertion_human",
                image_key="observation.images.top",
                resize_hw=(240, 320),
                data_fraction=1.0, subset_seed=seed, seed=seed,
                steps=16_000, batch_size=32, lr=3e-4, vision_lr=1.5e-4,
                weight_decay=1e-4, warmup_steps=500, ema_decay=0.996,
                drop_n_last_frames=7, use_bf16=True, log_freq=2000, device="cuda",
            )
            pol, meta = train_coflow(model_cfg, tcfg, out_dir)

        for tag, icfg in eval_cfgs:
            _eval_and_save_coflow(
                pol, icfg, res_path=out_suite / tag / f"seed_{seed}.json",
                exp_name=tag, seed=seed, env_type="aloha", env_task="AlohaInsertion-v0",
                n_episodes=20, resize_hw=(240, 320), train_meta=meta,
            )
        del pol
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# STAGE 4: Item 3 — High-Power DDIM-10 (150 eps) & Full LIBERO-40 DA-CoFlow vs RTC
# ---------------------------------------------------------------------------
def run_stage4_plugin_libero40() -> None:
    print("\n=== STAGE 4: High-Power DDIM-10 (150 eps) & Full LIBERO-40 DA-CoFlow vs RTC ===", flush=True)
    out_suite = RES_ROOT / "stage4_da_coflow_vs_rtc"

    # 4A: High-power PushT Diffusion DDIM-10 (3 seeds x 50 eps = 150 eps/arm!)
    diff_specs = [
        ("hp_diff_ddim10_N1", CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, blend_steps=0)),
        ("hp_diff_ddim10_DA_N8", CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, overlap_weight=0.3, jerk_weight=0.05, consensus_weight=1.0, blend_steps=0, dispersion_adaptive=True, disp_gate_center=0.02, disp_gate_slope=100.0)),
    ]
    for name, icfg in diff_specs:
        pending = [s for s in SEEDS if not (out_suite / name / f"seed_{s}.json").exists()]
        if not pending:
            print(f"  [RESUME] Skipping completed {name}", flush=True)
            continue
        cfg = load_config("configs/pusht_diffusion.yaml")
        runs, _ = evaluate_plugin_coflow_infer(
            cfg, icfg, seeds=pending, n_episodes=50, experiment_name=name,
            policy_config_overrides={"noise_scheduler_type": "DDIM", "num_inference_steps": 10},
        )
        for sm in runs:
            _save_json(out_suite / name / f"seed_{sm.seed}.json", dataclasses.asdict(sm))
        torch.cuda.empty_cache()

    # 4B: Full LIBERO-40 (all 4 suites x 10 tasks x 3 seeds x 2 eps = 240 eps/method!)
    libero_suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    vla_methods = [
        ("vla_K2_h25_N1", CoFlowInferConfig(num_candidates=1, h_nom=25, h_min=25, h_max=25, adaptive_horizon=False, blend_steps=0, num_steps=2)),
        ("vla_K2_h25_DA_N4", CoFlowInferConfig(num_candidates=4, h_nom=25, h_min=25, h_max=25, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0, dispersion_adaptive=True, disp_gate_center=0.025, disp_gate_slope=100.0, num_steps=2)),
        ("vla_K2_h25_RTC", CoFlowInferConfig(num_candidates=1, h_nom=25, h_min=25, h_max=25, adaptive_horizon=False, use_rtc=True, rtc_guidance_weight=0.6, rtc_soft_decay=0.75, blend_steps=0, num_steps=2)),
    ]
    for lsuite in libero_suites:
        for mname, icfg in vla_methods:
            exp_name = f"{mname}__{lsuite}"
            pending = [s for s in SEEDS if not (out_suite / exp_name / f"seed_{s}.json").exists()]
            if not pending:
                print(f"  [RESUME] Skipping completed {exp_name}", flush=True)
                continue
            cfg = load_config("configs/libero_smolvla.yaml")
            runs, _ = evaluate_plugin_coflow_infer(
                cfg, icfg, seeds=pending, n_episodes=2, experiment_name=exp_name,
                env_task_override=lsuite, policy_config_overrides={"num_steps": 2},
            )
            for sm in runs:
                _save_json(out_suite / exp_name / f"seed_{sm.seed}.json", dataclasses.asdict(sm))
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# STAGE 5: Item 4 — Sim-to-Real HIL Stress & Edge-Deadline Suite
# ---------------------------------------------------------------------------
def run_stage5_sim2real_hil() -> None:
    print("\n=== STAGE 5: Sim-to-Real HIL Stress & Real-Time Edge Deadline Suite ===", flush=True)
    out_suite = RES_ROOT / "stage5_sim2real_hil"

    # Use trained CoFlow-2R seed checkpoints if available, else fallback to CoFlow 20k
    ckpt_template = (
        CKPT_ROOT / "pusht_coflow_2r_reflow" / "seed_{seed}" / "ema_checkpoint"
        if (CKPT_ROOT / "pusht_coflow_2r_reflow" / "seed_42" / "ema_checkpoint").exists()
        else Path("outputs/sota/pusht_coflow_d100pct") / "seed_{seed}" / "ema_checkpoint"
    )
    print(f"  Using checkpoint family: {ckpt_template}", flush=True)

    configs: list[tuple[str, CoFlowInferConfig, str]] = [
        ("coflow2r_eul1_N1_gpu", CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, blend_steps=0, num_steps=1, solver="euler"), "cuda"),
        ("coflow2r_eul1_DA_N8_gpu", CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0, dispersion_adaptive=True, disp_gate_center=0.025, num_steps=1, solver="euler"), "cuda"),
        ("coflow2r_mid4_DA_N8_gpu", CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0, dispersion_adaptive=True, disp_gate_center=0.025, num_steps=4, solver="midpoint"), "cuda"),
        ("coflow2r_mid4_RTC_gpu", CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, use_rtc=True, rtc_guidance_weight=0.6, rtc_soft_decay=0.75, blend_steps=0, num_steps=4, solver="midpoint"), "cuda"),
    ]

    for cname, icfg, dev in configs:
        for scfg in STRESS_PROFILES:
            rp = out_suite / f"{cname}__{scfg.name}.json"
            if rp.exists():
                print(f"  [RESUME] Skipping {rp}", flush=True)
                continue
            pol = CoFlowPolicy.from_pretrained(str(ckpt_template).format(seed=42), device=dev)
            res = evaluate_sim2real_stress(pol, icfg, scfg, seeds=SEEDS, n_episodes=30, device_override=dev)
            _save_json(rp, res)
            print(
                f"  [HIL {cname:24s} | {scfg.name:20s}] SR={res['sr_mean']:5.1f}±{res['sr_std']:4.1f}% "
                f"MaxR={res['maxr_mean']:.3f} p95={res['p95_ms_mean']:5.1f}ms Hz={res['hz_mean']:5.1f} "
                f"50Hz={res['deadline_50hz_pct']:5.1f}% 100Hz={res['deadline_100hz_pct']:5.1f}%",
                flush=True,
            )
            del pol
            torch.cuda.empty_cache()

    # Edge CPU-only real-time deadline check on clean_nominal (seed 42, 20 eps)
    cpu_rp = out_suite / "coflow2r_eul1_N1_cpu_edge__clean_nominal.json"
    if not cpu_rp.exists():
        pol_cpu = CoFlowPolicy.from_pretrained(str(ckpt_template).format(seed=42), device="cpu")
        icfg_cpu = CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, blend_steps=0, num_steps=1, solver="euler")
        res_cpu = evaluate_sim2real_stress(pol_cpu, icfg_cpu, STRESS_PROFILES[0], seeds=[42], n_episodes=20, device_override="cpu")
        _save_json(cpu_rp, res_cpu)
        print(
            f"  [CPU EDGE coflow2r_eul1_N1] SR={res_cpu['sr_mean']:5.1f}% MaxR={res_cpu['maxr_mean']:.3f} "
            f"p95={res_cpu['p95_ms_mean']:5.1f}ms Hz={res_cpu['hz_mean']:5.1f} 50Hz={res_cpu['deadline_50hz_pct']:5.1f}%",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["1_pusht_2r", "2_fast_baselines", "3_aloha_hi", "4_plugin_libero40", "5_sim2real_hil", "all"],
        required=True,
    )
    args = parser.parse_args()
    configure_local_env()
    RES_ROOT.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)

    if args.stage in ("4_plugin_libero40", "all"):
        run_stage4_plugin_libero40()
    if args.stage in ("1_pusht_2r", "all"):
        run_stage1_pusht_2r()
    if args.stage in ("5_sim2real_hil", "all"):
        run_stage5_sim2real_hil()
    if args.stage in ("2_fast_baselines", "all"):
        run_stage2_fast_baselines()
    if args.stage in ("3_aloha_hi", "all"):
        run_stage3_aloha_hi()
    print("\nALL REQUESTED SOTA V2 STAGES COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
