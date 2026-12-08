#!/usr/bin/env python3
"""Comprehensive 3-Seed SOTA Benchmark Suite for CoFlow-Zip v2 (RepDW + QAT-STE + DrQ-v2 + Anchored 2R).

Stages:
  - `cpu_bench`:  Measure unfused vs fused RepDW CPU encoder latency at 96p and 480p.
  - `pusht`:      Train 3 independent seeds {42, 100, 2026} of CoFlow-Zip v2 (684B int8 QAT-STE wire)
                  + Stage-2 Real-Anchored Latent 2-Rectification, evaluate 5 solver/sampler arms (150 eps/arm),
                  and promote verified champions with provenance + statistical gates.
  - `pusht_32m`:  VRAM-reinvested 32M DiT-1D + T_obs=4 CoFlow-Zip v2-Large (3 seeds) if further headroom exists.
  - `hil`:        Full 5-profile Sim-to-Real HIL perturbation stress (3 seeds x 30 eps) + CPU-only edge (0 MB GPU).
  - `aloha480p`:  Native 480x640 bimanual 14-DoF AlohaInsertion-v0 (3 seeds x 20 eps) completing Study 4.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robot_intel.coflow.async_runtime import evaluate_heterogeneous_env
from robot_intel.coflow.cpu_compressor import (
    CompressorAugConfig,
    CPUCompressorConfig,
    DeployedCPUEncoder,
    DWConvCPUEncoder,
    RepDWCPUEncoder,
    TrainCompressorConfig,
    build_or_train_cpu_compressor,
    encode_dataset_with_cpu_compressor,
    recommended_cpu_threads,
)
from robot_intel.coflow.inference import CoFlowInferConfig
from robot_intel.coflow.latent_policy import (
    LatentCoFlowConfig,
    LatentCoFlowPolicy,
    TrainLatentCoFlowConfig,
    train_joint_coflow_zip,
    train_latent_coflow,
)
from robot_intel.coflow.sim2real_bench import STRESS_PROFILES
from robot_intel.env_paths import configure_local_env, project_root
from robot_intel.overnight.gates import PromotionGateSpec, evaluate_promotion_gate
from robot_intel.overnight.io_utils import atomic_write_json, read_json_safe
from robot_intel.provenance import capture_provenance

SEEDS = [42, 100, 2026]
RES_V2 = Path("results/cpu_zip/v2_sota")
CKPT_V2 = Path("outputs/cpu_zip_v2")


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_cpu_reparam_bench() -> dict[str, Any]:
    """Benchmark exact CPU latency before vs after RepDW structural reparameterization."""
    print("\n=== STAGE: RepDW Structural Reparameterization CPU Latency Benchmark ===", flush=True)
    threads = recommended_cpu_threads(8)
    torch.set_num_threads(threads)
    rows: list[dict[str, Any]] = []

    for hw in ((96, 96), (240, 320), (480, 640)):
        cfg_v1 = CPUCompressorConfig(arch="coflow_zip", image_size=hw, latent_dtype="int8")
        enc_v1 = DWConvCPUEncoder(cfg_v1).eval().to(memory_format=torch.channels_last)

        cfg_v2 = CPUCompressorConfig(arch="coflow_zip_v2", image_size=hw, latent_dtype="int8")
        enc_v2_unfused = RepDWCPUEncoder(cfg_v2, deploy=False).eval().to(memory_format=torch.channels_last)
        enc_v2_fused = RepDWCPUEncoder(cfg_v2, deploy=False).eval()
        enc_v2_fused.load_state_dict(enc_v2_unfused.state_dict())
        enc_v2_fused.fuse_reparam()
        enc_v2_fused = enc_v2_fused.to(memory_format=torch.channels_last)

        x = torch.rand(1, 3, hw[0], hw[1]).contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():
            max_diff = float((enc_v2_unfused(x).to_flat() - enc_v2_fused(x).to_flat()).abs().max().item())

        for label, mod in [
            ("dwconv_v1", enc_v1),
            ("repdw_v2_unfused", enc_v2_unfused),
            ("repdw_v2_fused", enc_v2_fused),
        ]:
            n_params = sum(p.numel() for p in mod.parameters())
            with torch.inference_mode():
                for _ in range(15):
                    _ = mod(x)
                times = []
                n_it = 120 if hw[0] <= 120 else 40
                for _ in range(n_it):
                    t0 = time.perf_counter()
                    pkt = mod(x)
                    _ = pkt.pack_wire("int8")
                    times.append((time.perf_counter() - t0) * 1000.0)
            arr = np.asarray(times, dtype=np.float64)
            row = {
                "hw": list(hw),
                "model": label,
                "cpu_threads": threads,
                "params": n_params,
                "mean_ms": round(float(np.mean(arr)), 3),
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "hz": round(1000.0 / max(1e-6, float(np.mean(arr))), 1),
                "fusion_max_abs_diff": round(max_diff, 7) if "v2" in label else 0.0,
            }
            rows.append(row)
            print(
                f"  [{hw[0]}x{hw[1]} {label:18s}] params={n_params:,} "
                f"mean={row['mean_ms']:.2f}ms p95={row['p95_ms']:.2f}ms ({row['hz']:.1f} Hz)",
                flush=True,
            )

    out = {
        "cpu_threads": threads,
        "rows": rows,
        "provenance": capture_provenance(),
    }
    atomic_write_json(RES_V2 / "cpu_reparam_latency.json", out)
    return out


def _aggregate_seed_evals(seed_payloads: list[dict[str, Any]], trial_id: str, benchmark: str) -> dict[str, Any]:
    all_eps = [ep for p in seed_payloads for ep in p["episodes"]]
    agg_tel: dict[str, float] = {}
    if seed_payloads:
        for k in seed_payloads[0]["telemetry"]:
            vals = [float(p["telemetry"][k]) for p in seed_payloads if k in p["telemetry"]]
            agg_tel[k] = round(float(np.mean(vals)), 5) if vals else 0.0
    return {
        "trial_id": trial_id,
        "benchmark": benchmark,
        "executor": "coflow_zip_v2_sota",
        "seeds": [int(p["seed"]) for p in seed_payloads],
        "n_episodes": len(all_eps),
        "success_rate": float(np.mean([p["success_rate"] for p in seed_payloads])),
        "success_rate_std": float(np.std([p["success_rate"] for p in seed_payloads])),
        "mean_max_reward": float(np.mean([p["mean_max_reward"] for p in seed_payloads])),
        "mean_max_reward_std": float(np.std([p["mean_max_reward"] for p in seed_payloads])),
        "peak_gpu_vram_mb": float(np.max([p["peak_gpu_vram_mb"] for p in seed_payloads])),
        "telemetry": agg_tel,
        "seed_results": seed_payloads,
        "episodes": all_eps,
        "provenance": capture_provenance(),
    }


def _maybe_promote_champion(agg: dict[str, Any], benchmark: str, gate_spec: PromotionGateSpec) -> None:
    champ_path = project_root() / "results" / "champions" / f"{benchmark}.json"
    prev = read_json_safe(champ_path)
    dec = evaluate_promotion_gate(prev, agg, gate_spec)
    agg["gate_decision"] = dec.to_dict()
    if dec.promoted:
        atomic_write_json(champ_path, agg)
        print(f"  [PROMOTED -> {benchmark}] {agg['trial_id']}: {dec.reason}", flush=True)
    else:
        print(f"  [GATE NOTE -> {benchmark}] {agg['trial_id']}: {dec.reason}", flush=True)


def run_pusht_v2(
    *,
    tag: str = "v2_base_int8",
    d_model: int = 256,
    n_heads: int = 8,
    n_layers: int = 6,
    n_obs_steps: int = 2,
    latent_dtype: str = "int8",
    joint_steps: int = 25_000,
    reflow_steps: int = 12_000,
    batch_size: int = 128,
    n_episodes: int = 50,
    seeds: list[int] = SEEDS,
) -> dict[str, Any]:
    """Train 3 independent seeds of CoFlow-Zip v2 + Anchored 2R and evaluate 5 inference arms."""
    print(
        f"\n=== STAGE: PushT 3-Seed CoFlow-Zip v2 (`{tag}`, d={d_model}, L={n_layers}, "
        f"T={n_obs_steps}, {latent_dtype}, {joint_steps} + {reflow_steps} 2R steps) ===",
        flush=True,
    )
    comp_cfg = CPUCompressorConfig(
        arch="coflow_zip_v2",
        image_size=(96, 96),
        state_dim=2,
        action_dim=2,
        num_kp=48,
        num_tokens=8,
        token_dim=64,
        global_dim=64,
        latent_dtype=latent_dtype,
    )
    pol_cfg = LatentCoFlowConfig(
        num_kp=48,
        num_tokens=8,
        token_dim=64,
        global_dim=64,
        state_dim=2,
        action_dim=2,
        n_obs_steps=n_obs_steps,
        horizon=16,
        n_action_steps=8,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        kp_noise_std=0.002,
        tok_noise_std=0.008,
        state_noise_std=0.002,
    )
    aug_cfg = CompressorAugConfig(
        enabled=True,
        prob=0.75,
        gain_range=(0.85, 1.15),
        bias_std=0.03,
        noise_std=0.025,
        max_shift_px=4,
    )

    arm_specs = [
        ("s1_mid2_DA_N8", False, CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=True, num_steps=2, solver="midpoint")),
        ("s1_1nfe_DA_N8", False, CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=True, num_steps=1, solver="euler")),
        ("2r_1nfe_N1", True, CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=False, num_steps=1, solver="euler")),
        ("2r_1nfe_DA_N8", True, CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=True, num_steps=1, solver="euler")),
        ("2r_mid2_DA_N8", True, CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=True, num_steps=2, solver="midpoint")),
    ]
    arm_results: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in arm_specs}
    threads = recommended_cpu_threads(6)

    for seed in seeds:
        ckpt_dir = CKPT_V2 / tag / f"seed_{seed}"
        enc_path = ckpt_dir / "cpu_encoder"
        s1_path = ckpt_dir / "ema_checkpoint"
        r2_path = ckpt_dir / "reflow_2r" / "ema_checkpoint"

        if (enc_path / "cpu_encoder.pt").exists() and (s1_path / "model.pt").exists() and (r2_path / "model.pt").exists():
            print(f"  [RESUME] Reusing trained {tag} seed={seed} from {ckpt_dir}", flush=True)
            deployed = DeployedCPUEncoder.from_pretrained(enc_path)
            s1_pol = LatentCoFlowPolicy.from_pretrained(s1_path, device="cuda")
            r2_pol = LatentCoFlowPolicy.from_pretrained(r2_path, device="cuda")
        else:
            deployed, s1_pol, tmeta = train_joint_coflow_zip(
                comp_cfg,
                pol_cfg,
                ckpt_dir,
                repo_id="lerobot/pusht",
                image_key="observation.image",
                seed=seed,
                steps=joint_steps,
                batch_size=batch_size,
                lr_encoder=4e-4,
                lr_policy=3e-4,
                ema_decay=0.996,
                drop_n_last_frames=7,
                aug=aug_cfg,
                qat_ste=True,
                reflow_steps=reflow_steps,
                reflow_anchor_weight=0.25,
                log_freq=max(2500, joint_steps // 5),
            )
            print(
                f"  [TRAINED {tag} s={seed}] wall={tmeta['train_wall_seconds']}s "
                f"peak_vram={tmeta['peak_train_mem_gb']}GB params_cpu={tmeta['cpu_encoder_params']:,}",
                flush=True,
            )
            r2_pol = LatentCoFlowPolicy.from_pretrained(r2_path, device="cuda")

        for arm_name, use_2r, icfg in arm_specs:
            res_p = RES_V2 / f"{tag}__{arm_name}" / f"seed_{seed}.json"
            existing = read_json_safe(res_p)
            if existing is not None:
                print(f"  [RESUME] Loaded {res_p}", flush=True)
                arm_results[arm_name].append(existing)
                continue
            pol = r2_pol if use_2r else s1_pol
            payload = evaluate_heterogeneous_env(
                deployed,
                pol,
                icfg,
                env_type="pusht",
                env_task="PushT-v0",
                seeds=[seed],
                n_episodes=n_episodes,
                mode="async_pipelined",
                cpu_threads=threads,
                experiment_name=f"{tag}__{arm_name}",
            )[0]
            atomic_write_json(res_p, payload)
            arm_results[arm_name].append(payload)

        del s1_pol, r2_pol, deployed
        _cleanup()

    summary: dict[str, Any] = {}
    gate_50hz = PromotionGateSpec(min_sr_delta=0.01, max_vram_mb=7500.0, min_deadline_50hz_pct=95.0, max_p95_ms=25.0)
    gate_highacc = PromotionGateSpec(min_sr_delta=0.01, max_vram_mb=7500.0, min_deadline_50hz_pct=80.0, max_p95_ms=80.0)

    for arm_name, payloads in arm_results.items():
        agg = _aggregate_seed_evals(payloads, f"{tag}__{arm_name}", "pusht_cpu_zip")
        atomic_write_json(RES_V2 / f"{tag}__{arm_name}" / "aggregate.json", agg)
        summary[arm_name] = {
            "sr_pct": round(agg["success_rate"] * 100.0, 2),
            "sr_std_pct": round(agg["success_rate_std"] * 100.0, 2),
            "max_reward": round(agg["mean_max_reward"], 4),
            "hz": agg["telemetry"].get("control_hz", 0.0),
            "p95_ms": agg["telemetry"].get("e2e_p95_ms", 0.0),
            "dl50_pct": agg["telemetry"].get("deadline_50hz_pct", 0.0),
            "vram_mb": agg["peak_gpu_vram_mb"],
            "wire_bytes": agg["telemetry"].get("wire_bytes_per_frame", 0.0),
        }
        print(
            f"  [SUMMARY {tag}__{arm_name}] SR={summary[arm_name]['sr_pct']:.1f}±{summary[arm_name]['sr_std_pct']:.1f}% "
            f"MaxR={summary[arm_name]['max_reward']:.3f} Hz={summary[arm_name]['hz']:.1f} "
            f"p95={summary[arm_name]['p95_ms']:.1f}ms 50Hz={summary[arm_name]['dl50_pct']:.1f}% "
            f"VRAM={summary[arm_name]['vram_mb']:.1f}MB wire={summary[arm_name]['wire_bytes']:.0f}B",
            flush=True,
        )
        if "1nfe" in arm_name:
            _maybe_promote_champion(agg, "pusht_cpu_zip", gate_50hz)
        else:
            _maybe_promote_champion(agg, "pusht_cpu_zip_highacc", gate_highacc)

    atomic_write_json(RES_V2 / f"{tag}__summary.json", summary)
    return summary


def run_hil_v2(
    *,
    tag: str = "v2_base_int8",
    use_reflow: bool = True,
    n_episodes: int = 30,
    seeds: list[int] = SEEDS,
) -> dict[str, Any]:
    """Run full 5-profile Sim-to-Real HIL perturbation stress + CPU-only edge on CoFlow-Zip v2."""
    print(f"\n=== STAGE: Full 5-Profile HIL Stress & CPU-Edge on `{tag}` (2R={use_reflow}) ===", flush=True)
    out_dir = RES_V2 / "hil_5profile"
    threads = recommended_cpu_threads(6)

    modes_and_cfgs = [
        (
            "v2_2r_1nfe_DA_N8_async",
            "async_pipelined",
            "cuda",
            CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=True, num_steps=1, solver="euler"),
            STRESS_PROFILES,
        ),
        (
            "v2_2r_1nfe_N1_cpu_edge",
            "cpu_only",
            "cpu",
            CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=False, num_steps=1, solver="euler"),
            [STRESS_PROFILES[0], STRESS_PROFILES[3]],  # clean_nominal + visual_sensor_noise on 0-GPU CPU edge
        ),
    ]

    summary: dict[str, Any] = {}
    for arm_label, mode, dev, icfg, profiles in modes_and_cfgs:
        summary[arm_label] = {}
        for prof in profiles:
            out_p = out_dir / f"{arm_label}__{prof.name}.json"
            existing = read_json_safe(out_p)
            if existing is not None:
                print(f"  [RESUME] Loaded {out_p}", flush=True)
                summary[arm_label][prof.name] = existing
                continue

            seed_payloads = []
            for seed in seeds:
                ckpt_dir = CKPT_V2 / tag / f"seed_{seed}"
                enc = DeployedCPUEncoder.from_pretrained(ckpt_dir / "cpu_encoder")
                pol_path = (
                    ckpt_dir / "reflow_2r" / "ema_checkpoint"
                    if use_reflow and (ckpt_dir / "reflow_2r" / "ema_checkpoint").exists()
                    else ckpt_dir / "ema_checkpoint"
                )
                pol = LatentCoFlowPolicy.from_pretrained(pol_path, device=dev)
                scfg = None if prof.name == "clean_nominal" else prof
                res = evaluate_heterogeneous_env(
                    enc,
                    pol,
                    icfg,
                    env_type="pusht",
                    env_task="PushT-v0",
                    seeds=[seed],
                    n_episodes=n_episodes,
                    mode=mode,
                    stress_cfg=scfg,
                    cpu_threads=threads,
                    experiment_name=f"{arm_label}__{prof.name}",
                )[0]
                seed_payloads.append(res)
                del enc, pol
                _cleanup()

            agg = _aggregate_seed_evals(seed_payloads, f"{arm_label}__{prof.name}", f"hil_{prof.name}")
            atomic_write_json(out_p, agg)
            summary[arm_label][prof.name] = {
                "sr_pct": round(agg["success_rate"] * 100.0, 2),
                "sr_std_pct": round(agg["success_rate_std"] * 100.0, 2),
                "max_reward": round(agg["mean_max_reward"], 4),
                "hz": agg["telemetry"].get("control_hz", 0.0),
                "p95_ms": agg["telemetry"].get("e2e_p95_ms", 0.0),
                "dl50_pct": agg["telemetry"].get("deadline_50hz_pct", 0.0),
                "vram_mb": agg["peak_gpu_vram_mb"],
            }
            if prof.name == "visual_sensor_noise" and mode == "async_pipelined":
                _maybe_promote_champion(
                    agg,
                    "pusht_cpu_zip_hil_vis_noise",
                    PromotionGateSpec(min_sr_delta=0.01, max_vram_mb=7500.0, min_deadline_50hz_pct=95.0, max_p95_ms=25.0),
                )

    atomic_write_json(out_dir / "hil_summary.json", summary)
    return summary


def run_aloha_480p_v2(
    *,
    seeds: list[int] = SEEDS,
    stage_a_steps: int = 3_000,
    latent_steps: int = 20_000,
    joint_ft_steps: int = 4_000,
    n_episodes: int = 20,
) -> dict[str, Any]:
    """Native 480x640 bimanual 14-DoF AlohaInsertion-v0 with CoFlow-Zip v2 (686x compression, <75 MB eval VRAM).

    Two-phase training strictly within 8 GB VRAM:
      1. Stage A (asymmetric RepDW v2 + R18-KD + InvDyn + FwdDyn + DrQ shift) -> fast latent encoding
      2. Stage B (LatentCoFlowPolicy 20k steps at bs=128 in <1 GB VRAM!)
      3. Stage AB micro-batched joint fine-tuning (bs=16, 4k steps, ~2.2 GB VRAM) -> fused single-branch RepDW CPU encoder!
    """
    print("\n=== STAGE: Native 480x640 Bimanual 14-DoF ALOHA Insertion (CoFlow-Zip v2) ===", flush=True)
    out_suite = Path("results/cpu_zip/study4_aloha_480p")
    threads = recommended_cpu_threads(8)

    comp_cfg = CPUCompressorConfig(
        arch="coflow_zip_v2",
        image_size=(480, 640),
        state_dim=14,
        action_dim=14,
        num_kp=48,
        num_tokens=8,
        token_dim=64,
        global_dim=64,
        latent_dtype="fp16",
        w_rec_l1=1.0,
        w_rec_mse=0.0,
        w_sobel_edge=0.5,
        w_inv_dyn=1.0,
        w_fwd_dyn=0.5,
        w_kd_r18=0.6,
        dec_hw=(96, 128),
        inv_dyn_horizon=4,
        cpu_precision="fp32",
    )
    pol_cfg = LatentCoFlowConfig(
        num_kp=48,
        num_tokens=8,
        token_dim=64,
        global_dim=64,
        state_dim=14,
        action_dim=14,
        n_obs_steps=2,
        horizon=64,
        n_action_steps=50,
        d_model=256,
        n_heads=8,
        n_layers=6,
    )
    da_aloha_n8 = CoFlowInferConfig(
        num_candidates=8,
        h_nom=50,
        h_min=50,
        h_max=50,
        adaptive_horizon=False,
        overlap_weight=1.0,
        jerk_weight=0.05,
        consensus_weight=0.5,
        blend_steps=0,
        dispersion_adaptive=True,
        disp_gate_center=0.025,
        disp_gate_slope=100.0,
        num_steps=4,
        solver="midpoint",
    )

    stage_ab_payloads: list[dict[str, Any]] = []
    stage_b_payloads: list[dict[str, Any]] = []

    for seed in seeds:
        base_dir = CKPT_V2 / "aloha_480p_v2" / f"seed_{seed}"
        comp_dir = base_dir / "stage_a"
        pol_b_dir = base_dir / "stage_b"
        joint_dir = base_dir / "stage_ab_joint"

        # Phase 1: Stage-A RepDW v2 + R18-KD
        if (comp_dir / "cpu_encoder" / "cpu_encoder.pt").exists():
            dep_a = DeployedCPUEncoder.from_pretrained(comp_dir / "cpu_encoder")
        else:
            tcfg_a = TrainCompressorConfig(
                repo_id="lerobot/aloha_sim_insertion_human",
                image_key="observation.images.top",
                resize_hw=(480, 640),
                seed=seed,
                steps=stage_a_steps,
                batch_size=16,
                lr=6e-4,
                use_bf16=True,
                device="cuda",
                log_freq=1000,
                aug=CompressorAugConfig(enabled=True, prob=0.6, max_shift_px=8, noise_std=0.015),
            )
            dep_a, _ = build_or_train_cpu_compressor(comp_cfg, tcfg_a, comp_dir)

        # Phase 2: Stage-B LatentCoFlowPolicy on cached 480p latents
        rp_b = out_suite / "aloha_480p_coflow_zip_v2__stageB_DA_N8" / f"seed_{seed}.json"
        if (pol_b_dir / "ema_checkpoint" / "model.pt").exists():
            pol_b = LatentCoFlowPolicy.from_pretrained(pol_b_dir / "ema_checkpoint", device="cuda")
        else:
            cache_p = Path(".cache/coflow_zip") / f"aloha_480p_v2_s{seed}_fp16.pt"
            lds = encode_dataset_with_cpu_compressor(
                dep_a,
                "lerobot/aloha_sim_insertion_human",
                "observation.images.top",
                (480, 640),
                cache_path=cache_p,
                batch_size=24,
                encode_on_gpu_if_avail=True,
            )
            ltcfg = TrainLatentCoFlowConfig(
                seed=seed,
                steps=latent_steps,
                batch_size=128,
                lr=2e-4,
                grad_clip=0.5,
                ema_decay=0.996,
                drop_n_last_frames=7,
                use_bf16=False,
                log_freq=5000,
            )
            pol_b, _ = train_latent_coflow(pol_cfg, ltcfg, lds, pol_b_dir)

        ex_b = read_json_safe(rp_b)
        if ex_b is not None:
            stage_b_payloads.append(ex_b)
        else:
            res_b = evaluate_heterogeneous_env(
                dep_a,
                pol_b,
                da_aloha_n8,
                env_type="aloha",
                env_task="AlohaInsertion-v0",
                seeds=[seed],
                n_episodes=n_episodes,
                resize_hw=(480, 640),
                mode="async_pipelined",
                cpu_threads=threads,
                experiment_name="aloha_480p_coflow_zip_v2__stageB_DA_N8",
            )[0]
            atomic_write_json(rp_b, res_b)
            stage_b_payloads.append(res_b)

        # Phase 3: Stage-AB micro-batched joint alignment (bs=12, fits safely in <3 GB VRAM at 480p!)
        rp_ab = out_suite / "aloha_480p_coflow_zip_v2__joint_DA_N8" / f"seed_{seed}.json"
        ex_ab = read_json_safe(rp_ab)
        if ex_ab is not None:
            stage_ab_payloads.append(ex_ab)
        else:
            if (joint_dir / "cpu_encoder" / "cpu_encoder.pt").exists() and (joint_dir / "ema_checkpoint" / "model.pt").exists():
                dep_ab = DeployedCPUEncoder.from_pretrained(joint_dir / "cpu_encoder")
                pol_ab = LatentCoFlowPolicy.from_pretrained(joint_dir / "ema_checkpoint", device="cuda")
            else:
                # Warm-start Stage-AB joint fine-tuning from BOTH Stage-A (R18-KD + InvDyn) and Stage-B policy
                dep_ab, pol_ab, _ = train_joint_coflow_zip(
                    CPUCompressorConfig.from_dict({**comp_cfg.to_dict(), "reparam_fused": True}),
                    pol_cfg,
                    joint_dir,
                    repo_id="lerobot/aloha_sim_insertion_human",
                    image_key="observation.images.top",
                    resize_hw=(480, 640),
                    init_cpu_encoder=dep_a,
                    init_policy=pol_b,
                    seed=seed,
                    steps=joint_ft_steps,
                    batch_size=12,
                    lr_encoder=1e-4,
                    lr_policy=1e-4,
                    ema_decay=0.995,
                    drop_n_last_frames=7,
                    aug=CompressorAugConfig(enabled=True, prob=0.7, max_shift_px=8, noise_std=0.015),
                    qat_ste=True,
                    log_freq=1000,
                )
            res_ab = evaluate_heterogeneous_env(
                dep_ab,
                pol_ab,
                da_aloha_n8,
                env_type="aloha",
                env_task="AlohaInsertion-v0",
                seeds=[seed],
                n_episodes=n_episodes,
                resize_hw=(480, 640),
                mode="async_pipelined",
                cpu_threads=threads,
                experiment_name="aloha_480p_coflow_zip_v2__joint_DA_N8",
            )[0]
            atomic_write_json(rp_ab, res_ab)
            stage_ab_payloads.append(res_ab)
            del dep_ab, pol_ab

        del dep_a, pol_b
        _cleanup()

    agg_b = _aggregate_seed_evals(stage_b_payloads, "aloha_480p_coflow_zip_v2__stageB_DA_N8", "aloha_480p_cpu_zip")
    agg_ab = _aggregate_seed_evals(stage_ab_payloads, "aloha_480p_coflow_zip_v2__joint_DA_N8", "aloha_480p_cpu_zip")
    gate_aloha = PromotionGateSpec(min_sr_delta=0.01, max_vram_mb=7500.0, min_deadline_50hz_pct=80.0, max_p95_ms=100.0)
    _maybe_promote_champion(agg_b, "aloha_480p_cpu_zip", gate_aloha)
    _maybe_promote_champion(agg_ab, "aloha_480p_cpu_zip", gate_aloha)
    summary = {
        "stageB_sr_pct": round(agg_b["success_rate"] * 100.0, 2),
        "stageB_max_reward": round(agg_b["mean_max_reward"], 3),
        "joint_sr_pct": round(agg_ab["success_rate"] * 100.0, 2),
        "joint_max_reward": round(agg_ab["mean_max_reward"], 3),
    }
    atomic_write_json(RES_V2 / "aloha_480p_v2_summary.json", summary)
    print(f"  [ALOHA 480p v2 SUMMARY] {summary}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    configure_local_env()
    parser = argparse.ArgumentParser(description="CoFlow-Zip v2 SOTA 3-seed benchmark runner.")
    parser.add_argument(
        "--stage",
        choices=("cpu_bench", "pusht", "pusht_32m", "hil", "aloha480p", "all"),
        default="all",
    )
    parser.add_argument("--tag", default="v2_base_int8")
    parser.add_argument("--joint-steps", type=int, default=25_000)
    parser.add_argument("--reflow-steps", type=int, default=12_000)
    args = parser.parse_args(argv)

    if args.stage in ("cpu_bench", "all"):
        run_cpu_reparam_bench()
    if args.stage in ("pusht", "all"):
        run_pusht_v2(tag=args.tag, joint_steps=args.joint_steps, reflow_steps=args.reflow_steps)
    if args.stage == "pusht_32m":
        run_pusht_v2(
            tag="v2_reinvest_32m_int8",
            d_model=384,
            n_heads=12,
            n_layers=8,
            n_obs_steps=4,
            latent_dtype="int8",
            joint_steps=args.joint_steps,
            reflow_steps=args.reflow_steps,
            batch_size=96,
        )
    if args.stage in ("hil", "all"):
        run_hil_v2(tag=args.tag, use_reflow=True)
    if args.stage in ("aloha480p", "all"):
        run_aloha_480p_v2()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
