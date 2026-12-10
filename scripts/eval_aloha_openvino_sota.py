#!/usr/bin/env python3
"""Evaluate native 480x640 ALOHA Insertion champions under OpenVINO P-Core BF16 and Intel iGPU."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robot_intel.coflow.codecs import PredictiveDeltaWireCodec
from robot_intel.coflow.compressors import DeployedCPUEncoder, load_image_dataset
from robot_intel.coflow.core import recommended_cpu_threads
from robot_intel.coflow.inference import CoFlowInferConfig
from robot_intel.coflow.policies import LatentCoFlowPolicy
from robot_intel.coflow.runtimes import (
    OpenVINOExportConfig,
    evaluate_heterogeneous_env,
    export_to_openvino_ir,
)
from robot_intel.env_paths import configure_local_env
from robot_intel.overnight.gates import PromotionGateSpec, evaluate_promotion_gate
from robot_intel.overnight.io_utils import atomic_write_json, read_json_safe
from robot_intel.provenance import capture_provenance

SEEDS = [42, 100, 2026]
OUT_DIR = Path("results/cpu_zip/v4_sota/aloha_480p_scaled")
CHAMP_DIR = Path("results/champions")


def _aggregate(seed_payloads: list[dict[str, Any]], trial_id: str) -> dict[str, Any]:
    srs = [float(p["success_rate"]) for p in seed_payloads]
    mrs = [float(p["mean_max_reward"]) for p in seed_payloads]
    vrams = [float(p["peak_gpu_vram_mb"]) for p in seed_payloads]
    tel_keys = [
        k for k in seed_payloads[0]["telemetry"] if isinstance(seed_payloads[0]["telemetry"][k], (int, float))
    ]
    agg_tel = {k: round(float(np.mean([float(p["telemetry"][k]) for p in seed_payloads])), 5) for k in tel_keys}
    return {
        "trial_id": trial_id,
        "benchmark": "aloha_480p",
        "executor": "coflow_zip_v4_sota",
        "seeds": [int(p["seed"]) for p in seed_payloads],
        "n_episodes": sum(int(p["n_episodes"]) for p in seed_payloads),
        "success_rate": float(np.mean(srs)),
        "success_rate_std": float(np.std(srs)),
        "mean_max_reward": float(np.mean(mrs)),
        "mean_max_reward_std": float(np.std(mrs)),
        "peak_gpu_vram_mb": float(np.max(vrams)),
        "telemetry": agg_tel,
        "seed_results": seed_payloads,
        "provenance": capture_provenance(),
    }


def main() -> None:
    configure_local_env()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    threads = recommended_cpu_threads(6)

    icfg_mid2_h50 = CoFlowInferConfig(
        num_candidates=8, h_nom=50, h_min=50, h_max=50, adaptive_horizon=False,
        overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0,
        dispersion_adaptive=True, disp_gate_center=0.025, disp_gate_slope=100.0,
        num_steps=2, solver="midpoint",
    )
    icfg_mid4_h50 = CoFlowInferConfig(
        num_candidates=8, h_nom=50, h_min=50, h_max=50, adaptive_horizon=False,
        overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0,
        dispersion_adaptive=True, disp_gate_center=0.025, disp_gate_slope=100.0,
        num_steps=4, solver="midpoint",
    )
    icfg_1nfe_h50 = CoFlowInferConfig(
        num_candidates=8, h_nom=50, h_min=50, h_max=50, adaptive_horizon=False,
        overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0,
        dispersion_adaptive=True, disp_gate_center=0.025, disp_gate_slope=100.0,
        num_steps=1, solver="euler",
    )

    # Load 32 ALOHA calibration frames for iGPU INT8-SQ export
    ds = load_image_dataset("lerobot/aloha_sim_insertion_human", "observation.images.top", resize_hw=(480, 640))
    cal_idx = np.linspace(0, len(ds.states) - 1, num=32, dtype=np.int64)
    cal_imgs = [ds.get_images(np.array([i])) / 255.0 for i in cal_idx]

    arms = [
        (
            "aloha_480p_v4_ov_bf16_s1_mid2_h50",
            Path("outputs/cpu_zip_v4/aloha_480p_omni_21m"),
            "joint_ab/cpu_encoder",
            "joint_ab/ema_checkpoint",
            "ov_bf16",
            icfg_mid2_h50,
            None,
        ),
        (
            "aloha_480p_v4_ov_bf16_s1_mid4_h50",
            Path("outputs/cpu_zip_v4/aloha_480p_omni_21m"),
            "joint_ab/cpu_encoder",
            "joint_ab/ema_checkpoint",
            "ov_bf16",
            icfg_mid4_h50,
            None,
        ),
        (
            "aloha_480p_v4_ov_igpu_s1_mid2_h50",
            Path("outputs/cpu_zip_v4/aloha_480p_omni_21m"),
            "joint_ab/cpu_encoder",
            "joint_ab/ema_checkpoint",
            "ov_igpu",
            icfg_mid2_h50,
            None,
        ),
        (
            "aloha_480p_v3_ov_bf16_mf_1nfe_h50",
            Path("outputs/cpu_zip_v3/aloha_480p_v3"),
            "stage_a/cpu_encoder",
            "meanflow_v3/ema_checkpoint",
            "ov_bf16",
            icfg_1nfe_h50,
            None,
        ),
        (
            "aloha_480p_v3_ov_bf16_mf_deltacodec_p4_h50",
            Path("outputs/cpu_zip_v3/aloha_480p_v3"),
            "stage_a/cpu_encoder",
            "meanflow_v3/ema_checkpoint",
            "ov_bf16",
            icfg_1nfe_h50,
            {"gop_size": 8, "p_dtype": "int4"},
        ),
    ]

    summary = read_json_safe(OUT_DIR / "summary.json") or {}
    for arm_id, root, enc_sub, pol_sub, enc_mode, icfg, delta_kw in arms:
        arm_dir = OUT_DIR / arm_id
        seed_res = []
        for seed in SEEDS:
            sp = arm_dir / f"seed_{seed}.json"
            ex = read_json_safe(sp)
            if ex is not None:
                seed_res.append(ex)
                continue
            sdir = root / f"seed_{seed}"
            dep = DeployedCPUEncoder.from_pretrained(sdir / enc_sub)
            pol = LatentCoFlowPolicy.from_pretrained(sdir / pol_sub, device="cuda")
            if enc_mode == "ov_igpu":
                ov_cfg = OpenVINOExportConfig(
                    device="GPU", precision="int8", quant_preset="mixed", use_smoothquant=True,
                    protect_bottleneck_head=True, calibration_samples=32,
                )
            else:
                ov_cfg = OpenVINOExportConfig(device="CPU", precision="bf16", core_type="PCORE_ONLY", num_threads=threads)
            ov_enc, emeta = export_to_openvino_ir(
                dep, sdir / f"ov_{enc_mode}", ov_cfg, calibration_images=cal_imgs if enc_mode == "ov_igpu" else None
            )
            dcodec = PredictiveDeltaWireCodec(flat_dim=dep.cfg.flat_dim, **delta_kw) if delta_kw else None
            res = evaluate_heterogeneous_env(
                ov_enc, pol, icfg, env_type="aloha", env_task="AlohaInsertion-v0",
                seeds=[seed], n_episodes=20, resize_hw=(480, 640),
                mode="async_pipelined", cpu_threads=threads,
                experiment_name=arm_id, delta_codec=dcodec,
            )[0]
            res["ov_fidelity"] = emeta
            atomic_write_json(sp, res)
            seed_res.append(res)
            del dep, pol, ov_enc
            gc.collect()
            torch.cuda.empty_cache()

        agg = _aggregate(seed_res, arm_id)
        atomic_write_json(arm_dir / "aggregate.json", agg)
        summary[arm_id] = {
            "sr_pct": round(agg["success_rate"] * 100.0, 2),
            "sr_std_pct": round(agg["success_rate_std"] * 100.0, 2),
            "max_reward": round(agg["mean_max_reward"], 3),
            "hz": agg["telemetry"]["control_hz"],
            "p95_ms": agg["telemetry"]["e2e_p95_ms"],
            "vram_mb": agg["peak_gpu_vram_mb"],
            "wire_bytes": agg["telemetry"]["wire_bytes_per_frame"],
            "compression_ratio": agg["telemetry"]["compression_ratio"],
        }
        print(f"  [ALOHA OV ARM {arm_id}] {summary[arm_id]}", flush=True)

        cp = CHAMP_DIR / "aloha_480p_cpu_zip.json"
        cur = read_json_safe(cp)
        cand = {
            "trial_id": agg["trial_id"],
            "success_rate": agg["success_rate"],
            "mean_max_reward": agg["mean_max_reward"],
            "peak_gpu_vram_mb": agg["peak_gpu_vram_mb"],
            "e2e_p95_ms": agg["telemetry"]["e2e_p95_ms"],
            "deadline_50hz_pct": agg["telemetry"]["deadline_50hz_pct"],
            "control_hz": agg["telemetry"]["control_hz"],
            "wire_bytes_per_frame": agg["telemetry"]["wire_bytes_per_frame"],
            "n_episodes": agg["n_episodes"],
            "provenance": agg["provenance"],
        }
        dec = evaluate_promotion_gate(cur, cand, PromotionGateSpec(min_sr_delta=0.005, max_vram_mb=7500.0, min_deadline_50hz_pct=70.0, max_p95_ms=80.0))
        if dec.promoted:
            atomic_write_json(cp, cand)
            print(f"  [ALOHA CHAMPION PROMOTED] {arm_id}: {dec.reason}", flush=True)

    atomic_write_json(OUT_DIR / "summary.json", summary)


if __name__ == "__main__":
    main()
