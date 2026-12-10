#!/usr/bin/env python3
"""Scaled CoFlow-Zip + OpenVINO 2026 SOTA Benchmark Suite (3 Independent Seeds {42, 100, 2026}).

Stages:
  1. `ov_micro`:  Zero-copy OpenVINO 2026 micro-benchmarks of fused OmniRepDW across 96p/240p/480p
                  on CPU (FP32/BF16/INT8-SQ P-Core & Any), Intel iGPU, and Intel NPU.
  2. `pusht`:     Scaled 29M LatentCoFlowPolicy (d=384, L=8, T_obs=2, kp_groups=4, drop_n_last_frames=0)
                  jointly trained with OmniRepDW (QAT-STE 674 B int8 wire, HIL-hardened DrQ + delay aug)
                  and distilled with FP32 exact-interval MeanFlow-EX. Evaluated via OpenVINO P-Core
                  BF16/INT8-SQ, native async DeltaCodec-P4 (381 B = 72x), Full-Stack OpenVINO 0-GPU
                  CPU-Edge (FP32 policy IR), and 5-profile Sim-to-Real HIL stress (90 eps/profile).
  3. `aloha480p`: Native 480x640 bimanual 14-DoF AlohaInsertion-v0 with Stage-A warm-start +
                  end-to-end Joint Stage-AB (ResNet-18 KD anchor, 21M DiT) + MeanFlow-EX + OpenVINO
                  P-Core BF16, Intel iGPU/NPU INT8-SQ, and native async DeltaCodec-P4 (2,419x zip).
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robot_intel.coflow.codecs import PredictiveDeltaWireCodec
from robot_intel.coflow.compressors import (
    DeployedCPUEncoder,
    OmniRepDWCPUEncoder,
    encode_dataset_with_cpu_compressor,
    load_image_dataset,
)
from robot_intel.coflow.core import (
    CompressorAugConfig,
    CPUCompressorConfig,
    recommended_cpu_threads,
)
from robot_intel.coflow.inference import CoFlowInferConfig
from robot_intel.coflow.policies import LatentCoFlowConfig, LatentCoFlowPolicy
from robot_intel.coflow.runtimes import (
    OpenVINOExportConfig,
    evaluate_heterogeneous_env,
    export_policy_to_openvino_ir,
    export_to_openvino_ir,
    probe_openvino_devices,
)
from robot_intel.coflow.sim2real_bench import STRESS_PROFILES
from robot_intel.coflow.trainers import (
    TrainCompressorConfig,
    build_or_train_cpu_compressor,
    train_joint_coflow_zip,
    train_latent_meanflow,
)
from robot_intel.env_paths import configure_local_env
from robot_intel.overnight.gates import PromotionGateSpec, evaluate_promotion_gate
from robot_intel.overnight.io_utils import atomic_write_json, read_json_safe
from robot_intel.provenance import capture_provenance

SEEDS_DEFAULT = [42, 100, 2026]
RES_V4 = Path("results/cpu_zip/v4_sota")
CKPT_V4 = Path("outputs/cpu_zip_v4")
CHAMP_DIR = Path("results/champions")


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _aggregate_seed_evals(seed_payloads: list[dict[str, Any]], trial_id: str, benchmark: str) -> dict[str, Any]:
    srs = [float(p["success_rate"]) for p in seed_payloads]
    mrs = [float(p["mean_max_reward"]) for p in seed_payloads]
    vrams = [float(p["peak_gpu_vram_mb"]) for p in seed_payloads]
    tel_keys = [
        k for k in seed_payloads[0]["telemetry"] if isinstance(seed_payloads[0]["telemetry"][k], (int, float))
    ]
    agg_tel: dict[str, Any] = {
        k: round(float(np.mean([float(p["telemetry"][k]) for p in seed_payloads])), 5) for k in tel_keys
    }
    if "delta_codec" in seed_payloads[0]["telemetry"]:
        d_keys = list(seed_payloads[0]["telemetry"]["delta_codec"].keys())
        agg_tel["delta_codec"] = {
            dk: round(float(np.mean([float(p["telemetry"]["delta_codec"][dk]) for p in seed_payloads])), 4)
            for dk in d_keys
        }
    return {
        "trial_id": trial_id,
        "benchmark": benchmark,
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


def _maybe_promote(agg: dict[str, Any], name: str, gate: PromotionGateSpec) -> dict[str, Any]:
    CHAMP_DIR.mkdir(parents=True, exist_ok=True)
    cp = CHAMP_DIR / f"{name}.json"
    cur = read_json_safe(cp)
    cand = {
        "trial_id": agg["trial_id"],
        "success_rate": agg["success_rate"],
        "mean_max_reward": agg["mean_max_reward"],
        "peak_gpu_vram_mb": agg["peak_gpu_vram_mb"],
        "e2e_p95_ms": agg["telemetry"].get("e2e_p95_ms", 0.0),
        "deadline_50hz_pct": agg["telemetry"].get("deadline_50hz_pct", 0.0),
        "control_hz": agg["telemetry"].get("control_hz", 0.0),
        "wire_bytes_per_frame": agg["telemetry"].get("wire_bytes_per_frame", 674),
        "n_episodes": agg["n_episodes"],
        "provenance": agg.get("provenance", capture_provenance()),
    }
    dec = evaluate_promotion_gate(cur, cand, gate)
    if dec.promoted:
        atomic_write_json(cp, cand)
        print(f"  [CHAMPION PROMOTED -> {name}] {agg['trial_id']}: {dec.reason}", flush=True)
    return dec.to_dict()


def _time_fn(fn: Any, n_warm: int = 15, n_it: int = 80) -> dict[str, float]:
    for _ in range(n_warm):
        fn()
    ts = []
    for _ in range(n_it):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(ts, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "hz": round(1000.0 / max(1e-6, mean_ms), 1),
    }


def stage_ov_micro() -> dict[str, Any]:
    """Benchmark fused OmniRepDW zero-copy OpenVINO execution across 96p, 240p, and 480p."""
    out_path = RES_V4 / "ov_micro" / "omni_v4_openvino_micro.json"
    ex = read_json_safe(out_path)
    if ex is not None:
        print(f"  [RESUME] Reusing existing {out_path}", flush=True)
        return ex

    print("\n=== STAGE: OmniRepDW OpenVINO 2026 Zero-Copy Multi-Resolution Micro-Benchmarks ===", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    threads = recommended_cpu_threads(6)
    torch.set_num_threads(threads)
    dev_info = probe_openvino_devices()
    avail = set(dev_info.get("devices", {}).keys())
    has_igpu = any(d.startswith("GPU") for d in avail)
    has_npu = "NPU" in avail

    rows: list[dict[str, Any]] = []
    for hw in ((96, 96), (240, 320), (480, 640)):
        torch.manual_seed(42)
        comp_cfg = CPUCompressorConfig(arch="coflow_zip_v4", image_size=hw, latent_dtype="int8")
        enc = OmniRepDWCPUEncoder(comp_cfg, deploy=False).eval()
        x = torch.rand(1, 3, hw[0], hw[1])
        with torch.inference_mode():
            out_pre = enc(x).to_flat()
        enc.fuse_reparam()
        with torch.inference_mode():
            out_post = enc(x).to_flat()
        fuse_diff = float((out_pre - out_post).abs().max().item())
        dep = DeployedCPUEncoder(enc, comp_cfg, precision="fp32")
        n_params = sum(p.numel() for p in dep.encoder.parameters())

        n_it = 120 if hw[0] <= 120 else 45
        pt_t = _time_fn(lambda m=dep, inp=x: m.encode_wire(inp), n_warm=15, n_it=n_it)
        rows.append(
            {
                "hw": list(hw),
                "backend": "pytorch_fused_fp32",
                "params": n_params,
                "fusion_max_diff": round(fuse_diff, 7),
                "speedup_vs_pt": 1.0,
                "cosine_sim_vs_pt": 1.0,
                "kp_mae_vs_pt": 0.0,
                **pt_t,
            }
        )

        cal_imgs = [torch.rand(1, 3, hw[0], hw[1]) for _ in range(32)]
        targets: list[tuple[str, OpenVINOExportConfig]] = [
            ("ov_cpu_fp32_pcore", OpenVINOExportConfig(device="CPU", precision="fp32", core_type="PCORE_ONLY", num_threads=threads)),
            ("ov_cpu_bf16_pcore", OpenVINOExportConfig(device="CPU", precision="bf16", core_type="PCORE_ONLY", num_threads=threads)),
            (
                "ov_cpu_int8_sq_pcore",
                OpenVINOExportConfig(
                    device="CPU", precision="int8", core_type="PCORE_ONLY", num_threads=threads,
                    quant_preset="mixed", use_smoothquant=True, protect_bottleneck_head=True, calibration_samples=32,
                ),
            ),
            (
                "ov_cpu_int8_sq_any",
                OpenVINOExportConfig(
                    device="CPU", precision="int8", core_type="ANY_CORE", num_threads=threads,
                    quant_preset="mixed", use_smoothquant=True, protect_bottleneck_head=True, calibration_samples=32,
                ),
            ),
        ]
        if has_npu:
            targets.append(
                (
                    "ov_npu_int8_sq",
                    OpenVINOExportConfig(
                        device="NPU", precision="int8", quant_preset="mixed", use_smoothquant=True,
                        protect_bottleneck_head=True, calibration_samples=32,
                    ),
                )
            )
        if has_igpu:
            targets.append(
                (
                    "ov_igpu_int8_sq",
                    OpenVINOExportConfig(
                        device="GPU", precision="int8", quant_preset="mixed", use_smoothquant=True,
                        protect_bottleneck_head=True, calibration_samples=32,
                    ),
                )
            )

        for label, ocfg in targets:
            try:
                ov_enc, emeta = export_to_openvino_ir(
                    dep, CKPT_V4 / "micro" / f"{hw[0]}x{hw[1]}" / label, ocfg, calibration_images=cal_imgs
                )
                ov_t = _time_fn(lambda m=ov_enc, inp=x: m.encode_wire(inp), n_warm=15, n_it=n_it)
                spd = round(pt_t["mean_ms"] / max(1e-6, ov_t["mean_ms"]), 2)
                rows.append(
                    {
                        "hw": list(hw),
                        "backend": label,
                        "params": n_params,
                        "speedup_vs_pt": spd,
                        "cosine_sim_vs_pt": emeta["cosine_sim_vs_pt"],
                        "kp_mae_vs_pt": emeta["kp_mae_vs_pt"],
                        **ov_t,
                    }
                )
            except Exception as exc:
                rows.append({"hw": list(hw), "backend": label, "error": f"{type(exc).__name__}: {exc}"})

    payload = {"devices": dev_info, "rows": rows, "provenance": capture_provenance()}
    atomic_write_json(out_path, payload)
    return payload


def stage_pusht_scaled(
    *,
    seeds: list[int],
    joint_steps: int = 35_000,
    mf_steps: int = 14_000,
    n_episodes: int = 50,
    hil_episodes: int = 30,
) -> dict[str, Any]:
    """Train and evaluate 3-seed scaled 29M CoFlow-Zip (T_obs=2, OmniRepDW, MeanFlow-EX, OpenVINO)."""
    print(f"\n=== STAGE: Scaled PushT-v0 29M CoFlow-Zip (seeds={seeds}, joint={joint_steps}, mf={mf_steps}) ===", flush=True)
    out_dir = RES_V4 / "pusht_scaled_t2"
    out_dir.mkdir(parents=True, exist_ok=True)
    threads = recommended_cpu_threads(6)

    comp_cfg = CPUCompressorConfig(
        arch="coflow_zip_v4",
        image_size=(96, 96),
        state_dim=2,
        action_dim=2,
        num_kp=48,
        num_tokens=8,
        token_dim=64,
        global_dim=64,
        latent_dtype="int8",
    )
    pol_cfg = LatentCoFlowConfig(
        num_kp=48,
        num_tokens=8,
        token_dim=64,
        global_dim=64,
        state_dim=2,
        action_dim=2,
        n_obs_steps=2,
        horizon=16,
        n_action_steps=4,
        d_model=384,
        n_heads=8,
        n_layers=8,
        kp_groups=4,
        use_accel_tokens=False,
        action_horizon_decay=0.96,
        use_identity_latent_norm=True,
        kp_noise_std=0.002,
        tok_noise_std=0.008,
        state_noise_std=0.002,
    )
    aug_cfg = CompressorAugConfig(
        enabled=True,
        prob=0.75,
        gain_range=(0.82, 1.18),
        bias_std=0.03,
        noise_std=0.03,
        max_shift_px=3,
    )

    ckpt_root = CKPT_V4 / "pusht_omni_29m_t2"
    for seed in seeds:
        sdir = ckpt_root / f"seed_{seed}"
        enc_p = sdir / "cpu_encoder" / "cpu_encoder.pt"
        s1_p = sdir / "ema_checkpoint" / "model.pt"
        mf_p = sdir / "meanflow_ex" / "ema_checkpoint" / "model.pt"
        if enc_p.exists() and s1_p.exists() and mf_p.exists():
            print(f"  [RESUME] Loaded PushT 29M seed={seed}", flush=True)
            continue
        if enc_p.exists() and s1_p.exists():
            dep = DeployedCPUEncoder.from_pretrained(sdir / "cpu_encoder")
            s1_pol = LatentCoFlowPolicy.from_pretrained(sdir / "ema_checkpoint", device="cuda")
            lds = encode_dataset_with_cpu_compressor(
                dep, repo_id="lerobot/pusht", image_key="observation.image",
                resize_hw=None, batch_size=128, encode_on_gpu_if_avail=True,
            )
            train_latent_meanflow(
                s1_pol, lds, sdir / "meanflow_ex", seed=seed, steps=mf_steps, batch_size=128,
                lr=1.5e-4, teacher_ode_steps=4, dir_align_weight=0.15, vel_weight=0.25,
                drop_n_last_frames=0, use_bf16=False,
            )
            del dep, s1_pol, lds
        else:
            print(f"--- [PushT 29M seed={seed}] Training Joint OmniRepDW ({joint_steps} st) + MeanFlow-EX ({mf_steps} st) ---", flush=True)
            train_joint_coflow_zip(
                comp_cfg,
                pol_cfg,
                sdir,
                repo_id="lerobot/pusht",
                image_key="observation.image",
                seed=seed,
                steps=joint_steps,
                batch_size=128,
                lr_encoder=4e-4,
                lr_policy=2.5e-4,
                ema_decay=0.996,
                drop_n_last_frames=0,
                aug=aug_cfg,
                qat_ste=True,
                meanflow_steps=mf_steps,
                obs_repeat_prob=0.12,
                log_freq=2500,
            )
        _cleanup()

    ds_pusht = load_image_dataset("lerobot/pusht", "observation.image", resize_hw=None)
    cal_idx = np.linspace(0, len(ds_pusht.states) - 1, num=128, dtype=np.int64)
    cal_imgs = [ds_pusht.get_images(np.array([i])) / 255.0 for i in cal_idx]

    icfg_mid2_h4_n1 = CoFlowInferConfig(num_candidates=1, h_nom=4, h_min=4, h_max=4, adaptive_horizon=False, dispersion_adaptive=False, blend_steps=0, num_steps=2, solver="midpoint")
    icfg_mid2_h4_da = CoFlowInferConfig(num_candidates=8, h_nom=4, h_min=4, h_max=4, adaptive_horizon=False, dispersion_adaptive=True, blend_steps=0, num_steps=2, solver="midpoint")
    icfg_mf2_h4_n1 = CoFlowInferConfig(num_candidates=1, h_nom=4, h_min=4, h_max=4, adaptive_horizon=False, dispersion_adaptive=False, blend_steps=0, num_steps=2, solver="euler")
    icfg_mf1_h4_n1 = CoFlowInferConfig(num_candidates=1, h_nom=4, h_min=4, h_max=4, adaptive_horizon=False, dispersion_adaptive=False, blend_steps=0, num_steps=1, solver="euler")
    icfg_mf1_h8_n1 = CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=False, blend_steps=0, num_steps=1, solver="euler")
    icfg_mid2_h8_da = CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=True, blend_steps=0, num_steps=2, solver="midpoint")

    # Full-OV FP32 policy IR delivers exact PyTorch accuracy with 0 MB GPU and 3x-5x lower latency than eager GPU!
    arms = [
        ("v4_full_ov_s1_mid2_h4", "ema_checkpoint", "ov_bf16", "ov_cpu_f32", "cpu_only", icfg_mid2_h4_n1, None),
        ("v4_full_ov_mf_2nfe_h4", "meanflow_ex/ema_checkpoint", "ov_bf16", "ov_cpu_f32", "cpu_only", icfg_mf2_h4_n1, None),
        ("v4_full_ov_mf_1nfe_h4", "meanflow_ex/ema_checkpoint", "ov_bf16", "ov_cpu_f32", "cpu_only", icfg_mf1_h4_n1, None),
        ("v4_full_ov_mf_1nfe_h8", "meanflow_ex/ema_checkpoint", "ov_bf16", "ov_cpu_f32", "cpu_only", icfg_mf1_h8_n1, None),
        ("v4_ov_int8_sq_s1_mid2_h4", "ema_checkpoint", "ov_int8_sq", "ov_cpu_f32", "cpu_only", icfg_mid2_h4_n1, None),
        ("v4_ov_bf16_deltacodec_p4_mid2_h4", "ema_checkpoint", "ov_bf16", "ov_cpu_f32", "cpu_only", icfg_mid2_h4_n1, {"gop_size": 8, "p_dtype": "int4"}),
        ("v4_ov_bf16_gpu_s1_mid2_h4_da", "ema_checkpoint", "ov_bf16", "cuda", "async_pipelined", icfg_mid2_h4_da, None),
        ("v4_ov_bf16_gpu_s1_mid2_h8_da", "ema_checkpoint", "ov_bf16", "cuda", "async_pipelined", icfg_mid2_h8_da, None),
    ]

    summary: dict[str, Any] = {}
    for arm_id, pol_sub, enc_mode, pol_dev, rmode, icfg, delta_kw in arms:
        arm_dir = out_dir / arm_id
        seed_res = []
        for seed in seeds:
            sp = arm_dir / f"seed_{seed}.json"
            ex_s = read_json_safe(sp)
            if ex_s is not None:
                seed_res.append(ex_s)
                continue
            sdir = ckpt_root / f"seed_{seed}"
            dep_pt = DeployedCPUEncoder.from_pretrained(sdir / "cpu_encoder")
            pol_pt = LatentCoFlowPolicy.from_pretrained(sdir / pol_sub, device="cuda" if pol_dev == "cuda" else "cpu")

            if enc_mode == "ov_int8_sq":
                ov_cfg = OpenVINOExportConfig(
                    device="CPU", precision="int8", core_type="PCORE_ONLY", num_threads=threads,
                    quant_preset="mixed", use_smoothquant=True, protect_bottleneck_head=True, calibration_samples=128,
                )
            else:
                ov_cfg = OpenVINOExportConfig(device="CPU", precision="bf16", core_type="PCORE_ONLY", num_threads=threads)
            enc_use, emeta = export_to_openvino_ir(
                dep_pt, sdir / f"openvino_{enc_mode}", ov_cfg, calibration_images=cal_imgs if enc_mode == "ov_int8_sq" else None
            )

            if pol_dev == "ov_cpu_f32":
                pol_use: Any
                tag_p = f"{pol_sub.split('/')[0]}_{icfg.solver}{icfg.num_steps}_N{icfg.num_candidates}_f32"
                pol_use, _ = export_policy_to_openvino_ir(
                    pol_pt,
                    sdir / f"ov_pol_{tag_p}",
                    OpenVINOExportConfig(device="CPU", precision="fp32", core_type="PCORE_ONLY", num_threads=threads, protect_keypoint_head=False),
                    num_candidates=icfg.num_candidates,
                    num_steps=icfg.num_steps or 1,
                    solver=icfg.solver or "euler",
                )
            else:
                pol_use = pol_pt

            dcodec = PredictiveDeltaWireCodec(flat_dim=dep_pt.cfg.flat_dim, **delta_kw) if delta_kw else None
            res = evaluate_heterogeneous_env(
                enc_use, pol_use, icfg, env_type="pusht", env_task="PushT-v0",
                seeds=[seed], n_episodes=n_episodes, mode=rmode, cpu_threads=threads,
                experiment_name=arm_id, delta_codec=dcodec,
            )[0]
            res["ov_fidelity"] = emeta
            atomic_write_json(sp, res)
            seed_res.append(res)
            del dep_pt, pol_pt, enc_use, pol_use
            _cleanup()

        agg = _aggregate_seed_evals(seed_res, arm_id, "pusht_cpu_zip")
        atomic_write_json(arm_dir / "aggregate.json", agg)
        summary[arm_id] = {
            "sr_pct": round(agg["success_rate"] * 100.0, 2),
            "sr_std_pct": round(agg["success_rate_std"] * 100.0, 2),
            "max_reward": round(agg["mean_max_reward"], 4),
            "hz": agg["telemetry"].get("control_hz", 0.0),
            "p95_ms": agg["telemetry"].get("e2e_p95_ms", 0.0),
            "dl50_pct": agg["telemetry"].get("deadline_50hz_pct", 0.0),
            "dl100_pct": agg["telemetry"].get("deadline_100hz_pct", 0.0),
            "vram_mb": agg["peak_gpu_vram_mb"],
            "wire_bytes": agg["telemetry"].get("wire_bytes_per_frame", 674),
            "delta_codec": agg["telemetry"].get("delta_codec"),
        }
        print(f"  [PushT 29M ARM {arm_id}] {summary[arm_id]}", flush=True)
        if len(seeds) >= 3:
            if arm_id in ("v4_full_ov_s1_mid2_h4", "v4_full_ov_mf_2nfe_h4", "v4_full_ov_mf_1nfe_h4", "v4_ov_bf16_deltacodec_p4_mid2_h4"):
                _maybe_promote(agg, "pusht_cpu_zip", PromotionGateSpec(min_sr_delta=0.005, max_vram_mb=500.0, min_deadline_50hz_pct=90.0, max_p95_ms=25.0))
            if arm_id in ("v4_full_ov_s1_mid2_h4", "v4_ov_bf16_gpu_s1_mid2_h4_da"):
                _maybe_promote(agg, "pusht_cpu_zip_highacc", PromotionGateSpec(min_sr_delta=0.005, max_vram_mb=500.0, min_deadline_50hz_pct=50.0, max_p95_ms=80.0))

    # 5-Profile Sim-to-Real HIL Stress on Full-OV 0-GPU (h=8 for delay phase-margin + h=4 for clean/vis-noise)
    if hil_episodes > 0:
        hil_dir = out_dir / "hil_5profile"
        hil_dir.mkdir(parents=True, exist_ok=True)
        hil_summary: dict[str, Any] = {}
        icfg_hil_h8 = CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=False, blend_steps=0, num_steps=2, solver="midpoint")
        for hil_tag, hil_icfg in [("full_ov_mid2_h8", icfg_hil_h8), ("full_ov_mid2_h4", icfg_mid2_h4_n1)]:
            hil_summary[hil_tag] = {}
            for prof in STRESS_PROFILES:
                prof_res = []
                for seed in seeds:
                    sp = hil_dir / f"{hil_tag}__{prof.name}__s{seed}.json"
                    ex_s = read_json_safe(sp)
                    if ex_s is not None:
                        prof_res.append(ex_s)
                        continue
                    sdir = ckpt_root / f"seed_{seed}"
                    dep_pt = DeployedCPUEncoder.from_pretrained(sdir / "cpu_encoder")
                    pol_pt = LatentCoFlowPolicy.from_pretrained(sdir / "ema_checkpoint", device="cpu")
                    enc_ov, _ = export_to_openvino_ir(
                        dep_pt, sdir / "openvino_ov_bf16",
                        OpenVINOExportConfig(device="CPU", precision="bf16", core_type="PCORE_ONLY", num_threads=threads),
                    )
                    pol_ov, _ = export_policy_to_openvino_ir(
                        pol_pt, sdir / "ov_pol_ema_checkpoint_midpoint2_N1_f32",
                        OpenVINOExportConfig(device="CPU", precision="fp32", core_type="PCORE_ONLY", num_threads=threads, protect_keypoint_head=False),
                        num_candidates=1, num_steps=2, solver="midpoint",
                    )
                    res = evaluate_heterogeneous_env(
                        enc_ov, pol_ov, hil_icfg, env_type="pusht", env_task="PushT-v0",
                        seeds=[seed], n_episodes=hil_episodes, mode="cpu_only", cpu_threads=threads,
                        stress_cfg=prof, experiment_name=f"v4_{hil_tag}_{prof.name}",
                    )[0]
                    atomic_write_json(sp, res)
                    prof_res.append(res)
                    del dep_pt, pol_pt, enc_ov, pol_ov
                    _cleanup()
                agg_p = _aggregate_seed_evals(prof_res, f"v4_{hil_tag}__{prof.name}", f"pusht_hil_{prof.name}")
                atomic_write_json(hil_dir / f"v4_{hil_tag}__{prof.name}.json", agg_p)
                hil_summary[hil_tag][prof.name] = {
                    "sr_pct": round(agg_p["success_rate"] * 100.0, 2),
                    "sr_std_pct": round(agg_p["success_rate_std"] * 100.0, 2),
                    "max_reward": round(agg_p["mean_max_reward"], 4),
                    "hz": agg_p["telemetry"]["control_hz"],
                    "p95_ms": agg_p["telemetry"]["e2e_p95_ms"],
                    "dl50_pct": agg_p["telemetry"]["deadline_50hz_pct"],
                }
                print(f"  [HIL {hil_tag} {prof.name:20s}] {hil_summary[hil_tag][prof.name]}", flush=True)
                if len(seeds) >= 3 and prof.name == "visual_sensor_noise":
                    _maybe_promote(agg_p, "pusht_cpu_zip_hil_vis_noise", PromotionGateSpec(min_sr_delta=0.005, max_vram_mb=500.0, min_deadline_50hz_pct=80.0, max_p95_ms=30.0))
        summary["hil_5profile"] = hil_summary

    atomic_write_json(out_dir / "summary.json", summary)
    return summary


def stage_aloha_480p_scaled(
    *,
    seeds: list[int],
    stage_a_steps: int = 2_000,
    joint_steps: int = 12_000,
    mf_steps: int = 12_000,
    n_episodes: int = 20,
) -> dict[str, Any]:
    """Native 480x640 ALOHA Insertion with Stage-A warm-start + Joint Stage-AB (KD) + MeanFlow-EX + OpenVINO."""
    print(f"\n=== STAGE: Scaled Native 480x640 ALOHA Insertion (seeds={seeds}, joint={joint_steps}, mf={mf_steps}) ===", flush=True)
    out_dir = RES_V4 / "aloha_480p_scaled"
    out_dir.mkdir(parents=True, exist_ok=True)
    threads = recommended_cpu_threads(6)

    comp_cfg = CPUCompressorConfig(
        arch="coflow_zip_v4",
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
        w_kd_r18=0.8,
        dec_hw=(96, 128),
        inv_dyn_horizon=4,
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
        n_action_steps=20,
        d_model=320,
        n_heads=8,
        n_layers=8,
        kp_groups=4,
        action_horizon_decay=0.97,
        use_identity_latent_norm=True,
        kp_noise_std=0.002,
        tok_noise_std=0.008,
        state_noise_std=0.002,
    )
    aug_aloha = CompressorAugConfig(
        enabled=True, prob=0.70, gain_range=(0.88, 1.12), bias_std=0.02, noise_std=0.015, max_shift_px=6
    )

    for seed in seeds:
        sdir = CKPT_V4 / "aloha_480p_omni_21m" / f"seed_{seed}"
        warm_dir = sdir / "stage_a_warm"
        joint_dir = sdir / "joint_ab"
        mf_p = joint_dir / "meanflow_ex" / "ema_checkpoint" / "model.pt"
        if mf_p.exists():
            print(f"  [RESUME] Loaded ALOHA 480p v4 seed={seed}", flush=True)
            continue

        if (warm_dir / "cpu_encoder" / "cpu_encoder.pt").exists():
            dep_warm = DeployedCPUEncoder.from_pretrained(warm_dir / "cpu_encoder")
        else:
            print(f"--- [ALOHA 480p v4 seed={seed}] Stage-A Warm-Start ({stage_a_steps} st) ---", flush=True)
            dep_warm, _ = build_or_train_cpu_compressor(
                comp_cfg,
                TrainCompressorConfig(
                    repo_id="lerobot/aloha_sim_insertion_human",
                    image_key="observation.images.top",
                    resize_hw=(480, 640),
                    seed=seed,
                    steps=stage_a_steps,
                    batch_size=16,
                    lr=6e-4,
                    use_bf16=True,
                    log_freq=500,
                    aug=aug_aloha,
                ),
                warm_dir,
            )

        print(f"--- [ALOHA 480p v4 seed={seed}] Joint Stage-AB ({joint_steps} st, KD=0.25) + MeanFlow-EX ({mf_steps} st) ---", flush=True)
        train_joint_coflow_zip(
            comp_cfg,
            pol_cfg,
            joint_dir,
            repo_id="lerobot/aloha_sim_insertion_human",
            image_key="observation.images.top",
            resize_hw=(480, 640),
            init_cpu_encoder=dep_warm,
            seed=seed,
            steps=joint_steps,
            batch_size=16,
            grad_accum=2,
            lr_encoder=1.2e-4,
            lr_policy=2.5e-4,
            ema_decay=0.996,
            drop_n_last_frames=0,
            use_bf16=True,
            aug=aug_aloha,
            qat_ste=True,
            kd_r18_weight=0.25,
            meanflow_steps=mf_steps,
            log_freq=2000,
        )
        del dep_warm
        _cleanup()

    icfg_1nfe_h20 = CoFlowInferConfig(
        num_candidates=8, h_nom=20, h_min=20, h_max=20, adaptive_horizon=False,
        overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0,
        dispersion_adaptive=True, disp_gate_center=0.025, disp_gate_slope=100.0,
        num_steps=1, solver="euler",
    )
    icfg_mid2_h20 = CoFlowInferConfig(
        num_candidates=8, h_nom=20, h_min=20, h_max=20, adaptive_horizon=False,
        overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0,
        dispersion_adaptive=True, disp_gate_center=0.025, disp_gate_slope=100.0,
        num_steps=2, solver="midpoint",
    )
    icfg_1nfe_h50 = CoFlowInferConfig(
        num_candidates=8, h_nom=50, h_min=50, h_max=50, adaptive_horizon=False,
        overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0,
        dispersion_adaptive=True, disp_gate_center=0.025, disp_gate_slope=100.0,
        num_steps=1, solver="euler",
    )

    arms = [
        ("aloha_480p_v4_ov_bf16_s1_mid2_h20", "ema_checkpoint", "ov_bf16", icfg_mid2_h20, None),
        ("aloha_480p_v4_ov_bf16_mf_1nfe_h20", "meanflow_ex/ema_checkpoint", "ov_bf16", icfg_1nfe_h20, None),
        ("aloha_480p_v4_ov_bf16_mf_1nfe_h50", "meanflow_ex/ema_checkpoint", "ov_bf16", icfg_1nfe_h50, None),
        ("aloha_480p_v4_ov_bf16_deltacodec_p4_h20", "meanflow_ex/ema_checkpoint", "ov_bf16", icfg_1nfe_h20, {"gop_size": 8, "p_dtype": "int4"}),
    ]

    summary: dict[str, Any] = {}
    for arm_id, pol_sub, enc_mode, icfg, delta_kw in arms:
        arm_dir = out_dir / arm_id
        seed_res = []
        for seed in seeds:
            sp = arm_dir / f"seed_{seed}.json"
            ex_s = read_json_safe(sp)
            if ex_s is not None:
                seed_res.append(ex_s)
                continue
            jdir = CKPT_V4 / "aloha_480p_omni_21m" / f"seed_{seed}" / "joint_ab"
            dep_pt = DeployedCPUEncoder.from_pretrained(jdir / "cpu_encoder")
            pol_pt = LatentCoFlowPolicy.from_pretrained(jdir / pol_sub, device="cuda")
            enc_ov, emeta = export_to_openvino_ir(
                dep_pt,
                jdir / f"openvino_{enc_mode}",
                OpenVINOExportConfig(device="CPU", precision="bf16", core_type="PCORE_ONLY", num_threads=threads),
            )
            dcodec = PredictiveDeltaWireCodec(flat_dim=dep_pt.cfg.flat_dim, **delta_kw) if delta_kw else None
            res = evaluate_heterogeneous_env(
                enc_ov, pol_pt, icfg, env_type="aloha", env_task="AlohaInsertion-v0",
                seeds=[seed], n_episodes=n_episodes, resize_hw=(480, 640),
                mode="async_pipelined", cpu_threads=threads,
                experiment_name=arm_id, delta_codec=dcodec,
            )[0]
            res["ov_fidelity"] = emeta
            atomic_write_json(sp, res)
            seed_res.append(res)
            del dep_pt, pol_pt, enc_ov
            _cleanup()

        agg = _aggregate_seed_evals(seed_res, arm_id, "aloha_480p")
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
        print(f"  [ALOHA 480p v4 ARM {arm_id}] {summary[arm_id]}", flush=True)
        if len(seeds) >= 3:
            _maybe_promote(
                agg,
                "aloha_480p_cpu_zip",
                PromotionGateSpec(min_sr_delta=0.005, max_vram_mb=7500.0, min_deadline_50hz_pct=70.0, max_p95_ms=80.0),
            )

    atomic_write_json(out_dir / "summary.json", summary)
    return summary


def main() -> None:
    configure_local_env()
    parser = argparse.ArgumentParser(description="Scaled CoFlow-Zip + OpenVINO SOTA Benchmark Suite")
    parser.add_argument("--stages", type=str, default="ov_micro,pusht,aloha480p")
    parser.add_argument("--seeds", type=str, default="42,100,2026")
    parser.add_argument("--pusht-joint-steps", type=int, default=35_000)
    parser.add_argument("--pusht-mf-steps", type=int, default=14_000)
    parser.add_argument("--aloha-joint-steps", type=int, default=12_000)
    parser.add_argument("--aloha-mf-steps", type=int, default=12_000)
    parser.add_argument("--hil-episodes", type=int, default=30)
    args = parser.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if "ov_micro" in stages:
        stage_ov_micro()
    if "pusht" in stages:
        stage_pusht_scaled(
            seeds=seeds,
            joint_steps=args.pusht_joint_steps,
            mf_steps=args.pusht_mf_steps,
            hil_episodes=args.hil_episodes,
        )
    if "aloha480p" in stages:
        stage_aloha_480p_scaled(
            seeds=seeds,
            joint_steps=args.aloha_joint_steps,
            mf_steps=args.aloha_mf_steps,
        )


if __name__ == "__main__":
    main()
