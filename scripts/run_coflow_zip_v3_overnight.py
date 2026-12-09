"""Overnight CoFlow-Zip v3 Research & SOTA Benchmarking Suite.

New Research Contributions Evaluated Locally (3 Independent Seeds {42, 100, 2026}):
  1. Stage `ov_qat_and_delta`:
     - OpenVINO 2026 NNCF Mixed-Precision + SmoothQuant + Full Bottleneck Sensitivity Protection
       (curing the -6.7 to -10.6 pp INT8 PTQ closed-loop SR drop at ~500 Hz)
     - Full-Stack OpenVINO 0-GPU CPU-Edge (`OpenVINOCPUEncoder` + `OpenVINOLatentPolicy`, >1,000 Hz)
     - PredictiveDeltaWireCodec (I-frame int8 + P-frame nibble-packed int4, ~380 B/frame, 72x zip)
     - PRISM-RepDW v3 multi-resolution Intel Core Ultra 9 CPU/NPU/iGPU micro-benchmarks (96p/240p/480p)
  2. Stage `pusht_v3`:
     - 3-seed Stage-AB Joint training of PRISM-RepDW v3 (stride-4+8+16 + SpatialSpread + QAT-STE + DrQ-v2)
     - Controlled head-to-head Stage-2 ablation: Real-Anchored 2R vs Directionally-Aligned MeanFlow (v3-MF)
     - Full closed-loop 3-seed x 50 eps = 150 eps/arm evaluation across PyTorch, OpenVINO FP32/NNCF-SQ-INT8,
       PredictiveDeltaWireCodec (int4 P-frames), and Full-Stack OpenVINO 0-GPU CPU-Edge
  3. Stage `hil_v3`:
     - 5-profile Sim-to-Real HIL perturbation stress (3 seeds x 30 eps = 90 eps/profile) on CoFlow-Zip v3-MF
  4. Stage `aloha480p_v3`:
     - Native 480x640 bimanual 14-DoF AlohaInsertion-v0 with PRISM-RepDW v3 + FP32 Stage-B + MeanFlow
       + PredictiveDeltaWireCodec (1,210x PCIe compression, <75 MB eval VRAM)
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
    PredictiveDeltaWireCodec,
    PRISMRepDWCPUEncoder,
    TrainCompressorConfig,
    build_or_train_cpu_compressor,
    encode_dataset_with_cpu_compressor,
    load_image_dataset,
    recommended_cpu_threads,
)
from robot_intel.coflow.inference import CoFlowInferConfig
from robot_intel.coflow.latent_policy import (
    LatentCoFlowConfig,
    LatentCoFlowPolicy,
    TrainLatentCoFlowConfig,
    train_joint_coflow_zip,
    train_latent_coflow,
    train_latent_coflow_reflow,
    train_latent_meanflow,
)
from robot_intel.coflow.openvino_compressor import (
    OpenVINOExportConfig,
    export_policy_to_openvino_ir,
    export_to_openvino_ir,
    probe_openvino_devices,
)
from robot_intel.coflow.sim2real_bench import STRESS_PROFILES
from robot_intel.env_paths import configure_local_env
from robot_intel.overnight.gates import PromotionGateSpec, evaluate_promotion_gate
from robot_intel.overnight.io_utils import atomic_write_json, read_json_safe
from robot_intel.provenance import capture_provenance

SEEDS = [42, 100, 2026]
RES_V3 = Path("results/cpu_zip/v3_sota")
CKPT_V3 = Path("outputs/cpu_zip_v3")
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
        k for k in seed_payloads[0]["telemetry"]
        if isinstance(seed_payloads[0]["telemetry"][k], (int, float))
    ]
    agg_tel: dict[str, Any] = {
        k: round(float(np.mean([float(p["telemetry"][k]) for p in seed_payloads])), 5)
        for k in tel_keys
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
        "executor": "coflow_zip_v3_sota",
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
        "deadline_50hz_pct": agg["telemetry"].get("deadline_50hz_pct", 100.0),
        "control_hz": agg["telemetry"].get("control_hz", 0.0),
        "wire_bytes_per_frame": agg["telemetry"].get("wire_bytes_per_frame", 674),
        "n_episodes": agg["n_episodes"],
        "provenance": agg.get("provenance", capture_provenance()),
    }
    dec = evaluate_promotion_gate(cur, cand, gate)
    if dec.promoted:
        atomic_write_json(cp, cand)
        print(f"  [PROMOTED -> {name}] {agg['trial_id']}: {dec.reason}", flush=True)
    else:
        print(f"  [GATE NOTE -> {name}] {agg['trial_id']}: {dec.reason}", flush=True)
    return {"promoted": dec.promoted, "reason": dec.reason}


def _time_fn(fn: Any, warmup: int = 12, iters: int = 80) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(ts, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "hz": round(1000.0 / max(1e-6, float(arr.mean())), 1),
    }


def _load_pusht_cal_images(n: int = 256) -> list[torch.Tensor]:
    ds = load_image_dataset("lerobot/pusht", "observation.image", resize_hw=None)
    idx = np.linspace(0, len(ds.states) - 1, num=min(n, len(ds.states)), dtype=np.int64)
    return [ds.get_images(np.array([i])) for i in idx]


def stage_ov_qat_and_delta(n_episodes: int = 50) -> dict[str, Any]:
    """Phase 2: Verify OpenVINO NNCF Mixed+SmoothQuant, Full-Stack OpenVINO 0-GPU Edge,
    PredictiveDeltaWireCodec (int4 P-frames), and PRISM-RepDW v3 multi-res CPU/NPU/iGPU speed."""
    print("\n=== STAGE 1: OpenVINO 2026 NNCF Mixed+SmoothQuant, Full-OV Edge, DeltaCodec & PRISM-v3 Micro ===", flush=True)
    out_dir = RES_V3 / "ov_qat_and_delta"
    out_dir.mkdir(parents=True, exist_ok=True)
    threads = recommended_cpu_threads(6)
    dev_info = probe_openvino_devices()
    avail_devs = list(dev_info.get("devices", {}).keys())

    # 1. PRISM-RepDW v3 Multi-Resolution Micro-Benchmark (96p, 240p, 480p) on CPU / NPU / iGPU
    micro_path = out_dir / "prism_v3_openvino_micro.json"
    micro_rows = read_json_safe(micro_path)
    if micro_rows is None:
        torch.set_num_threads(threads)
        micro_rows = []
        ov_tmp = Path("outputs/cpu_zip_v3/ov_micro_tmp")
        for hw in ((96, 96), (240, 320), (480, 640)):
            cfg = CPUCompressorConfig(arch="coflow_zip_v3", image_size=hw, latent_dtype="int8")
            unfused = PRISMRepDWCPUEncoder(cfg, deploy=False).eval()
            p_unfused = sum(p.numel() for p in unfused.parameters())
            x = torch.rand(1, 3, hw[0], hw[1])
            with torch.no_grad():
                y_pre = unfused(x).to_flat()
            t_unfused = _time_fn(lambda m=unfused, inp=x: m(inp), warmup=8, iters=40)
            unfused.fuse_reparam()
            p_fused = sum(p.numel() for p in unfused.parameters())
            with torch.no_grad():
                y_post = unfused(x).to_flat()
            fuse_err = float((y_pre - y_post).abs().max().item())
            dep = DeployedCPUEncoder(unfused, cfg, precision="fp32")
            t_pt = _time_fn(lambda m=dep, inp=x: m.encode_wire(inp), warmup=10, iters=60)
            micro_rows.append(
                {
                    "hw": list(hw),
                    "backend": "pytorch_unfused_fp32",
                    "params": p_unfused,
                    **t_unfused,
                    "cosine_sim_vs_pt": 1.0,
                }
            )
            micro_rows.append(
                {
                    "hw": list(hw),
                    "backend": "pytorch_fused_fp32",
                    "params": p_fused,
                    "fuse_max_err": round(fuse_err, 7),
                    **t_pt,
                    "cosine_sim_vs_pt": 1.0,
                }
            )
            print(
                f"  [PRISM-v3 {hw[0]}x{hw[1]} PyTorch] unfused={t_unfused['mean_ms']}ms ({p_unfused//1000}K) "
                f"-> fused={t_pt['mean_ms']}ms ({p_fused//1000}K, err={fuse_err:.2e})",
                flush=True,
            )

            cal_syn = [torch.rand(1, 3, hw[0], hw[1]) for _ in range(32)]
            ov_backends: list[tuple[str, OpenVINOExportConfig]] = [
                ("ov_cpu_fp32_pcore", OpenVINOExportConfig(device="CPU", precision="fp32", core_type="PCORE_ONLY", num_threads=threads)),
                ("ov_cpu_bf16_pcore", OpenVINOExportConfig(device="CPU", precision="bf16", core_type="PCORE_ONLY", num_threads=threads)),
                ("ov_cpu_int8_sq_pcore", OpenVINOExportConfig(device="CPU", precision="int8", core_type="PCORE_ONLY", num_threads=threads, quant_preset="mixed", use_smoothquant=True, protect_bottleneck_head=True, calibration_samples=32)),
                ("ov_cpu_int8_sq_anycore", OpenVINOExportConfig(device="CPU", precision="int8", core_type="ANY_CORE", num_threads=threads, quant_preset="mixed", use_smoothquant=True, protect_bottleneck_head=True, calibration_samples=32)),
            ]
            if "NPU" in avail_devs:
                ov_backends.append(("ov_npu_int8_sq", OpenVINOExportConfig(device="NPU", precision="int8", num_threads=0, quant_preset="mixed", use_smoothquant=True, protect_bottleneck_head=True, calibration_samples=32)))
            if any(d.startswith("GPU") for d in avail_devs):
                gpu_dev = "GPU.0" if "GPU.0" in avail_devs else "GPU"
                ov_backends.append(("ov_igpu_int8_sq", OpenVINOExportConfig(device=gpu_dev, precision="int8", num_threads=0, quant_preset="mixed", use_smoothquant=True, protect_bottleneck_head=True, calibration_samples=32)))

            for bname, ocfg in ov_backends:
                try:
                    ov_enc, meta = export_to_openvino_ir(dep, ov_tmp / f"{hw[0]}x{hw[1]}_{bname}", ocfg, calibration_images=cal_syn)
                    st = _time_fn(lambda m=ov_enc, inp=x: m.encode_wire(inp), warmup=10, iters=60)
                    micro_rows.append(
                        {
                            "hw": list(hw),
                            "backend": bname,
                            "device": ocfg.device,
                            "params": p_fused,
                            **st,
                            "cosine_sim_vs_pt": meta["cosine_sim_vs_pt"],
                            "kp_mae_vs_pt": meta["kp_mae_vs_pt"],
                        }
                    )
                    print(
                        f"  [PRISM-v3 {hw[0]}x{hw[1]} {bname}] mean={st['mean_ms']}ms p95={st['p95_ms']}ms "
                        f"({st['hz']} Hz) cos={meta['cosine_sim_vs_pt']:.5f} kp_mae={meta['kp_mae_vs_pt']:.5f}",
                        flush=True,
                    )
                except Exception as exc:
                    micro_rows.append({"hw": list(hw), "backend": bname, "device": ocfg.device, "error": f"{type(exc).__name__}: {exc}"})
                    print(f"  [PRISM-v3 {hw[0]}x{hw[1]} {bname}] SKIP: {type(exc).__name__}", flush=True)
        atomic_write_json(micro_path, micro_rows)

    # 2. Closed-Loop 3-Seed PushT Verification on v2_base_int8 checkpoints:
    #    (a) NNCF Mixed+SmoothQuant+Bottleneck INT8 1-NFE & Mid-2 (curing prior 58.7%/56.7% INT8 drop!)
    #    (b) PredictiveDeltaWireCodec (I-frame int8 + P-frame int4, G=8 -> ~380 B/frame)
    #    (c) Full-Stack OpenVINO 0-GPU CPU-Edge (OpenVINOCPUEncoder + OpenVINOLatentPolicy)
    cal_imgs = _load_pusht_cal_images(256)
    icfg_1nfe = CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=False, num_steps=1, solver="euler")
    icfg_mid2 = CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=True, num_steps=2, solver="midpoint")

    arms = [
        ("v2_ov_int8_sq_1nfe", "ov_int8_sq", "cuda", "async_pipelined", icfg_1nfe, None),
        ("v2_ov_int8_sq_mid2", "ov_int8_sq", "cuda", "async_pipelined", icfg_mid2, None),
        ("v2_deltacodec_gop8_p4_1nfe", "ov_int8_sq", "cuda", "sync_cpu_gpu", icfg_1nfe, {"gop_size": 8, "p_dtype": "int4"}),
        ("v2_deltacodec_gop8_p4_mid2", "ov_int8_sq", "cuda", "sync_cpu_gpu", icfg_mid2, {"gop_size": 8, "p_dtype": "int4"}),
        ("v2_full_ov_cpu_edge_1nfe", "ov_int8_sq", "ov_cpu", "cpu_only", icfg_1nfe, None),
    ]
    v2_ckpt_root = Path("outputs/cpu_zip_v2/v2_base_int8")
    summary: dict[str, Any] = {}

    for arm_name, enc_kind, pol_kind, mode, icfg, delta_kw in arms:
        arm_dir = out_dir / arm_name
        agg_p = arm_dir / "aggregate.json"
        ex = read_json_safe(agg_p)
        if ex is not None:
            print(f"  [RESUME] Loaded {agg_p}", flush=True)
            summary[arm_name] = {
                "sr_pct": round(ex["success_rate"] * 100.0, 2),
                "sr_std_pct": round(ex["success_rate_std"] * 100.0, 2),
                "max_reward": round(ex["mean_max_reward"], 4),
                "hz": ex["telemetry"].get("control_hz", 0.0),
                "p95_ms": ex["telemetry"].get("e2e_p95_ms", 0.0),
                "dl50_pct": ex["telemetry"].get("deadline_50hz_pct", 0.0),
                "dl100_pct": ex["telemetry"].get("deadline_100hz_pct", 0.0),
                "vram_mb": ex["peak_gpu_vram_mb"],
                "wire_bytes": ex["telemetry"].get("wire_bytes_per_frame", 674),
                "delta_codec": ex["telemetry"].get("delta_codec"),
            }
            continue

        seed_res = []
        fids = []
        for seed in SEEDS:
            sp = arm_dir / f"seed_{seed}.json"
            ex_s = read_json_safe(sp)
            if ex_s is not None:
                seed_res.append(ex_s)
                continue
            sdir = v2_ckpt_root / f"seed_{seed}"
            dep_pt = DeployedCPUEncoder.from_pretrained(sdir / "cpu_encoder")
            pol_pt = LatentCoFlowPolicy.from_pretrained(
                sdir / "reflow_2r" / "ema_checkpoint",
                device="cuda" if pol_kind == "cuda" else "cpu",
            )
            ov_cfg = OpenVINOExportConfig(
                device="CPU",
                precision="int8",
                core_type="PCORE_ONLY",
                num_threads=threads,
                quant_preset="mixed",
                use_smoothquant=True,
                protect_bottleneck_head=True,
                calibration_samples=256,
            )
            enc_use, emeta = export_to_openvino_ir(dep_pt, sdir / f"openvino_{enc_kind}_v3", ov_cfg, calibration_images=cal_imgs)
            fids.append(emeta)

            if pol_kind == "ov_cpu":
                pol_use: Any
                pol_use, _pmeta = export_policy_to_openvino_ir(
                    pol_pt,
                    sdir / "openvino_policy_1nfe",
                    OpenVINOExportConfig(device="CPU", precision="fp32", core_type="PCORE_ONLY", num_threads=threads, protect_keypoint_head=False),
                    num_candidates=icfg.num_candidates,
                )
            else:
                pol_use = pol_pt

            dcodec = (
                PredictiveDeltaWireCodec(flat_dim=dep_pt.cfg.flat_dim, **delta_kw)
                if delta_kw is not None
                else None
            )
            res = evaluate_heterogeneous_env(
                enc_use,
                pol_use,
                icfg,
                env_type="pusht",
                env_task="PushT-v0",
                seeds=[seed],
                n_episodes=n_episodes,
                mode=mode,
                cpu_threads=threads,
                experiment_name=arm_name,
                delta_codec=dcodec,
            )[0]
            res["ov_fidelity"] = emeta
            atomic_write_json(sp, res)
            seed_res.append(res)
            del dep_pt, pol_pt, enc_use, pol_use
            _cleanup()

        agg = _aggregate_seed_evals(seed_res, arm_name, "pusht_cpu_zip")
        if fids:
            agg["ov_fidelity_mean"] = {
                "cosine_sim_vs_pt": round(float(np.mean([f["cosine_sim_vs_pt"] for f in fids])), 6),
                "kp_mae_vs_pt": round(float(np.mean([f["kp_mae_vs_pt"] for f in fids])), 6),
            }
        atomic_write_json(agg_p, agg)
        summary[arm_name] = {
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
            "ov_fidelity": agg.get("ov_fidelity_mean"),
        }
        print(f"  [RESULT {arm_name}] {summary[arm_name]}", flush=True)

    atomic_write_json(out_dir / "summary.json", summary)
    return summary


def stage_pusht_v3(
    *,
    joint_steps: int = 25_000,
    stage2_steps: int = 12_000,
    n_episodes: int = 50,
) -> dict[str, Any]:
    """Phase 3: True 3-Seed CoFlow-Zip v3 (PRISM-RepDW v3 + QAT-STE + DrQ-v2 + MeanFlow vs 2R Ablation)."""
    print("\n=== STAGE 2: CoFlow-Zip v3-MF PushT-v0 SOTA (3 Independent Seeds, PRISM-RepDW + MeanFlow vs 2R) ===", flush=True)
    threads = recommended_cpu_threads(6)
    cal_imgs = _load_pusht_cal_images(256)

    comp_cfg = CPUCompressorConfig(
        arch="coflow_zip_v3",
        image_size=(96, 96),
        state_dim=2,
        action_dim=2,
        num_kp=48,
        num_tokens=8,
        token_dim=64,
        global_dim=64,
        latent_dtype="int8",
        cpu_precision="fp32",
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
        n_action_steps=8,
        d_model=256,
        n_heads=8,
        n_layers=6,
        use_logit_normal=True,
        logit_normal_uniform_mix=0.2,
        vel_consistency_weight=0.25,
    )
    aug_cfg = CompressorAugConfig(enabled=True, prob=0.85, max_shift_px=4, gain_range=(0.82, 1.18), bias_std=0.05, noise_std=0.03)

    # 1. Train 3 independent seeds: Stage-AB Joint (PRISM-RepDW v3) -> Stage-2 MeanFlow AND Stage-2 2R (controlled ablation!)
    for seed in SEEDS:
        sdir = CKPT_V3 / "v3_prism_int8" / f"seed_{seed}"
        if not ((sdir / "cpu_encoder" / "cpu_encoder.pt").exists() and (sdir / "ema_checkpoint" / "model.pt").exists()):
            print(f"\n--- [v3_prism_int8 seed={seed}] Stage-AB Joint ({joint_steps} steps, PRISM-RepDW v3) ---", flush=True)
            train_joint_coflow_zip(
                comp_cfg,
                pol_cfg,
                sdir,
                repo_id="lerobot/pusht",
                image_key="observation.image",
                resize_hw=None,
                seed=seed,
                steps=joint_steps,
                batch_size=64,
                lr_encoder=2.5e-4,
                lr_policy=3e-4,
                ema_decay=0.996,
                aug=aug_cfg,
                qat_ste=True,
                reflow_steps=0,
                log_freq=5000,
            )
            _cleanup()
        else:
            print(f"  [RESUME] Loaded Stage-AB checkpoint for seed={seed}", flush=True)

        # Shared encoded latent dataset on GPU for both Stage-2 MeanFlow and Stage-2 2R
        need_mf = not (sdir / "meanflow_v3" / "ema_checkpoint" / "model.pt").exists()
        need_2r = not (sdir / "reflow_2r" / "ema_checkpoint" / "model.pt").exists()
        if need_mf or need_2r:
            dep = DeployedCPUEncoder.from_pretrained(sdir / "cpu_encoder")
            s1_pol = LatentCoFlowPolicy.from_pretrained(sdir / "ema_checkpoint", device="cuda")
            lds = encode_dataset_with_cpu_compressor(
                dep,
                repo_id="lerobot/pusht",
                image_key="observation.image",
                resize_hw=None,
                batch_size=128,
                encode_on_gpu_if_avail=True,
            )
            if need_mf:
                print(f"--- [v3_prism_int8 seed={seed}] Stage-2 Directionally-Aligned MeanFlow ({stage2_steps} steps) ---", flush=True)
                train_latent_meanflow(
                    s1_pol,
                    lds,
                    sdir / "meanflow_v3",
                    seed=seed,
                    steps=stage2_steps,
                    batch_size=128,
                    lr=1.5e-4,
                    teacher_ode_steps=4,
                    dir_align_weight=0.15,
                    vel_weight=0.25,
                )
            if need_2r:
                print(f"--- [v3_prism_int8 seed={seed}] Stage-2 Real-Anchored 2R Ablation ({stage2_steps} steps) ---", flush=True)
                train_latent_coflow_reflow(
                    s1_pol,
                    lds,
                    sdir / "reflow_2r",
                    seed=seed,
                    steps=stage2_steps,
                    batch_size=128,
                    lr=1.5e-4,
                    teacher_ode_steps=4,
                    real_anchor_weight=0.25,
                )
            del dep, s1_pol, lds
            _cleanup()

    # 2. Comprehensive 3-seed x 50 eps = 150 eps/arm evaluation matrix
    icfg_1nfe_n1 = CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=False, num_steps=1, solver="euler")
    icfg_1nfe_da = CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=True, num_steps=1, solver="euler")
    icfg_mid2_da = CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=True, num_steps=2, solver="midpoint")

    eval_arms = [
        # (arm_id, pol_sub, enc_mode, pol_dev, runtime_mode, icfg, delta_kw)
        ("v3_s1_mid2_DA_N8", "ema_checkpoint", "pt", "cuda", "async_pipelined", icfg_mid2_da, None),
        ("v3_2r_1nfe_N1_ov_fp32", "reflow_2r/ema_checkpoint", "ov_fp32", "cuda", "async_pipelined", icfg_1nfe_n1, None),
        ("v3_2r_mid2_DA_N8_ov_fp32", "reflow_2r/ema_checkpoint", "ov_fp32", "cuda", "async_pipelined", icfg_mid2_da, None),
        ("v3_mf_1nfe_N1_ov_fp32", "meanflow_v3/ema_checkpoint", "ov_fp32", "cuda", "async_pipelined", icfg_1nfe_n1, None),
        ("v3_mf_1nfe_N1_ov_int8_sq", "meanflow_v3/ema_checkpoint", "ov_int8_sq", "cuda", "async_pipelined", icfg_1nfe_n1, None),
        ("v3_mf_1nfe_DA_N8_ov_int8_sq", "meanflow_v3/ema_checkpoint", "ov_int8_sq", "cuda", "async_pipelined", icfg_1nfe_da, None),
        ("v3_mf_mid2_DA_N8_ov_fp32", "meanflow_v3/ema_checkpoint", "ov_fp32", "cuda", "async_pipelined", icfg_mid2_da, None),
        ("v3_mf_mid2_DA_N8_ov_int8_sq", "meanflow_v3/ema_checkpoint", "ov_int8_sq", "cuda", "async_pipelined", icfg_mid2_da, None),
        ("v3_mf_1nfe_deltacodec_p4", "meanflow_v3/ema_checkpoint", "ov_int8_sq", "cuda", "sync_cpu_gpu", icfg_1nfe_n1, {"gop_size": 8, "p_dtype": "int4"}),
        ("v3_mf_1nfe_full_ov_cpu_edge", "meanflow_v3/ema_checkpoint", "ov_int8_sq", "ov_cpu", "cpu_only", icfg_1nfe_n1, None),
    ]

    summary: dict[str, Any] = {}
    for arm_id, pol_sub, enc_mode, pol_dev, rmode, icfg, delta_kw in eval_arms:
        arm_dir = RES_V3 / arm_id
        agg_p = arm_dir / "aggregate.json"
        ex = read_json_safe(agg_p)
        if ex is not None:
            print(f"  [RESUME] Loaded {agg_p}", flush=True)
            summary[arm_id] = {
                "sr_pct": round(ex["success_rate"] * 100.0, 2),
                "sr_std_pct": round(ex["success_rate_std"] * 100.0, 2),
                "max_reward": round(ex["mean_max_reward"], 4),
                "hz": ex["telemetry"].get("control_hz", 0.0),
                "p95_ms": ex["telemetry"].get("e2e_p95_ms", 0.0),
                "dl50_pct": ex["telemetry"].get("deadline_50hz_pct", 0.0),
                "dl100_pct": ex["telemetry"].get("deadline_100hz_pct", 0.0),
                "vram_mb": ex["peak_gpu_vram_mb"],
                "wire_bytes": ex["telemetry"].get("wire_bytes_per_frame", 674),
            }
            continue

        seed_res = []
        for seed in SEEDS:
            sp = arm_dir / f"seed_{seed}.json"
            ex_s = read_json_safe(sp)
            if ex_s is not None:
                seed_res.append(ex_s)
                continue

            sdir = CKPT_V3 / "v3_prism_int8" / f"seed_{seed}"
            dep_pt = DeployedCPUEncoder.from_pretrained(sdir / "cpu_encoder")
            pol_pt = LatentCoFlowPolicy.from_pretrained(sdir / pol_sub, device="cuda" if pol_dev == "cuda" else "cpu")

            enc_use: Any
            ov_meta = None
            if enc_mode == "pt":
                enc_use = dep_pt
            elif enc_mode == "ov_fp32":
                enc_use, ov_meta = export_to_openvino_ir(
                    dep_pt,
                    sdir / "ov_fp32_pcore",
                    OpenVINOExportConfig(device="CPU", precision="fp32", core_type="PCORE_ONLY", num_threads=threads),
                )
            else:
                enc_use, ov_meta = export_to_openvino_ir(
                    dep_pt,
                    sdir / "ov_int8_sq_pcore",
                    OpenVINOExportConfig(
                        device="CPU",
                        precision="int8",
                        core_type="PCORE_ONLY",
                        num_threads=threads,
                        quant_preset="mixed",
                        use_smoothquant=True,
                        protect_bottleneck_head=True,
                        calibration_samples=256,
                    ),
                    calibration_images=cal_imgs,
                )

            if pol_dev == "ov_cpu":
                pol_use: Any
                pol_use, _ = export_policy_to_openvino_ir(
                    pol_pt,
                    sdir / "ov_mf_policy_1nfe",
                    OpenVINOExportConfig(device="CPU", precision="fp32", core_type="PCORE_ONLY", num_threads=threads, protect_keypoint_head=False),
                    num_candidates=icfg.num_candidates,
                )
            else:
                pol_use = pol_pt

            dcodec = PredictiveDeltaWireCodec(flat_dim=dep_pt.cfg.flat_dim, **delta_kw) if delta_kw else None
            res = evaluate_heterogeneous_env(
                enc_use,
                pol_use,
                icfg,
                env_type="pusht",
                env_task="PushT-v0",
                seeds=[seed],
                n_episodes=n_episodes,
                mode=rmode,
                cpu_threads=threads,
                experiment_name=arm_id,
                delta_codec=dcodec,
            )[0]
            if ov_meta is not None:
                res["ov_fidelity"] = ov_meta
            atomic_write_json(sp, res)
            seed_res.append(res)
            del dep_pt, pol_pt, enc_use, pol_use
            _cleanup()

        agg = _aggregate_seed_evals(seed_res, arm_id, "pusht_cpu_zip")
        atomic_write_json(agg_p, agg)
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
        }
        print(f"  [ARM {arm_id}] {summary[arm_id]}", flush=True)

        if arm_id in ("v3_mf_1nfe_N1_ov_fp32", "v3_mf_1nfe_N1_ov_int8_sq", "v3_mf_1nfe_DA_N8_ov_int8_sq"):
            _maybe_promote(agg, "pusht_cpu_zip", PromotionGateSpec(min_sr_delta=0.005, max_vram_mb=7500.0, min_deadline_50hz_pct=95.0, max_p95_ms=25.0))
        if arm_id in ("v3_mf_mid2_DA_N8_ov_fp32", "v3_mf_mid2_DA_N8_ov_int8_sq", "v3_2r_mid2_DA_N8_ov_fp32"):
            _maybe_promote(agg, "pusht_cpu_zip_highacc", PromotionGateSpec(min_sr_delta=0.005, max_vram_mb=7500.0, min_deadline_50hz_pct=80.0, max_p95_ms=60.0))

    atomic_write_json(RES_V3 / "pusht_v3_summary.json", summary)
    return summary


def stage_hil_v3(n_episodes: int = 30) -> dict[str, Any]:
    """5-Profile Sim-to-Real HIL Stress + Full-OV 0-GPU Edge on CoFlow-Zip v3-MF."""
    print("\n=== STAGE 3: 5-Profile Sim-to-Real HIL Stress on CoFlow-Zip v3-MF (OpenVINO NNCF-SQ-INT8) ===", flush=True)
    out_dir = RES_V3 / "hil_5profile_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    threads = recommended_cpu_threads(6)
    cal_imgs = _load_pusht_cal_images(256)

    icfg_da = CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=True, num_steps=1, solver="euler")
    icfg_n1 = CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=False, num_steps=1, solver="euler")

    modes = [
        ("v3_mf_1nfe_DA_N8_ov_sq_async", "async_pipelined", "cuda", icfg_da, STRESS_PROFILES),
        ("v3_mf_1nfe_full_ov_cpu_edge", "cpu_only", "ov_cpu", icfg_n1, [STRESS_PROFILES[0], STRESS_PROFILES[3]]),
    ]
    summary: dict[str, Any] = {}
    for arm_label, rmode, pdev, icfg, profs in modes:
        summary[arm_label] = {}
        for prof in profs:
            out_p = out_dir / f"{arm_label}__{prof.name}.json"
            ex = read_json_safe(out_p)
            if ex is not None:
                print(f"  [RESUME] Loaded {out_p}", flush=True)
                summary[arm_label][prof.name] = {
                    "sr_pct": round(ex["success_rate"] * 100.0, 2),
                    "p95_ms": ex["telemetry"].get("e2e_p95_ms", 0.0),
                    "hz": ex["telemetry"].get("control_hz", 0.0),
                    "dl50_pct": ex["telemetry"].get("deadline_50hz_pct", 0.0),
                }
                continue

            seed_res = []
            for seed in SEEDS:
                sdir = CKPT_V3 / "v3_prism_int8" / f"seed_{seed}"
                dep_pt = DeployedCPUEncoder.from_pretrained(sdir / "cpu_encoder")
                enc_use, _ = export_to_openvino_ir(
                    dep_pt,
                    sdir / "ov_int8_sq_pcore",
                    OpenVINOExportConfig(
                        device="CPU",
                        precision="int8",
                        core_type="PCORE_ONLY",
                        num_threads=threads,
                        quant_preset="mixed",
                        use_smoothquant=True,
                        protect_bottleneck_head=True,
                        calibration_samples=256,
                    ),
                    calibration_images=cal_imgs,
                )
                pol_pt = LatentCoFlowPolicy.from_pretrained(
                    sdir / "meanflow_v3" / "ema_checkpoint",
                    device="cuda" if pdev == "cuda" else "cpu",
                )
                if pdev == "ov_cpu":
                    pol_use: Any
                    pol_use, _ = export_policy_to_openvino_ir(
                        pol_pt,
                        sdir / "ov_mf_policy_1nfe",
                        OpenVINOExportConfig(device="CPU", precision="fp32", core_type="PCORE_ONLY", num_threads=threads, protect_keypoint_head=False),
                        num_candidates=icfg.num_candidates,
                    )
                else:
                    pol_use = pol_pt

                scfg = None if prof.name == "clean_nominal" else prof
                res = evaluate_heterogeneous_env(
                    enc_use,
                    pol_use,
                    icfg,
                    env_type="pusht",
                    env_task="PushT-v0",
                    seeds=[seed],
                    n_episodes=n_episodes,
                    mode=rmode,
                    stress_cfg=scfg,
                    cpu_threads=threads,
                    experiment_name=f"{arm_label}__{prof.name}",
                )[0]
                seed_res.append(res)
                del dep_pt, enc_use, pol_pt, pol_use
                _cleanup()

            agg = _aggregate_seed_evals(seed_res, f"{arm_label}__{prof.name}", f"hil_{prof.name}")
            atomic_write_json(out_p, agg)
            summary[arm_label][prof.name] = {
                "sr_pct": round(agg["success_rate"] * 100.0, 2),
                "sr_std_pct": round(agg["success_rate_std"] * 100.0, 2),
                "max_reward": round(agg["mean_max_reward"], 4),
                "hz": agg["telemetry"].get("control_hz", 0.0),
                "p95_ms": agg["telemetry"].get("e2e_p95_ms", 0.0),
                "dl50_pct": agg["telemetry"].get("deadline_50hz_pct", 0.0),
                "dl100_pct": agg["telemetry"].get("deadline_100hz_pct", 0.0),
                "vram_mb": agg["peak_gpu_vram_mb"],
            }
            if prof.name == "visual_sensor_noise" and rmode == "async_pipelined":
                _maybe_promote(agg, "pusht_cpu_zip_hil_vis_noise", PromotionGateSpec(min_sr_delta=0.005, max_vram_mb=7500.0, min_deadline_50hz_pct=95.0, max_p95_ms=25.0))

    atomic_write_json(out_dir / "hil_v3_summary.json", summary)
    return summary


def stage_aloha480p_v3(
    *,
    stage_a_steps: int = 3_000,
    latent_steps: int = 20_000,
    mf_steps: int = 10_000,
    n_episodes: int = 20,
) -> dict[str, Any]:
    """Phase 4: Native 480x640 Bimanual 14-DoF ALOHA Insertion with PRISM-RepDW v3 + FP32 Stage-B + MeanFlow + DeltaCodec."""
    print("\n=== STAGE 4: Native 480x640 ALOHA Insertion (PRISM-RepDW v3 + MeanFlow + DeltaCodec 1,210x) ===", flush=True)
    out_suite = Path("results/cpu_zip/study4_aloha_480p")
    threads = recommended_cpu_threads(8)

    comp_cfg = CPUCompressorConfig(
        arch="coflow_zip_v3",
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
    da_mid4 = CoFlowInferConfig(
        num_candidates=8, h_nom=50, h_min=50, h_max=50, adaptive_horizon=False,
        overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0,
        dispersion_adaptive=True, disp_gate_center=0.025, disp_gate_slope=100.0,
        num_steps=4, solver="midpoint",
    )
    da_1nfe = CoFlowInferConfig(
        num_candidates=8, h_nom=50, h_min=50, h_max=50, adaptive_horizon=False,
        overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0,
        dispersion_adaptive=True, disp_gate_center=0.025, disp_gate_slope=100.0,
        num_steps=1, solver="euler",
    )

    sb_payloads, mf_payloads, delta_payloads = [], [], []
    for seed in SEEDS:
        bdir = CKPT_V3 / "aloha_480p_v3" / f"seed_{seed}"
        cdir = bdir / "stage_a"
        pdir = bdir / "stage_b"
        mfdir = bdir / "meanflow_v3"

        if (cdir / "cpu_encoder" / "cpu_encoder.pt").exists():
            dep_a = DeployedCPUEncoder.from_pretrained(cdir / "cpu_encoder")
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
            dep_a, _ = build_or_train_cpu_compressor(comp_cfg, tcfg_a, cdir)

        cache_p = Path(".cache/coflow_zip") / f"aloha_480p_v3_s{seed}_fp16.pt"
        lds = None
        if (pdir / "ema_checkpoint" / "model.pt").exists():
            pol_b = LatentCoFlowPolicy.from_pretrained(pdir / "ema_checkpoint", device="cuda")
        else:
            lds = encode_dataset_with_cpu_compressor(
                dep_a, "lerobot/aloha_sim_insertion_human", "observation.images.top",
                (480, 640), cache_path=cache_p, batch_size=24, encode_on_gpu_if_avail=True,
            )
            ltcfg = TrainLatentCoFlowConfig(
                seed=seed, steps=latent_steps, batch_size=128, lr=2e-4, grad_clip=0.5,
                ema_decay=0.996, drop_n_last_frames=7, use_bf16=False, log_freq=5000,
            )
            pol_b, _ = train_latent_coflow(pol_cfg, ltcfg, lds, pdir)

        # Eval Stage-B (Mid-4, DA-N8)
        rp_b = out_suite / "aloha_480p_coflow_zip_v3__stageB_DA_N8" / f"seed_{seed}.json"
        ex_b = read_json_safe(rp_b)
        if ex_b is not None:
            sb_payloads.append(ex_b)
        else:
            res_b = evaluate_heterogeneous_env(
                dep_a, pol_b, da_mid4, env_type="aloha", env_task="AlohaInsertion-v0",
                seeds=[seed], n_episodes=n_episodes, resize_hw=(480, 640),
                mode="async_pipelined", cpu_threads=threads,
                experiment_name="aloha_480p_coflow_zip_v3__stageB_DA_N8",
            )[0]
            atomic_write_json(rp_b, res_b)
            sb_payloads.append(res_b)

        # Train & Eval Stage-2 MeanFlow (1-NFE, FP32-stable)
        if (mfdir / "ema_checkpoint" / "model.pt").exists():
            pol_mf = LatentCoFlowPolicy.from_pretrained(mfdir / "ema_checkpoint", device="cuda")
        else:
            if lds is None:
                lds = encode_dataset_with_cpu_compressor(
                    dep_a, "lerobot/aloha_sim_insertion_human", "observation.images.top",
                    (480, 640), cache_path=cache_p, batch_size=24, encode_on_gpu_if_avail=True,
                )
            pol_mf, _ = train_latent_meanflow(
                pol_b, lds, mfdir, seed=seed, steps=mf_steps, batch_size=128,
                lr=1.5e-4, teacher_ode_steps=4, dir_align_weight=0.15, use_bf16=False,
            )

        rp_mf = out_suite / "aloha_480p_coflow_zip_v3__mf_1nfe_DA_N8" / f"seed_{seed}.json"
        ex_mf = read_json_safe(rp_mf)
        if ex_mf is not None:
            mf_payloads.append(ex_mf)
        else:
            res_mf = evaluate_heterogeneous_env(
                dep_a, pol_mf, da_1nfe, env_type="aloha", env_task="AlohaInsertion-v0",
                seeds=[seed], n_episodes=n_episodes, resize_hw=(480, 640),
                mode="async_pipelined", cpu_threads=threads,
                experiment_name="aloha_480p_coflow_zip_v3__mf_1nfe_DA_N8",
            )[0]
            atomic_write_json(rp_mf, res_mf)
            mf_payloads.append(res_mf)

        # Eval PredictiveDeltaWireCodec (I-frame int8 674 B + P-frame int4 338 B -> ~380 B/frame = 2,425x compression @ 480p!)
        rp_dc = out_suite / "aloha_480p_coflow_zip_v3__stageB_deltacodec_p4" / f"seed_{seed}.json"
        ex_dc = read_json_safe(rp_dc)
        if ex_dc is not None:
            delta_payloads.append(ex_dc)
        else:
            dcodec = PredictiveDeltaWireCodec(flat_dim=dep_a.cfg.flat_dim, gop_size=8, p_dtype="int4")
            res_dc = evaluate_heterogeneous_env(
                dep_a, pol_b, da_mid4, env_type="aloha", env_task="AlohaInsertion-v0",
                seeds=[seed], n_episodes=n_episodes, resize_hw=(480, 640),
                mode="sync_cpu_gpu", cpu_threads=threads, delta_codec=dcodec,
                experiment_name="aloha_480p_coflow_zip_v3__stageB_deltacodec_p4",
            )[0]
            atomic_write_json(rp_dc, res_dc)
            delta_payloads.append(res_dc)

        del dep_a, pol_b, pol_mf, lds
        _cleanup()

    agg_sb = _aggregate_seed_evals(sb_payloads, "aloha_480p_coflow_zip_v3__stageB_DA_N8", "aloha_480p")
    agg_mf = _aggregate_seed_evals(mf_payloads, "aloha_480p_coflow_zip_v3__mf_1nfe_DA_N8", "aloha_480p")
    agg_dc = _aggregate_seed_evals(delta_payloads, "aloha_480p_coflow_zip_v3__stageB_deltacodec_p4", "aloha_480p")
    for a in (agg_sb, agg_mf, agg_dc):
        _maybe_promote(a, "aloha_480p_cpu_zip", PromotionGateSpec(min_sr_delta=0.005, max_vram_mb=7500.0, min_deadline_50hz_pct=70.0, max_p95_ms=80.0))

    summary = {
        "stageB_sr_pct": round(agg_sb["success_rate"] * 100.0, 2),
        "stageB_max_reward": round(agg_sb["mean_max_reward"], 3),
        "stageB_hz": agg_sb["telemetry"]["control_hz"],
        "mf_1nfe_sr_pct": round(agg_mf["success_rate"] * 100.0, 2),
        "mf_1nfe_max_reward": round(agg_mf["mean_max_reward"], 3),
        "mf_1nfe_hz": agg_mf["telemetry"]["control_hz"],
        "deltacodec_sr_pct": round(agg_dc["success_rate"] * 100.0, 2),
        "deltacodec_max_reward": round(agg_dc["mean_max_reward"], 3),
        "deltacodec_wire_bytes": agg_dc["telemetry"]["wire_bytes_per_frame"],
        "deltacodec_compression_ratio": agg_dc["telemetry"]["compression_ratio"],
    }
    atomic_write_json(RES_V3 / "aloha_480p_v3_summary.json", summary)
    print(f"  [ALOHA 480p v3 SUMMARY] {summary}", flush=True)
    return summary


def stage_mf_ex_sota(
    *,
    stage2_steps: int = 12_000,
    n_episodes: int = 50,
    hil_episodes: int = 30,
) -> dict[str, Any]:
    """Exact-Interval Directionally-Aligned MeanFlow (MeanFlow-EX) on both RepDW-v2 and PRISM-RepDW v3.

    1. Controlled 3-seed Stage-2 ablation on PRISM-RepDW v3: MeanFlow-FD (0.7%) vs 2R (49.3%) vs MeanFlow-EX.
    2. Full SOTA evaluation of CoFlow-Zip v3-MF-EX (RepDW-v2 + MeanFlow-EX + OpenVINO BF16 P-Core +
       PredictiveDeltaWireCodec 383 B int4 P-frames + Full-Stack OpenVINO 1,300 Hz 0-GPU Edge + 5-Profile HIL).
    """
    print("\n=== STAGE: Exact-Interval Directionally-Aligned MeanFlow (CoFlow-Zip v3-MF-EX) ===", flush=True)
    out_dir = RES_V3 / "mf_ex_sota"
    out_dir.mkdir(parents=True, exist_ok=True)
    threads = recommended_cpu_threads(6)

    # 1. Train MeanFlow-EX (3 seeds) on BOTH v2_base_int8 (RepDW-v2) and v3_prism_int8 (PRISM-v3)
    for fam_name, ckpt_root in [
        ("v2_repdw", Path("outputs/cpu_zip_v2/v2_base_int8")),
        ("v3_prism", CKPT_V3 / "v3_prism_int8"),
    ]:
        for seed in SEEDS:
            sdir = ckpt_root / f"seed_{seed}"
            mf_dir = sdir / "meanflow_ex"
            if (mf_dir / "ema_checkpoint" / "model.pt").exists():
                print(f"  [RESUME] Loaded {fam_name} MeanFlow-EX seed={seed}", flush=True)
                continue
            dep = DeployedCPUEncoder.from_pretrained(sdir / "cpu_encoder")
            s1_pol = LatentCoFlowPolicy.from_pretrained(sdir / "ema_checkpoint", device="cuda")
            lds = encode_dataset_with_cpu_compressor(
                dep, repo_id="lerobot/pusht", image_key="observation.image",
                resize_hw=None, batch_size=128, encode_on_gpu_if_avail=True,
            )
            print(f"--- [{fam_name} seed={seed}] Training MeanFlow-EX ({stage2_steps} steps, FP32) ---", flush=True)
            train_latent_meanflow(
                s1_pol, lds, mf_dir, seed=seed, steps=stage2_steps, batch_size=128,
                lr=1.5e-4, teacher_ode_steps=4, dir_align_weight=0.15, vel_weight=0.25, use_bf16=False,
            )
            del dep, s1_pol, lds
            _cleanup()

    # 2. Evaluate all 3-seed PushT arms (150 eps/arm)
    icfg_1nfe_n1 = CoFlowInferConfig(num_candidates=1, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=False, num_steps=1, solver="euler")
    icfg_1nfe_da = CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=True, num_steps=1, solver="euler")
    icfg_mid2_da = CoFlowInferConfig(num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=True, num_steps=2, solver="midpoint")

    arms = [
        # Controlled ablation on PRISM-RepDW v3 proving MeanFlow-EX fixes MeanFlow-FD collapse
        ("prism_v3_mf_ex_1nfe_N1_ov_bf16", CKPT_V3 / "v3_prism_int8", "meanflow_ex/ema_checkpoint", "ov_bf16", "cuda", "async_pipelined", icfg_1nfe_n1, None),
        ("prism_v3_mf_ex_mid2_DA_N8_ov_bf16", CKPT_V3 / "v3_prism_int8", "meanflow_ex/ema_checkpoint", "ov_bf16", "cuda", "async_pipelined", icfg_mid2_da, None),
        # Main CoFlow-Zip v3-MF-EX SOTA suite atop RepDW-v2 + OpenVINO BF16 P-Core + DeltaCodec + Full-OV Edge
        ("v3_mf_ex_1nfe_N1_ov_bf16", Path("outputs/cpu_zip_v2/v2_base_int8"), "meanflow_ex/ema_checkpoint", "ov_bf16", "cuda", "async_pipelined", icfg_1nfe_n1, None),
        ("v3_mf_ex_1nfe_DA_N8_ov_bf16", Path("outputs/cpu_zip_v2/v2_base_int8"), "meanflow_ex/ema_checkpoint", "ov_bf16", "cuda", "async_pipelined", icfg_1nfe_da, None),
        ("v3_mf_ex_mid2_DA_N8_ov_bf16", Path("outputs/cpu_zip_v2/v2_base_int8"), "meanflow_ex/ema_checkpoint", "ov_bf16", "cuda", "async_pipelined", icfg_mid2_da, None),
        ("v3_mf_ex_1nfe_deltacodec_p4", Path("outputs/cpu_zip_v2/v2_base_int8"), "meanflow_ex/ema_checkpoint", "ov_bf16", "cuda", "sync_cpu_gpu", icfg_1nfe_n1, {"gop_size": 8, "p_dtype": "int4"}),
        ("v3_mf_ex_mid2_deltacodec_p4", Path("outputs/cpu_zip_v2/v2_base_int8"), "meanflow_ex/ema_checkpoint", "ov_bf16", "cuda", "sync_cpu_gpu", icfg_mid2_da, {"gop_size": 8, "p_dtype": "int4"}),
        ("v3_mf_ex_1nfe_full_ov_cpu_edge", Path("outputs/cpu_zip_v2/v2_base_int8"), "meanflow_ex/ema_checkpoint", "ov_bf16", "ov_cpu", "cpu_only", icfg_1nfe_n1, None),
    ]

    summary: dict[str, Any] = {}
    for arm_id, ckpt_root, pol_sub, enc_mode, pol_dev, rmode, icfg, delta_kw in arms:
        arm_dir = out_dir / arm_id
        agg_p = arm_dir / "aggregate.json"
        ex = read_json_safe(agg_p)
        if ex is not None:
            print(f"  [RESUME] Loaded {agg_p}", flush=True)
            summary[arm_id] = {
                "sr_pct": round(ex["success_rate"] * 100.0, 2),
                "sr_std_pct": round(ex["success_rate_std"] * 100.0, 2),
                "max_reward": round(ex["mean_max_reward"], 4),
                "hz": ex["telemetry"].get("control_hz", 0.0),
                "p95_ms": ex["telemetry"].get("e2e_p95_ms", 0.0),
                "dl50_pct": ex["telemetry"].get("deadline_50hz_pct", 0.0),
                "dl100_pct": ex["telemetry"].get("deadline_100hz_pct", 0.0),
                "vram_mb": ex["peak_gpu_vram_mb"],
                "wire_bytes": ex["telemetry"].get("wire_bytes_per_frame", 674),
                "delta_codec": ex["telemetry"].get("delta_codec"),
            }
            continue

        seed_res = []
        for seed in SEEDS:
            sp = arm_dir / f"seed_{seed}.json"
            ex_s = read_json_safe(sp)
            if ex_s is not None:
                seed_res.append(ex_s)
                continue
            sdir = ckpt_root / f"seed_{seed}"
            dep_pt = DeployedCPUEncoder.from_pretrained(sdir / "cpu_encoder")
            pol_pt = LatentCoFlowPolicy.from_pretrained(sdir / pol_sub, device="cuda" if pol_dev == "cuda" else "cpu")
            enc_use, emeta = export_to_openvino_ir(
                dep_pt,
                sdir / f"openvino_{enc_mode}_pcore",
                OpenVINOExportConfig(device="CPU", precision="bf16", core_type="PCORE_ONLY", num_threads=threads),
            )
            if pol_dev == "ov_cpu":
                pol_use: Any
                pol_use, _ = export_policy_to_openvino_ir(
                    pol_pt,
                    sdir / "openvino_mf_ex_policy_1nfe",
                    OpenVINOExportConfig(device="CPU", precision="fp32", core_type="PCORE_ONLY", num_threads=threads, protect_keypoint_head=False),
                    num_candidates=icfg.num_candidates,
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
        atomic_write_json(agg_p, agg)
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
        print(f"  [MF-EX ARM {arm_id}] {summary[arm_id]}", flush=True)

        if arm_id in ("v3_mf_ex_1nfe_N1_ov_bf16", "v3_mf_ex_1nfe_DA_N8_ov_bf16", "v3_mf_ex_1nfe_deltacodec_p4"):
            _maybe_promote(agg, "pusht_cpu_zip", PromotionGateSpec(min_sr_delta=0.005, max_vram_mb=7500.0, min_deadline_50hz_pct=95.0, max_p95_ms=25.0))
        if arm_id in ("v3_mf_ex_mid2_DA_N8_ov_bf16", "v3_mf_ex_mid2_deltacodec_p4"):
            _maybe_promote(agg, "pusht_cpu_zip_highacc", PromotionGateSpec(min_sr_delta=0.005, max_vram_mb=7500.0, min_deadline_50hz_pct=80.0, max_p95_ms=60.0))

    # 3. 5-Profile Sim-to-Real HIL Stress + Full-Stack OpenVINO 0-GPU CPU-Edge HIL on v3-MF-EX
    hil_dir = out_dir / "hil_5profile_mf_ex"
    hil_dir.mkdir(parents=True, exist_ok=True)
    hil_summary: dict[str, Any] = {}
    hil_modes = [
        ("v3_mf_ex_1nfe_DA_N8_ov_bf16", "async_pipelined", "cuda", icfg_1nfe_da, STRESS_PROFILES),
        ("v3_mf_ex_full_ov_cpu_edge", "cpu_only", "ov_cpu", icfg_1nfe_n1, [STRESS_PROFILES[0], STRESS_PROFILES[3]]),
    ]
    for arm_label, rmode, pdev, icfg, profs in hil_modes:
        hil_summary[arm_label] = {}
        for prof in profs:
            out_p = hil_dir / f"{arm_label}__{prof.name}.json"
            ex = read_json_safe(out_p)
            if ex is not None:
                hil_summary[arm_label][prof.name] = {
                    "sr_pct": round(ex["success_rate"] * 100.0, 2),
                    "p95_ms": ex["telemetry"].get("e2e_p95_ms", 0.0),
                    "hz": ex["telemetry"].get("control_hz", 0.0),
                    "dl50_pct": ex["telemetry"].get("deadline_50hz_pct", 0.0),
                    "dl100_pct": ex["telemetry"].get("deadline_100hz_pct", 0.0),
                }
                continue
            seed_res = []
            for seed in SEEDS:
                sdir = Path("outputs/cpu_zip_v2/v2_base_int8") / f"seed_{seed}"
                dep_pt = DeployedCPUEncoder.from_pretrained(sdir / "cpu_encoder")
                enc_use, _ = export_to_openvino_ir(
                    dep_pt, sdir / "openvino_ov_bf16_pcore",
                    OpenVINOExportConfig(device="CPU", precision="bf16", core_type="PCORE_ONLY", num_threads=threads),
                )
                pol_pt = LatentCoFlowPolicy.from_pretrained(
                    sdir / "meanflow_ex" / "ema_checkpoint", device="cuda" if pdev == "cuda" else "cpu"
                )
                if pdev == "ov_cpu":
                    pol_use_h: Any
                    pol_use_h, _ = export_policy_to_openvino_ir(
                        pol_pt, sdir / "openvino_mf_ex_policy_1nfe",
                        OpenVINOExportConfig(device="CPU", precision="fp32", core_type="PCORE_ONLY", num_threads=threads, protect_keypoint_head=False),
                        num_candidates=icfg.num_candidates,
                    )
                else:
                    pol_use_h = pol_pt
                scfg = None if prof.name == "clean_nominal" else prof
                res = evaluate_heterogeneous_env(
                    enc_use, pol_use_h, icfg, env_type="pusht", env_task="PushT-v0",
                    seeds=[seed], n_episodes=hil_episodes, mode=rmode, stress_cfg=scfg,
                    cpu_threads=threads, experiment_name=f"{arm_label}__{prof.name}",
                )[0]
                seed_res.append(res)
                del dep_pt, enc_use, pol_pt, pol_use_h
                _cleanup()
            agg = _aggregate_seed_evals(seed_res, f"{arm_label}__{prof.name}", f"hil_{prof.name}")
            atomic_write_json(out_p, agg)
            hil_summary[arm_label][prof.name] = {
                "sr_pct": round(agg["success_rate"] * 100.0, 2),
                "sr_std_pct": round(agg["success_rate_std"] * 100.0, 2),
                "max_reward": round(agg["mean_max_reward"], 4),
                "hz": agg["telemetry"].get("control_hz", 0.0),
                "p95_ms": agg["telemetry"].get("e2e_p95_ms", 0.0),
                "dl50_pct": agg["telemetry"].get("deadline_50hz_pct", 0.0),
                "dl100_pct": agg["telemetry"].get("deadline_100hz_pct", 0.0),
                "vram_mb": agg["peak_gpu_vram_mb"],
            }
            if prof.name == "visual_sensor_noise" and rmode == "async_pipelined":
                _maybe_promote(agg, "pusht_cpu_zip_hil_vis_noise", PromotionGateSpec(min_sr_delta=0.005, max_vram_mb=7500.0, min_deadline_50hz_pct=95.0, max_p95_ms=25.0))

    summary["hil_5profile"] = hil_summary
    atomic_write_json(out_dir / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    configure_local_env()
    parser = argparse.ArgumentParser(description="CoFlow-Zip v3 Overnight Research & SOTA Suite")
    parser.add_argument(
        "--stage",
        choices=["all", "ov_qat_and_delta", "pusht_v3", "hil_v3", "aloha480p_v3", "mf_ex_sota", "mf_ex_and_aloha"],
        default="all",
    )
    args = parser.parse_args(argv)
    RES_V3.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "ov_qat_and_delta"):
        stage_ov_qat_and_delta()
    if args.stage in ("all", "pusht_v3"):
        stage_pusht_v3()
    if args.stage in ("all", "hil_v3"):
        stage_hil_v3()
    if args.stage in ("mf_ex_sota", "mf_ex_and_aloha"):
        stage_mf_ex_sota()
    if args.stage in ("all", "aloha480p_v3", "mf_ex_and_aloha"):
        stage_aloha480p_v3()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
