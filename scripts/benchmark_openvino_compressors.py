#!/usr/bin/env python3
"""OpenVINO 2026 + NNCF Static INT8 CPU/NPU Benchmark & Closed-Loop Parity Suite.

Benchmarks:
  1. Single-frame micro-latency (mean, p50, p95, Hz) across 96x96, 240x320, 480x640 comparing:
       - PyTorch CPU (fp32, bf16, dynamic int8)
       - OpenVINO CPU (fp32 PCORE_ONLY, bf16 PCORE_ONLY, NNCF-INT8 PCORE_ONLY, NNCF-INT8 ANY_CORE)
       - OpenVINO Intel NPU / Intel iGPU (auto-probed if available on Intel Core Ultra 9)
     across DWConv v1, fused RepDW v2, and Training-Free Frozen ResNet-18.
  2. Closed-loop PushT-v0 accuracy & control-Hz parity on trained 3-seed CoFlow-Zip v2 checkpoints
     (PyTorch CPU vs OpenVINO CPU FP32 vs OpenVINO CPU NNCF-INT8 + native C++ async InferRequest).
"""

from __future__ import annotations

import argparse
import gc
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robot_intel.coflow.async_runtime import evaluate_heterogeneous_env
from robot_intel.coflow.cpu_compressor import (
    CPUCompressorConfig,
    DeployedCPUEncoder,
    DWConvCPUEncoder,
    RepDWCPUEncoder,
    TrainingFreeFrozenR18Encoder,
    load_image_dataset,
    recommended_cpu_threads,
)
from robot_intel.coflow.inference import CoFlowInferConfig
from robot_intel.coflow.latent_policy import LatentCoFlowPolicy
from robot_intel.coflow.openvino_compressor import (
    OpenVINOExportConfig,
    export_to_openvino_ir,
    probe_openvino_devices,
)
from robot_intel.env_paths import configure_local_env
from robot_intel.overnight.io_utils import atomic_write_json
from robot_intel.provenance import capture_provenance

RES_OUT = Path("results/cpu_zip/v2_sota/openvino_cpu_benchmark.json")
SEEDS = [42, 100, 2026]


def _bench_encoder_latency(enc: Any, hw: tuple[int, int], *, warmup: int = 15, iters: int = 100) -> dict[str, float]:
    x = torch.rand(1, 3, hw[0], hw[1], dtype=torch.float32)
    for _ in range(warmup):
        _ = enc.encode_wire(x)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = enc.encode_wire(x)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "hz": round(1000.0 / max(1e-6, float(np.mean(arr))), 1),
    }


def run_micro_benchmarks(ov_info: dict[str, Any]) -> list[dict[str, Any]]:
    threads = recommended_cpu_threads(6)
    torch.set_num_threads(threads)
    avail_devs = list(ov_info.get("devices", {}).keys())
    print(f"=== OpenVINO Devices Discovered: {ov_info.get('devices', {})} (threads={threads}) ===", flush=True)

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for hw in ((96, 96), (240, 320), (480, 640)):
            iters = 120 if hw[0] <= 120 else 45
            arch_builders = [
                ("dwconv_v1", CPUCompressorConfig(arch="coflow_zip", image_size=hw, latent_dtype="int8")),
                ("repdw_v2_fused", CPUCompressorConfig(arch="coflow_zip_v2", image_size=hw, latent_dtype="int8")),
                ("tf_frozen_r18", CPUCompressorConfig(arch="tf_frozen_r18", image_size=hw, latent_dtype="int8")),
            ]
            for arch_label, ccfg in arch_builders:
                if arch_label == "dwconv_v1":
                    raw_enc: torch.nn.Module = DWConvCPUEncoder(ccfg).eval()
                elif arch_label == "repdw_v2_fused":
                    e2 = RepDWCPUEncoder(ccfg, deploy=False).eval()
                    e2.fuse_reparam()
                    ccfg.reparam_fused = True
                    raw_enc = e2
                else:
                    raw_enc = TrainingFreeFrozenR18Encoder(ccfg, pretrained=False).eval()

                # 1. PyTorch CPU baselines (fp32, bf16, dyn_int8)
                for pt_prec in ("fp32", "bf16", "int8"):
                    dep = DeployedCPUEncoder(raw_enc, ccfg, precision=pt_prec)
                    stats = _bench_encoder_latency(dep, hw, iters=iters)
                    row = {
                        "hw": list(hw),
                        "arch": arch_label,
                        "backend": f"pytorch_{pt_prec}",
                        "device": "CPU",
                        "core_type": "OS_DEFAULT",
                        "cpu_threads": threads,
                        **stats,
                        "cosine_sim_vs_pt": 1.0 if pt_prec == "fp32" else None,
                    }
                    rows.append(row)
                    print(
                        f"  [{hw[0]}x{hw[1]} {arch_label:14s} pytorch_{pt_prec:8s}] "
                        f"mean={stats['mean_ms']:.2f}ms p95={stats['p95_ms']:.2f}ms ({stats['hz']:.1f} Hz)",
                        flush=True,
                    )

                # 2. OpenVINO CPU variants (fp32 PCORE, bf16 PCORE, NNCF-INT8 PCORE, NNCF-INT8 ANY_CORE)
                dep_fp32 = DeployedCPUEncoder(raw_enc, ccfg, precision="fp32")
                ov_variants = [
                    ("ov_cpu_fp32_pcore", OpenVINOExportConfig(device="CPU", precision="fp32", core_type="PCORE_ONLY", num_threads=threads)),
                    ("ov_cpu_bf16_pcore", OpenVINOExportConfig(device="CPU", precision="bf16", core_type="PCORE_ONLY", num_threads=threads)),
                    ("ov_cpu_int8_pcore", OpenVINOExportConfig(device="CPU", precision="int8", core_type="PCORE_ONLY", num_threads=threads, calibration_samples=32)),
                    ("ov_cpu_int8_anycore", OpenVINOExportConfig(device="CPU", precision="int8", core_type="ANY_CORE", num_threads=threads, calibration_samples=32)),
                ]
                # Auto-probe Intel NPU and Intel iGPU (GPU.0) if present on Core Ultra 9
                if "NPU" in avail_devs:
                    ov_variants.append(
                        (
                            "ov_npu_int8",
                            OpenVINOExportConfig(device="NPU", precision="int8", calibration_samples=32),
                        )
                    )
                igpu_dev = next(
                    (
                        d
                        for d, name in ov_info.get("devices", {}).items()
                        if d.startswith("GPU") and "Intel" in name
                    ),
                    None,
                )
                if igpu_dev is not None:
                    ov_variants.append(
                        (
                            "ov_gpu_int8",
                            OpenVINOExportConfig(device=igpu_dev, precision="int8", calibration_samples=32),
                        )
                    )

                for b_label, ov_cfg in ov_variants:
                    try:
                        ov_enc, meta = export_to_openvino_ir(
                            dep_fp32, tmp / f"{hw[0]}_{arch_label}_{b_label}", ov_cfg
                        )
                        stats = _bench_encoder_latency(ov_enc, hw, iters=iters)
                        row = {
                            "hw": list(hw),
                            "arch": arch_label,
                            "backend": b_label,
                            "device": ov_cfg.device,
                            "core_type": ov_cfg.core_type if ov_cfg.device == "CPU" else ov_cfg.device,
                            "cpu_threads": threads if ov_cfg.device == "CPU" else 0,
                            **stats,
                            "cosine_sim_vs_pt": meta["cosine_sim_vs_pt"],
                            "kp_mae_vs_pt": meta["kp_mae_vs_pt"],
                        }
                        rows.append(row)
                        print(
                            f"  [{hw[0]}x{hw[1]} {arch_label:14s} {b_label:19s}] "
                            f"mean={stats['mean_ms']:.2f}ms p95={stats['p95_ms']:.2f}ms "
                            f"({stats['hz']:.1f} Hz) cos={meta['cosine_sim_vs_pt']:.4f}",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"  [SKIP {hw[0]}x{hw[1]} {arch_label} {b_label}] {type(exc).__name__}: {exc}", flush=True)
                        rows.append(
                            {
                                "hw": list(hw),
                                "arch": arch_label,
                                "backend": b_label,
                                "device": ov_cfg.device,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
    return rows


def run_closed_loop_parity(tag: str = "v2_base_int8", n_episodes: int = 50) -> dict[str, Any]:
    """Compare closed-loop PushT-v0 SR, MaxR, Hz, and p95: PyTorch CPU vs OpenVINO FP32 vs OpenVINO NNCF-INT8."""
    ckpt_root = Path("outputs/cpu_zip_v2") / tag
    if not ckpt_root.exists():
        print(f"[NOTE] Trained checkpoints not found at {ckpt_root}; skipping closed-loop parity.", flush=True)
        return {}

    avail_seeds = [
        s for s in SEEDS
        if (ckpt_root / f"seed_{s}" / "cpu_encoder" / "cpu_encoder.pt").exists()
        and (
            (ckpt_root / f"seed_{s}" / "reflow_2r" / "ema_checkpoint" / "model.pt").exists()
            or (ckpt_root / f"seed_{s}" / "ema_checkpoint" / "model.pt").exists()
        )
    ]
    if not avail_seeds:
        print(f"[NOTE] No completed seeds found under {ckpt_root}; skipping closed-loop parity.", flush=True)
        return {}

    print(f"\n=== Closed-Loop PushT Parity (PyTorch vs OpenVINO FP32 vs NNCF-INT8, seeds={avail_seeds}) ===", flush=True)
    ds = load_image_dataset("lerobot/pusht", "observation.image", resize_hw=None)
    cal_idx = np.linspace(0, len(ds.states) - 1, num=min(256, len(ds.states)), dtype=np.int64)
    cal_imgs = [ds.get_images(np.array([i])) for i in cal_idx]

    threads = recommended_cpu_threads(6)
    icfg_1nfe = CoFlowInferConfig(
        num_candidates=1,
        h_nom=8,
        h_min=8,
        h_max=8,
        adaptive_horizon=False,
        dispersion_adaptive=False,
        num_steps=1,
        solver="euler",
    )
    icfg_mid2 = CoFlowInferConfig(
        num_candidates=8,
        h_nom=8,
        h_min=8,
        h_max=8,
        adaptive_horizon=False,
        dispersion_adaptive=True,
        num_steps=2,
        solver="midpoint",
    )

    parity_out: dict[str, Any] = {}
    variants = [
        ("pytorch_fp32_1nfe", None, icfg_1nfe),
        ("ov_cpu_fp32_pcore_1nfe", OpenVINOExportConfig(device="CPU", precision="fp32", core_type="PCORE_ONLY", num_threads=threads), icfg_1nfe),
        ("ov_cpu_int8_pcore_1nfe", OpenVINOExportConfig(device="CPU", precision="int8", core_type="PCORE_ONLY", num_threads=threads, calibration_samples=256), icfg_1nfe),
        ("ov_cpu_int8_pcore_mid2", OpenVINOExportConfig(device="CPU", precision="int8", core_type="PCORE_ONLY", num_threads=threads, calibration_samples=256), icfg_mid2),
    ]

    for v_name, ov_cfg, icfg in variants:
        seed_res = []
        fidelities = []
        for seed in avail_seeds:
            sdir = ckpt_root / f"seed_{seed}"
            dep_pt = DeployedCPUEncoder.from_pretrained(sdir / "cpu_encoder")
            pol_path = (
                sdir / "reflow_2r" / "ema_checkpoint"
                if (sdir / "reflow_2r" / "ema_checkpoint" / "model.pt").exists()
                else sdir / "ema_checkpoint"
            )
            pol = LatentCoFlowPolicy.from_pretrained(pol_path, device="cuda")

            if ov_cfg is None:
                enc_use: Any = dep_pt
            else:
                enc_use, meta = export_to_openvino_ir(
                    dep_pt, sdir / f"openvino_{v_name}", ov_cfg, calibration_images=cal_imgs
                )
                fidelities.append(meta)

            res = evaluate_heterogeneous_env(
                enc_use,
                pol,
                icfg,
                env_type="pusht",
                env_task="PushT-v0",
                seeds=[seed],
                n_episodes=n_episodes,
                mode="async_pipelined",
                cpu_threads=threads,
                experiment_name=f"{tag}__{v_name}",
            )[0]
            seed_res.append(res)
            del pol, dep_pt, enc_use
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        parity_out[v_name] = {
            "n_seeds": len(seed_res),
            "n_episodes": sum(r["n_episodes"] for r in seed_res),
            "sr_pct": round(float(np.mean([r["success_rate"] * 100.0 for r in seed_res])), 2),
            "sr_std_pct": round(float(np.std([r["success_rate"] * 100.0 for r in seed_res])), 2),
            "max_reward": round(float(np.mean([r["mean_max_reward"] for r in seed_res])), 4),
            "control_hz": round(float(np.mean([r["telemetry"]["control_hz"] for r in seed_res])), 1),
            "e2e_p95_ms": round(float(np.mean([r["telemetry"]["e2e_p95_ms"] for r in seed_res])), 2),
            "cpu_encode_active_ms": round(float(np.mean([r["telemetry"]["cpu_encode_active_mean_ms"] for r in seed_res])), 3),
            "deadline_50hz_pct": round(float(np.mean([r["telemetry"]["deadline_50hz_pct"] for r in seed_res])), 2),
            "deadline_100hz_pct": round(float(np.mean([r["telemetry"]["deadline_100hz_pct"] for r in seed_res])), 2),
            "peak_gpu_vram_mb": round(float(np.max([r["peak_gpu_vram_mb"] for r in seed_res])), 2),
            "fidelity": fidelities[0] if fidelities else None,
        }
        print(f"  [PARITY {v_name}] {parity_out[v_name]}", flush=True)
    return parity_out


def main(argv: list[str] | None = None) -> int:
    configure_local_env()
    parser = argparse.ArgumentParser(description="Benchmark OpenVINO 2026 CPU/NPU compressors.")
    parser.add_argument("--tag", default="v2_base_int8")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--skip-closed-loop", action="store_true")
    args = parser.parse_args(argv)

    ov_info = probe_openvino_devices()
    if not ov_info.get("openvino_available"):
        raise RuntimeError(f"OpenVINO not installed: {ov_info}")

    micro_rows = run_micro_benchmarks(ov_info)
    parity = {} if args.skip_closed_loop else run_closed_loop_parity(tag=args.tag, n_episodes=args.episodes)

    payload = {
        "openvino_info": ov_info,
        "micro_benchmarks": micro_rows,
        "closed_loop_parity": parity,
        "provenance": capture_provenance(),
    }
    atomic_write_json(RES_OUT, payload)
    print(f"\nSaved OpenVINO benchmark results to {RES_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
