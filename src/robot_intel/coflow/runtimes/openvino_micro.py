"""Multi-resolution zero-copy OpenVINO 2026 micro-benchmark for DenseRepViT."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from robot_intel.coflow.compressors.dense_repvit import DenseRepViTCPUEncoder
from robot_intel.coflow.compressors.deployed import DeployedCPUEncoder
from robot_intel.coflow.core.types import CPUCompressorConfig
from robot_intel.coflow.runtimes.openvino_common import probe_openvino_devices
from robot_intel.coflow.runtimes.openvino_encoder import OpenVINOExportConfig, export_to_openvino_ir
from robot_intel.provenance import capture_provenance


def _time_fn(fn, n_warmup: int = 15, n_iters: int = 80) -> dict[str, float]:
    for _ in range(n_warmup):
        fn()
    lat: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        fn()
        lat.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(lat, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "hz": round(float(1000.0 / max(1e-6, float(np.mean(arr)))), 1),
    }


def run_openvino_micro_benchmark(*, out_path: Path | None = None) -> dict[str, Any]:
    """Benchmark fused DenseRepViT across 96x96, 240x320, and 480x640 on CPU/NPU/iGPU."""
    torch.set_num_threads(8)
    dev_info = probe_openvino_devices()
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for hw, grid_side in [((96, 96), 6), ((240, 320), 8), ((480, 640), 8)]:
            cfg = CPUCompressorConfig(
                arch="dense_repvit",
                image_size=hw,
                num_kp=48,
                num_tokens=grid_side * grid_side,
                token_dim=48,
                global_dim=64,
                latent_dtype="int8",
            )
            raw = DenseRepViTCPUEncoder(cfg, deploy=False).eval()
            x = torch.rand(1, 3, hw[0], hw[1])
            with torch.no_grad():
                ref_before = raw(x).to_flat()
            raw.fuse_reparam()
            with torch.no_grad():
                ref_after = raw(x).to_flat()
            fuse_diff = float((ref_before - ref_after).abs().max().item())
            dep = DeployedCPUEncoder(raw, cfg, precision="fp32")
            n_params = sum(p.numel() for p in raw.parameters())

            pt_stats = _time_fn(lambda dep=dep, x=x: dep.encode(x, apply_transport_quant=False))
            pt_ms = pt_stats["mean_ms"]
            rows.append(
                {
                    "hw": list(hw),
                    "backend": "pytorch_fused_fp32",
                    "params": n_params,
                    "fusion_max_diff": round(fuse_diff, 7),
                    "speedup_vs_pt": 1.0,
                    "cosine_sim_vs_pt": 1.0,
                    "kp_mae_vs_pt": 0.0,
                    **pt_stats,
                }
            )

            calib = [torch.rand(1, 3, hw[0], hw[1]) for _ in range(16)]
            targets = [
                ("ov_cpu_fp32_pcore", OpenVINOExportConfig(device="CPU", precision="fp32", core_type="PCORE_ONLY")),
                ("ov_cpu_bf16_pcore", OpenVINOExportConfig(device="CPU", precision="bf16", core_type="PCORE_ONLY")),
                ("ov_cpu_int8_sq_pcore", OpenVINOExportConfig(device="CPU", precision="int8", core_type="PCORE_ONLY")),
                ("ov_npu_int8_sq", OpenVINOExportConfig(device="NPU", precision="int8", core_type="ANY_CORE")),
                ("ov_igpu_int8_sq", OpenVINOExportConfig(device="GPU.0", precision="int8", core_type="ANY_CORE")),
            ]
            for name, exp_cfg in targets:
                try:
                    ov_enc, _ = export_to_openvino_ir(
                        dep,
                        tmp_dir / f"{hw[0]}p_{name}",
                        exp_cfg,
                        calibration_images=calib if exp_cfg.precision == "int8" else None,
                    )
                    out_ov = ov_enc.encode(x, apply_transport_quant=False).to_flat()
                    cos = float(F.cosine_similarity(ref_after, out_ov, dim=-1).mean().item())
                    kp_mae = float((ref_after[:, :96] - out_ov[:, :96]).abs().mean().item())
                    st = _time_fn(lambda ov_enc=ov_enc, x=x: ov_enc.encode(x, apply_transport_quant=False))
                    rows.append(
                        {
                            "hw": list(hw),
                            "backend": name,
                            "params": n_params,
                            "speedup_vs_pt": round(pt_ms / max(1e-6, st["mean_ms"]), 2),
                            "cosine_sim_vs_pt": round(cos, 6),
                            "kp_mae_vs_pt": round(kp_mae, 6),
                            **st,
                        }
                    )
                except Exception as exc:
                    rows.append({"hw": list(hw), "backend": name, "error": str(exc)[:180]})

    payload = {"devices": dev_info, "rows": rows, "provenance": capture_provenance()}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
