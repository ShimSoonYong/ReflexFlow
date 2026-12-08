"""Unit and integration tests for OpenVINO 2026 + NNCF CPU compressor optimization."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from robot_intel.coflow.async_runtime import HeterogeneousCoFlowController
from robot_intel.coflow.cpu_compressor import (
    CPUCompressorConfig,
    DeployedCPUEncoder,
    RepDWCPUEncoder,
)
from robot_intel.coflow.inference import CoFlowInferConfig
from robot_intel.coflow.latent_policy import LatentCoFlowConfig, LatentCoFlowPolicy
from robot_intel.coflow.openvino_compressor import (
    OpenVINOCPUEncoder,
    OpenVINOExportConfig,
    export_to_openvino_ir,
    is_openvino_available,
    probe_openvino_devices,
)

pytestmark = pytest.mark.skipif(not is_openvino_available(), reason="openvino extra not installed")


def test_probe_openvino_devices_finds_cpu() -> None:
    info = probe_openvino_devices()
    assert info["openvino_available"] is True
    assert "CPU" in info["devices"]


def test_openvino_export_fp32_and_nncf_int8_fidelity_and_async_runtime(tmp_path: Path) -> None:
    torch.manual_seed(0)
    ccfg = CPUCompressorConfig(
        arch="coflow_zip_v2",
        image_size=(96, 96),
        num_kp=16,
        num_tokens=4,
        token_dim=32,
        global_dim=32,
        latent_dtype="int8",
    )
    raw = RepDWCPUEncoder(ccfg, deploy=False).eval()
    raw.fuse_reparam()
    ccfg.reparam_fused = True
    dep = DeployedCPUEncoder(raw, ccfg, precision="fp32")

    # 1. FP32 OpenVINO IR must match PyTorch FP32 tightly
    ov_fp32, meta_fp32 = export_to_openvino_ir(
        dep,
        tmp_path / "ov_fp32",
        OpenVINOExportConfig(device="CPU", precision="fp32", core_type="PCORE_ONLY", num_threads=4),
    )
    assert meta_fp32["cosine_sim_vs_pt"] > 0.9999
    assert meta_fp32["max_abs_err_vs_pt"] < 1e-3

    # 2. NNCF Static INT8 with keypoint-head protection must preserve high cosine fidelity
    cal_imgs = [torch.rand(1, 3, 96, 96) for _ in range(16)]
    ov_int8, meta_int8 = export_to_openvino_ir(
        dep,
        tmp_path / "ov_int8",
        OpenVINOExportConfig(
            device="CPU",
            precision="int8",
            core_type="PCORE_ONLY",
            num_threads=4,
            calibration_samples=16,
            protect_keypoint_head=True,
        ),
        calibration_images=cal_imgs,
    )
    assert meta_int8["cosine_sim_vs_pt"] > 0.95
    assert meta_int8["kp_mae_vs_pt"] < 0.05

    # Reload from disk and verify drop-in compatibility with HeterogeneousCoFlowController (sync + native C++ async)
    reloaded = OpenVINOCPUEncoder.from_pretrained(tmp_path / "ov_int8")
    lcfg = LatentCoFlowConfig(
        num_kp=16,
        num_tokens=4,
        token_dim=32,
        global_dim=32,
        state_dim=2,
        action_dim=2,
        n_obs_steps=2,
        horizon=16,
        n_action_steps=8,
        d_model=64,
        n_heads=4,
        n_layers=2,
        action_min=[0.0, 0.0],
        action_max=[512.0, 512.0],
    )
    pol = LatentCoFlowPolicy(lcfg).eval()
    icfg = CoFlowInferConfig(
        num_candidates=4, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False, dispersion_adaptive=True, num_steps=1, solver="euler"
    )
    img = torch.rand(1, 3, 96, 96)
    st = torch.tensor([[256.0, 256.0]])

    ctrl = HeterogeneousCoFlowController(reloaded, pol, icfg, mode="async_pipelined", lazy_encode=True)
    assert ctrl._use_native_ov_async is True
    try:
        ctrl.submit_async_frame(img)
        for _ in range(10):
            act = ctrl.select_action(img, st)
            assert act.shape == (1, 2)
        tel = ctrl.telemetry_summary()
        assert tel["wire_bytes_per_frame"] == reloaded.encode_wire(img).wire_bytes()
    finally:
        ctrl.close()
