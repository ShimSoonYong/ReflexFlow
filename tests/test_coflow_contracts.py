"""Interface contract tests verifying OOP Protocols and ABCs across all CoFlow implementations."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from robot_intel.coflow.codecs import IntraWireCodec, PredictiveDeltaWireCodec
from robot_intel.coflow.compressors import DeployedCPUEncoder, build_raw_cpu_encoder
from robot_intel.coflow.core import (
    ActionFlowPolicy,
    ControlRuntime,
    CPUCompressorConfig,
    PolicyTrainer,
    VisualEncoder,
    WireCodec,
)
from robot_intel.coflow.inference import CoFlowInferConfig
from robot_intel.coflow.policies import LatentCoFlowConfig, LatentCoFlowPolicy
from robot_intel.coflow.runtimes import (
    HeterogeneousCoFlowController,
    OpenVINOExportConfig,
    export_policy_to_openvino_ir,
    export_to_openvino_ir,
    is_openvino_available,
)
from robot_intel.coflow.trainers import (
    CompressorTrainer,
    JointCoFlowZipTrainer,
    LatentFlowTrainer,
    MeanFlowDistiller,
    ReflowDistiller,
)


@pytest.mark.parametrize("arch", ["tf_dct", "tf_haar", "coflow_zip", "coflow_zip_v2", "coflow_zip_v3", "coflow_zip_v4"])
def test_visual_encoder_protocol_contract(arch: str) -> None:
    cfg = CPUCompressorConfig(arch=arch, image_size=(96, 96), latent_dtype="int8")
    raw = build_raw_cpu_encoder(cfg, pretrained_r18=False)
    enc = DeployedCPUEncoder(raw, cfg, precision="fp32")

    assert isinstance(enc, VisualEncoder)
    img = torch.rand(1, 3, 96, 96)
    pkt = enc.encode(img, apply_transport_quant=True)
    assert pkt.to_flat().shape == (1, cfg.flat_dim)
    wire = enc.encode_wire(img, pin_memory=False)
    assert wire.wire_bytes() > 0
    unpacked = wire.unpack_to_device(torch.device("cpu"), non_blocking=False)
    assert unpacked.shape == (1, cfg.flat_dim)


@pytest.mark.parametrize(
    "codec",
    [
        IntraWireCodec(dtype="int8"),
        PredictiveDeltaWireCodec(flat_dim=672, gop_size=4, p_dtype="int4"),
    ],
)
def test_wire_codec_protocol_contract(codec: WireCodec) -> None:
    assert isinstance(codec, WireCodec)
    codec.reset()
    codec.clear_telemetry()
    dev = torch.device("cpu")
    z0 = torch.randn(1, 672)
    z1 = z0 + 0.02 * torch.randn(1, 672)

    w0 = codec.encode_latent(z0)
    d0 = codec.decode_wire_to_device(w0, dev, non_blocking=False)
    assert d0.shape == (1, 672)
    assert float((d0 - z0).abs().mean().item()) < 0.05

    w1 = codec.encode_latent(z1)
    d1 = codec.decode_wire_to_device(w1, dev, non_blocking=False)
    assert d1.shape == (1, 672)
    assert float((d1 - z1).abs().mean().item()) < 0.05

    st = codec.stats()
    assert st["mean_wire_bytes"] > 0


def test_action_flow_policy_and_runtime_contracts(tmp_path: Path) -> None:
    comp_cfg = CPUCompressorConfig(arch="coflow_zip_v4", image_size=(96, 96), latent_dtype="int8")
    enc = DeployedCPUEncoder(build_raw_cpu_encoder(comp_cfg, pretrained_r18=False), comp_cfg)

    pol_cfg = LatentCoFlowConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        n_obs_steps=4,
        horizon=16,
        n_action_steps=4,
        kp_groups=8,
        use_accel_tokens=True,
        use_meanflow=True,
    )
    pol = LatentCoFlowPolicy(pol_cfg).eval()
    assert isinstance(pol, ActionFlowPolicy)

    lat = torch.randn(1, 4, pol_cfg.flat_latent_dim)
    st = torch.randn(1, 4, pol_cfg.state_dim)
    cands = pol.sample_candidates(lat, st, num_candidates=4, num_steps=1, solver="euler")
    assert cands.shape == (4, 16, 2)
    norm = pol.normalize_action(cands)
    roundtrip = pol.unnormalize_action(norm)
    assert torch.isfinite(roundtrip).all()

    icfg = CoFlowInferConfig(num_candidates=4, h_nom=4, h_min=4, h_max=4, adaptive_horizon=False, num_steps=1, solver="euler")
    ctrl = HeterogeneousCoFlowController(enc, pol, icfg, mode="sync_cpu_gpu", cpu_threads=2)
    assert isinstance(ctrl, ControlRuntime)
    try:
        ctrl.reset()
        ctrl.clear_telemetry()
        act = ctrl.select_action(torch.rand(1, 3, 96, 96), torch.zeros(1, 2))
        assert act.shape == (1, 2)
        tel = ctrl.telemetry_summary()
        assert tel["control_hz"] > 0.0
    finally:
        ctrl.close()

    if is_openvino_available():
        ov_enc, _ = export_to_openvino_ir(
            enc,
            tmp_path / "ov_enc",
            OpenVINOExportConfig(device="CPU", precision="fp32", num_threads=2, cache_dir=str(tmp_path / "cache")),
        )
        ov_pol, _ = export_policy_to_openvino_ir(
            pol,
            tmp_path / "ov_pol",
            OpenVINOExportConfig(
                device="CPU", precision="fp32", num_threads=2, protect_keypoint_head=False, cache_dir=str(tmp_path / "cache")
            ),
            num_candidates=4,
        )
        assert isinstance(ov_enc, VisualEncoder)
        assert isinstance(ov_pol, ActionFlowPolicy)


def test_trainer_classes_inherit_policy_trainer_abc() -> None:
    for cls in (CompressorTrainer, LatentFlowTrainer, ReflowDistiller, MeanFlowDistiller, JointCoFlowZipTrainer):
        assert issubclass(cls, PolicyTrainer)
