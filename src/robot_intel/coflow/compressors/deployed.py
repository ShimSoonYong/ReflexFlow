"""Deployed PyTorch CPU visual encoder wrapper and architecture factory."""

from __future__ import annotations

import contextlib
import copy
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from robot_intel.coflow.compressors.dense_repvit import DenseRepViTCPUEncoder, DenseResNet18CPUEncoder
from robot_intel.coflow.compressors.learned import (
    DWConvCPUEncoder,
    OmniRepDWCPUEncoder,
    PRISMRepDWCPUEncoder,
    RepDWCPUEncoder,
)
from robot_intel.coflow.compressors.training_free import (
    TrainingFreeDCTEncoder,
    TrainingFreeFrozenR18Encoder,
    TrainingFreeHaarEncoder,
)
from robot_intel.coflow.core.types import CPUCompressorConfig, LatentPacket, PackedLatentWire


def is_training_free_arch(arch: str) -> bool:
    """Return True if the specified architecture requires no gradient optimization."""
    return arch in ("tf_dct", "tf_haar", "tf_frozen_r18")


def build_raw_cpu_encoder(cfg: CPUCompressorConfig, pretrained_r18: bool = True) -> nn.Module:
    """Instantiate the raw PyTorch visual encoder module for `cfg.arch`."""
    if cfg.arch == "tf_dct":
        return TrainingFreeDCTEncoder(cfg)
    if cfg.arch == "tf_haar":
        return TrainingFreeHaarEncoder(cfg)
    if cfg.arch == "tf_frozen_r18":
        return TrainingFreeFrozenR18Encoder(cfg, pretrained=pretrained_r18)
    if cfg.arch == "dense_repvit":
        return DenseRepViTCPUEncoder(cfg, deploy=cfg.reparam_fused)
    if cfg.arch == "resnet18_dense":
        return DenseResNet18CPUEncoder(cfg, pretrained=pretrained_r18)
    if cfg.arch == "coflow_zip_v4":
        return OmniRepDWCPUEncoder(cfg, deploy=cfg.reparam_fused)
    if cfg.arch == "coflow_zip_v3":
        return PRISMRepDWCPUEncoder(cfg, deploy=cfg.reparam_fused)
    if cfg.arch == "coflow_zip_v2":
        return RepDWCPUEncoder(cfg, deploy=cfg.reparam_fused)
    if cfg.arch in (
        "naive_mse_ae",
        "coord_ae",
        "coflow_zip_nodec",
        "coflow_zip",
        "coflow_zip_kd",
        "coflow_zip_policy_kd",
    ):
        return DWConvCPUEncoder(cfg)
    raise ValueError(f"Unknown CPU compressor arch: {cfg.arch}")


class DeployedCPUEncoder(nn.Module):
    """Host-side PyTorch CPU visual encoder implementing the VisualEncoder protocol."""

    def __init__(
        self,
        encoder: nn.Module,
        cfg: CPUCompressorConfig,
        precision: str = "fp32",
    ) -> None:
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        self.cfg.cpu_precision = precision
        self.precision = precision
        self.encoder = encoder.to("cpu").eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        if precision == "int8":
            with contextlib.suppress(Exception):
                self.encoder = torch.ao.quantization.quantize_dynamic(
                    self.encoder, {nn.Linear}, dtype=torch.qint8
                )

    @torch.inference_mode()
    def encode(self, img_cpu: torch.Tensor, *, apply_transport_quant: bool = True) -> LatentPacket:
        x = img_cpu.to(device="cpu", dtype=torch.float32)
        if x.ndim == 4:
            x = x.contiguous(memory_format=torch.channels_last)
        if self.precision == "bf16":
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                pkt = self.encoder(x)
            pkt = LatentPacket(
                kp_xy=pkt.kp_xy.to(torch.float32),
                feat_tokens=pkt.feat_tokens.to(torch.float32),
                global_vec=pkt.global_vec.to(torch.float32),
            )
        else:
            pkt = self.encoder(x)
        if apply_transport_quant:
            pkt = pkt.quantize_roundtrip(self.cfg.latent_dtype)
        return pkt

    @torch.inference_mode()
    def encode_wire(self, img_cpu: torch.Tensor, *, pin_memory: bool = False) -> PackedLatentWire:
        pkt = self.encode(img_cpu, apply_transport_quant=False)
        wire = pkt.pack_wire(self.cfg.latent_dtype)
        if pin_memory:
            wire = wire.pin_memory()
        return wire

    @torch.inference_mode()
    def forward(self, img_cpu: torch.Tensor) -> LatentPacket:
        return self.encode(img_cpu, apply_transport_quant=True)

    def export_openvino(
        self,
        output_dir: str | Path,
        *,
        device: str = "CPU",
        precision: str = "int8",
        core_type: str = "PCORE_ONLY",
        num_threads: int = 6,
        calibration_images: Any = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Convert this encoder to OpenVINO IR with optional NNCF INT8 quantization."""
        from robot_intel.coflow.runtimes.openvino_common import OpenVINOExportConfig
        from robot_intel.coflow.runtimes.openvino_encoder import export_to_openvino_ir

        ov_cfg = OpenVINOExportConfig(
            device=device,
            precision=precision,
            core_type=core_type,
            num_threads=num_threads,
        )
        return export_to_openvino_ir(self, output_dir, ov_cfg, calibration_images=calibration_images)

    def save_pretrained(self, save_dir: str | Path) -> Path:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "compressor_config.json").write_text(json.dumps(self.cfg.to_dict(), indent=2), encoding="utf-8")
        torch.save(self.encoder.state_dict(), out / "cpu_encoder.pt")
        return out

    @classmethod
    def from_pretrained(cls, load_dir: str | Path, precision: str | None = None) -> DeployedCPUEncoder:
        src = Path(load_dir)
        cfg = CPUCompressorConfig.from_dict(json.loads((src / "compressor_config.json").read_text(encoding="utf-8")))
        prec = precision or cfg.cpu_precision
        enc = build_raw_cpu_encoder(cfg, pretrained_r18=False)
        sd = torch.load(src / "cpu_encoder.pt", map_location="cpu", weights_only=True)
        enc.load_state_dict(sd)
        return cls(enc, cfg, precision=prec)
