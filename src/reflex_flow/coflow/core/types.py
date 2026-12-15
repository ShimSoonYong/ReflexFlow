"""Core configuration dataclasses and data containers for CoFlow-Zip."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch


def recommended_cpu_threads(max_threads: int = 8) -> int:
    """Return a conservative physical-core thread count to avoid SMT contention."""
    logical = os.cpu_count() or 4
    physical_est = max(1, logical // 2)
    return max(1, min(max_threads, physical_est))


@dataclass
class CPUCompressorConfig:
    """Configuration for visual compressor architecture, bottleneck size, and wire precision."""

    arch: str = "coflow_zip"
    image_size: tuple[int, int] = (96, 96)
    state_dim: int = 2
    action_dim: int = 2
    num_kp: int = 48
    num_tokens: int = 8
    token_dim: int = 64
    global_dim: int = 64
    latent_dtype: str = "fp16"
    w_rec_l1: float = 1.0
    w_rec_mse: float = 0.0
    w_sobel_edge: float = 0.5
    w_inv_dyn: float = 1.0
    w_fwd_dyn: float = 0.5
    w_kd_r18: float = 0.0
    dec_hw: tuple[int, int] = (64, 64)
    inv_dyn_horizon: int = 4
    cpu_precision: str = "fp32"
    cpu_threads: int = 8
    reparam_fused: bool = False

    @property
    def flat_dim(self) -> int:
        return self.num_kp * 2 + self.num_tokens * self.token_dim + self.global_dim

    def raw_frame_bytes(self) -> int:
        return int(self.image_size[0] * self.image_size[1] * 3)

    def packet_bytes(self, dtype: str | None = None) -> int:
        dt = dtype or self.latent_dtype
        bpe = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1}[dt]
        overhead = 12 if dt == "int8" else 0
        return self.flat_dim * bpe + overhead

    def compression_ratio(self, dtype: str | None = None) -> float:
        return float(self.raw_frame_bytes()) / float(max(1, self.packet_bytes(dtype)))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["image_size"] = list(self.image_size)
        d["dec_hw"] = list(self.dec_hw)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CPUCompressorConfig:
        d = {k: v for k, v in dict(data).items() if k in cls.__dataclass_fields__}
        if "image_size" in d:
            d["image_size"] = tuple(d["image_size"])
        if "dec_hw" in d:
            d["dec_hw"] = tuple(d["dec_hw"])
        return cls(**d)


@dataclass
class CompressorAugConfig:
    """Photometric, sensor-noise, and spatial-shift augmentation parameters."""

    enabled: bool = True
    prob: float = 0.6
    gain_range: tuple[float, float] = (0.85, 1.15)
    bias_std: float = 0.03
    noise_std: float = 0.025
    max_shift_px: int = 2


@dataclass
class PackedLatentWire:
    """Compact wire representation transferred between host encoder and policy device."""

    dtype: str
    payload: torch.Tensor
    scale: torch.Tensor | None = None

    def wire_bytes(self) -> int:
        nbytes = int(self.payload.numel() * self.payload.element_size())
        if self.scale is not None:
            nbytes += int(self.scale.numel() * self.scale.element_size())
        return nbytes

    def pin_memory(self) -> PackedLatentWire:
        p = self.payload.pin_memory() if self.payload.device.type == "cpu" else self.payload
        s = (
            self.scale.pin_memory()
            if (self.scale is not None and self.scale.device.type == "cpu")
            else self.scale
        )
        return PackedLatentWire(dtype=self.dtype, payload=p, scale=s)

    def unpack_to_device(self, device: torch.device, *, non_blocking: bool = True) -> torch.Tensor:
        """Transfer packed payload to target device and dequantize to float32."""
        from reflex_flow.coflow.codecs.wire import dequantize_flat_int8

        p_dev = self.payload.to(device=device, non_blocking=non_blocking)
        if self.dtype == "int8":
            assert self.scale is not None
            s_dev = self.scale.to(device=device, non_blocking=non_blocking)
            return dequantize_flat_int8(p_dev, s_dev)
        return p_dev.to(torch.float32)


@dataclass
class LatentPacket:
    """Structured latent state composed of 2D keypoints, appearance tokens, and a global vector."""

    kp_xy: torch.Tensor
    feat_tokens: torch.Tensor
    global_vec: torch.Tensor

    def to_flat(self) -> torch.Tensor:
        b = self.global_vec.shape[0]
        return torch.cat(
            [
                self.kp_xy.reshape(b, -1),
                self.feat_tokens.reshape(b, -1),
                self.global_vec.reshape(b, -1),
            ],
            dim=-1,
        )

    def pack_wire(self, dtype: str = "fp16") -> PackedLatentWire:
        from reflex_flow.coflow.codecs.wire import pack_flat_wire

        return pack_flat_wire(self.to_flat(), dtype)

    @staticmethod
    def from_flat(flat: torch.Tensor, cfg: CPUCompressorConfig) -> LatentPacket:
        b = flat.shape[0]
        k2 = cfg.num_kp * 2
        md = cfg.num_tokens * cfg.token_dim
        kp = flat[:, :k2].reshape(b, cfg.num_kp, 2)
        tok = flat[:, k2 : k2 + md].reshape(b, cfg.num_tokens, cfg.token_dim)
        glob = flat[:, k2 + md : k2 + md + cfg.global_dim]
        return LatentPacket(kp_xy=kp, feat_tokens=tok, global_vec=glob)

    def quantize_roundtrip(self, dtype: str) -> LatentPacket:
        from reflex_flow.coflow.codecs.wire import quant_dequant_int8

        if dtype == "fp32":
            return self
        if dtype == "fp16":
            return LatentPacket(
                kp_xy=self.kp_xy.to(torch.float16).to(torch.float32),
                feat_tokens=self.feat_tokens.to(torch.float16).to(torch.float32),
                global_vec=self.global_vec.to(torch.float16).to(torch.float32),
            )
        if dtype == "int8":
            return LatentPacket(
                kp_xy=quant_dequant_int8(self.kp_xy),
                feat_tokens=quant_dequant_int8(self.feat_tokens),
                global_vec=quant_dequant_int8(self.global_vec),
            )
        raise ValueError(f"Unsupported latent dtype: {dtype}")


@dataclass
class MemmapImageDataset:
    """Disk-backed uint8 memmap or RAM tensor container for RGB demonstrations."""

    images: np.ndarray | torch.Tensor
    states: torch.Tensor
    actions: torch.Tensor
    episode_indices: torch.Tensor
    ep_starts: dict[int, int]
    ep_ends: dict[int, int]

    def get_images(self, indices: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(self.images, torch.Tensor):
            idx = indices if isinstance(indices, torch.Tensor) else torch.from_numpy(indices)
            return self.images[idx]
        idx_np = indices.numpy() if isinstance(indices, torch.Tensor) else np.asarray(indices)
        return torch.from_numpy(np.array(self.images[idx_np], copy=True))


@dataclass
class CompressedLatentDataset:
    """RAM-resident pre-encoded latent demonstration dataset."""

    latents_flat: torch.Tensor
    latents_scale: torch.Tensor | None
    states: torch.Tensor
    actions: torch.Tensor
    episode_indices: torch.Tensor
    ep_starts: dict[int, int]
    ep_ends: dict[int, int]
    compressor_cfg: CPUCompressorConfig
    encode_wall_seconds: float
    encode_fps: float
    compressed_ram_mb: float

    def fetch_latents(self, idx_t: torch.Tensor, device: torch.device) -> torch.Tensor:
        from reflex_flow.coflow.codecs.wire import dequantize_flat_int8

        if self.latents_scale is not None:
            q = self.latents_flat[idx_t].to(device=device, non_blocking=True)
            sc = self.latents_scale[idx_t].to(device=device, non_blocking=True)
            return dequantize_flat_int8(q, sc)
        return self.latents_flat[idx_t].to(device=device, dtype=torch.float32, non_blocking=True)
