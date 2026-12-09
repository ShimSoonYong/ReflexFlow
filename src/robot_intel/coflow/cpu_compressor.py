"""Asymmetric CPU Encoder-Decoder & Training-Free Visual Compressors for CoFlow-Zip.

Provides a unified, hardware-efficient taxonomy of CPU-side visual compressors that shrink
raw RGB frames (up to 480x640 = 921.6 KB) into compact structured latent packets
(~256 B to 4.6 KB; 200x-3600x compression) so the GPU policy holds ZERO vision weights or
high-resolution CNN activations in VRAM.

Implemented Compressor Families:
  A. Training-Free Analytical / Spectral Compressors (0 learned parameters, <2 ms CPU):
     1. `tf_dct`: 2D orthonormal DCT-II low-frequency spectrum + analytical RGB/Sobel
        spatial center-of-mass keypoints.
     2. `tf_haar`: 3-level 2D Haar Wavelet edge-energy spatial moments + subband tokens.
     3. `tf_frozen_r18`: Frozen local ImageNet ResNet-18 on CPU with salience-guided
        spatial keypoint readout + cosine token merging + CPU SVD/PCA linear compression.
  B. Learned Asymmetric CPU Encoder-Decoder Compressors (Decoder & Aux Heads DISCARDED at runtime):
     4. `naive_mse_ae`: DWConv encoder + flat bottleneck + pixel L2 MSE decoder (ablation).
     5. `coord_ae`: DWConv + Multi-scale SpatialSoftmax + Attended Appearance Tokens +
        L1/Sobel-Edge decoder (no dynamics).
     6. `coflow_zip_nodec`: Dynamics-only bottleneck (InvDyn + FwdDyn, no decoder ablation).
     7. `coflow_zip`: Full Proposed (CoordAE + L1/Sobel Decoder + InvDyn + FwdDyn).
     8. `coflow_zip_kd`: Full Proposed + offline local ResNet-18 feature distillation into
        the lightweight (~5.8 ms @ 480p / ~1.4 ms @ 96p) CPU DWConv encoder.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from robot_intel.coflow.model import SpatialSoftmax2D
from robot_intel.coflow.train import load_ram_dataset
from robot_intel.env_paths import local_dataset_root, project_root


# ---------------------------------------------------------------------------
# Configuration & Structured Latent Packet Codec
# ---------------------------------------------------------------------------
@dataclass
class CPUCompressorConfig:
    arch: str = "coflow_zip"
    # Supported: "tf_dct", "tf_haar", "tf_frozen_r18",
    #            "naive_mse_ae", "coord_ae", "coflow_zip_nodec",
    #            "coflow_zip", "coflow_zip_kd", "coflow_zip_v2"
    image_size: tuple[int, int] = (96, 96)
    state_dim: int = 2
    action_dim: int = 2
    # Compact structured bottleneck dimensions
    # Default: 48*2 + 8*64 + 64 = 672 floats -> 1,344 B (fp16) / 684 B (int8)
    num_kp: int = 48
    num_tokens: int = 8
    token_dim: int = 64
    global_dim: int = 64
    # Transport precision for PCIe / latent cache ("fp32", "fp16", "int8")
    latent_dtype: str = "fp16"
    # Stage-A Asymmetric Pretraining loss weights (unused for training-free & discarded at runtime)
    w_rec_l1: float = 1.0
    w_rec_mse: float = 0.0
    w_sobel_edge: float = 0.5
    w_inv_dyn: float = 1.0
    w_fwd_dyn: float = 0.5
    w_kd_r18: float = 0.0
    # Decoder target resolution (lightweight spatial anchor, discarded at runtime)
    dec_hw: tuple[int, int] = (64, 64)
    # Inverse dynamics action horizon delta
    inv_dyn_horizon: int = 4
    # CPU runtime execution precision ("fp32", "bf16", "int8")
    cpu_precision: str = "fp32"
    cpu_threads: int = 8
    # Structural reparameterization deployment flag for `coflow_zip_v2`
    reparam_fused: bool = False

    @property
    def flat_dim(self) -> int:
        return self.num_kp * 2 + self.num_tokens * self.token_dim + self.global_dim

    def raw_frame_bytes(self) -> int:
        return int(self.image_size[0] * self.image_size[1] * 3)

    def packet_bytes(self, dtype: str | None = None) -> int:
        dt = dtype or self.latent_dtype
        bpe = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1}[dt]
        # int8 adds 6 float16 scale/min metadata scalars (12 bytes overhead)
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
        d = dict(data)
        d["image_size"] = tuple(d["image_size"])
        d["dec_hw"] = tuple(d["dec_hw"])
        return cls(**d)


def recommended_cpu_threads(max_threads: int = 8) -> int:
    """Cap OpenMP thread count to avoid SMT/hyperthread contention cliffs on laptop CPUs."""
    logical = os.cpu_count() or 4
    physical_est = max(1, logical // 2)
    return max(1, min(max_threads, physical_est))


@dataclass
class CompressorAugConfig:
    """Photometric, sensor-noise, and spatial-jitter augmentations for Stage-A robustness."""

    enabled: bool = True
    prob: float = 0.6
    gain_range: tuple[float, float] = (0.85, 1.15)
    bias_std: float = 0.03
    noise_std: float = 0.025
    max_shift_px: int = 2


def apply_stage_a_augmentation(
    img_t: torch.Tensor,
    img_next: torch.Tensor,
    aug: CompressorAugConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply DrQ-v2 replicate-padded coherent random shift + photometric/sensor noise."""
    if not aug.enabled or aug.prob <= 0.0:
        return img_t, img_next
    b, _, h, w = img_t.shape
    dev = img_t.device
    mask = (torch.rand((b, 1, 1, 1), device=dev) < aug.prob).to(img_t.dtype)

    pad = int(aug.max_shift_px)
    if pad > 0 and h > 2 * pad and w > 2 * pad:
        padded_t = F.pad(img_t, (pad, pad, pad, pad), mode="replicate")
        padded_n = F.pad(img_next, (pad, pad, pad, pad), mode="replicate")
        dy = int(torch.randint(0, 2 * pad + 1, (1,)).item())
        dx = int(torch.randint(0, 2 * pad + 1, (1,)).item())
        shifted_t = padded_t[:, :, dy : dy + h, dx : dx + w]
        shifted_n = padded_n[:, :, dy : dy + h, dx : dx + w]
        img_t = mask * shifted_t + (1.0 - mask) * img_t
        img_next = mask * shifted_n + (1.0 - mask) * img_next

    lo, hi = aug.gain_range
    gain = torch.empty((b, 1, 1, 1), device=dev, dtype=img_t.dtype).uniform_(lo, hi)
    bias = torch.randn((b, 1, 1, 1), device=dev, dtype=img_t.dtype) * aug.bias_std
    noise = torch.randn_like(img_t) * aug.noise_std
    aug_t = (img_t * gain + bias + noise).clamp(0.0, 1.0)
    img_t = mask * aug_t + (1.0 - mask) * img_t
    return img_t, img_next


def apply_temporal_drq_augmentation(
    imgs: torch.Tensor,
    aug: CompressorAugConfig,
) -> torch.Tensor:
    """DrQ-v2 temporally-consistent replicate-padded random shift + photometric/sensor jitter.

    Args:
        imgs: (B, T_obs, 3, H, W) float tensor in [0, 1].
    Returns:
        Augmented (B, T_obs, 3, H, W) float tensor in [0, 1] with identical spatial crop
        across all T_obs frames per batch element (preserving keypoint velocity Delta p_t).
    """
    if not aug.enabled or aug.prob <= 0.0:
        return imgs
    b, t_obs, c, h, w = imgs.shape
    dev = imgs.device
    dt = imgs.dtype
    mask = (torch.rand((b, 1, 1, 1, 1), device=dev) < aug.prob).to(dt)

    pad = int(aug.max_shift_px)
    if pad > 0 and h > 2 * pad and w > 2 * pad:
        flat = imgs.reshape(b * t_obs, c, h, w)
        padded = F.pad(flat, (pad, pad, pad, pad), mode="replicate").reshape(
            b, t_obs, c, h + 2 * pad, w + 2 * pad
        )
        # Per-sample coherent shift across T_obs using grid_sample (fast & fully vectorized on GPU)
        shift_y = torch.randint(-pad, pad + 1, (b,), device=dev, dtype=torch.float32)
        shift_x = torch.randint(-pad, pad + 1, (b,), device=dev, dtype=torch.float32)
        ys = torch.linspace(-1.0, 1.0, h + 2 * pad, device=dev)[pad : pad + h]
        xs = torch.linspace(-1.0, 1.0, w + 2 * pad, device=dev)[pad : pad + w]
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        step_y = 2.0 / float(h + 2 * pad - 1)
        step_x = 2.0 / float(w + 2 * pad - 1)
        grid = torch.stack(
            [
                gx.unsqueeze(0) + shift_x.view(b, 1, 1) * step_x,
                gy.unsqueeze(0) + shift_y.view(b, 1, 1) * step_y,
            ],
            dim=-1,
        )  # (B, H, W, 2)
        grid_rep = grid.unsqueeze(1).expand(b, t_obs, h, w, 2).reshape(b * t_obs, h, w, 2)
        cropped = F.grid_sample(
            padded.reshape(b * t_obs, c, h + 2 * pad, w + 2 * pad).to(torch.float32),
            grid_rep,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).to(dt).reshape(b, t_obs, c, h, w)
        imgs = mask * cropped + (1.0 - mask) * imgs

    # Coherent photometric gain/bias across T_obs + independent per-frame sensor noise
    lo, hi = aug.gain_range
    gain = torch.empty((b, 1, 1, 1, 1), device=dev, dtype=dt).uniform_(lo, hi)
    bias = torch.randn((b, 1, 1, 1, 1), device=dev, dtype=dt) * aug.bias_std
    noise = torch.randn_like(imgs) * aug.noise_std
    aug_imgs = (imgs * gain + bias + noise).clamp(0.0, 1.0)
    return mask * aug_imgs + (1.0 - mask) * imgs


def ste_quantize_wire(flat: torch.Tensor, dtype: str) -> torch.Tensor:
    """Quantization-Aware Straight-Through Estimator (QAT-STE) for wire precision ('fp32','fp16','int8')."""
    if dtype == "fp32":
        return flat
    if dtype == "fp16":
        q = flat.to(torch.float16).to(flat.dtype)
        return flat + (q - flat).detach()
    if dtype == "int8":
        q_i8, sc = quantize_flat_int8(flat)
        dq = dequantize_flat_int8(q_i8, sc).to(flat.dtype)
        return flat + (dq - flat).detach()
    if dtype == "int4":
        p_u8, sc = quantize_flat_int4(flat)
        dq = dequantize_flat_int4(p_u8, sc, flat.shape[-1]).to(flat.dtype)
        return flat + (dq - flat).detach()
    raise ValueError(f"Unsupported wire dtype for STE: {dtype}")


def quantize_flat_int4(flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack flat float latent (..., D) into symmetric signed int4 [-7, 7] nibbles (uint8, D//2) + fp16 scale."""
    orig = flat.shape
    dim = orig[-1]
    xf = flat.reshape(-1, dim).to(torch.float32)
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
    q = torch.round(xf / scale).clamp(-7, 7).to(torch.int16) + 8  # map [-7, 7] -> [1, 15] in 4 bits
    if dim % 2 == 1:
        q = F.pad(q, (0, 1), value=8)
    lo = q[:, 0::2].to(torch.uint8)
    hi = q[:, 1::2].to(torch.uint8)
    packed = (lo | (hi << 4)).contiguous()
    return packed.reshape(orig[:-1] + (packed.shape[-1],)), scale.to(torch.float16).reshape(orig[:-1] + (1,))


def dequantize_flat_int4(packed: torch.Tensor, scale: torch.Tensor, dim: int) -> torch.Tensor:
    """Unpack symmetric signed int4 nibbles back to float32 tensor of last dimension `dim`."""
    orig = packed.shape
    pk = packed.reshape(-1, orig[-1])
    lo = (pk & 0x0F).to(torch.float32) - 8.0
    hi = ((pk >> 4) & 0x0F).to(torch.float32) - 8.0
    out = torch.empty((pk.shape[0], pk.shape[1] * 2), device=pk.device, dtype=torch.float32)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    out = out[:, :dim]
    sc = scale.reshape(-1, 1).to(torch.float32)
    return (out * sc).reshape(orig[:-1] + (dim,))


class PredictiveDeltaWireCodec:
    """Video-codec-inspired I/P-frame temporal-delta visual latent codec (DeltaCodec-Zip).

    - I-frame (every `gop_size` frames or on large scene shift): full `int8` packet (674 B for d=672).
    - P-frame (intervening steps): nibble-packed `int4` temporal residual dz = z_t - z_hat_{t-1}
      with its own micro-scale s_delta = ||dz||_inf / 7 (338 B for d=672 -> 50% bandwidth cut,
      higher fine-motion precision when lag-1 correlation rho > 0.90).
    - Skip-frame (optional when ||I_t - I_{t-1}||_1 < static_skip_l1): 2 B heartbeat, 0 CNN compute.
    """

    def __init__(
        self,
        *,
        flat_dim: int = 672,
        gop_size: int = 8,
        i_dtype: str = "int8",
        p_dtype: str = "int4",
        refresh_linf: float = 3.0,
        static_skip_l1: float = 0.0,
    ) -> None:
        self.flat_dim = flat_dim
        self.gop_size = max(1, int(gop_size))
        self.i_dtype = i_dtype
        self.p_dtype = p_dtype
        self.refresh_linf = float(refresh_linf)
        self.static_skip_l1 = float(static_skip_l1)

        self._enc_ref: torch.Tensor | None = None
        self._dec_ref: torch.Tensor | None = None
        self._last_img: torch.Tensor | None = None
        self._gop_step: int = 0

        # Telemetry
        self.i_frames: int = 0
        self.p_frames: int = 0
        self.skip_frames: int = 0
        self.total_wire_bytes: int = 0
        self.corr_samples: list[float] = []
        self.var_z_samples: list[float] = []
        self.var_dz_samples: list[float] = []

    def reset(self) -> None:
        self._enc_ref = None
        self._dec_ref = None
        self._last_img = None
        self._gop_step = 0

    def clear_telemetry(self) -> None:
        self.i_frames = 0
        self.p_frames = 0
        self.skip_frames = 0
        self.total_wire_bytes = 0
        self.corr_samples.clear()
        self.var_z_samples.clear()
        self.var_dz_samples.clear()

    def can_static_skip(self, img_cpu: torch.Tensor) -> bool:
        if self.static_skip_l1 <= 0.0 or self._enc_ref is None or self._last_img is None:
            return False
        if self._gop_step >= self.gop_size:
            return False
        diff = float((img_cpu.to(torch.float32) - self._last_img).abs().mean().item())
        return diff < self.static_skip_l1

    def make_skip_wire(self, *, pin_memory: bool = False) -> PackedLatentWire:
        self.skip_frames += 1
        self._gop_step += 1
        w = PackedLatentWire(dtype="delta_skip", payload=torch.zeros((1, 2), dtype=torch.uint8))
        self.total_wire_bytes += w.wire_bytes()
        return w.pin_memory() if pin_memory else w

    def encode_latent(
        self,
        flat_z: torch.Tensor,
        *,
        img_cpu: torch.Tensor | None = None,
        pin_memory: bool = False,
    ) -> PackedLatentWire:
        z = flat_z.detach().to(device="cpu", dtype=torch.float32)
        if img_cpu is not None:
            self._last_img = img_cpu.detach().to(device="cpu", dtype=torch.float32).clone()

        # Track empirical lag-1 correlation & variance reduction for formal SNR validation
        if self._enc_ref is not None:
            z0 = self._enc_ref.reshape(-1)
            z1 = z.reshape(-1)
            dz = z1 - z0
            v0 = float(z1.var().item())
            vd = float(dz.var().item())
            if v0 > 1e-8:
                self.var_z_samples.append(v0)
                self.var_dz_samples.append(vd)
                zc0 = z0 - z0.mean()
                zc1 = z1 - z1.mean()
                denom = float(zc0.norm().item() * zc1.norm().item())
                if denom > 1e-8:
                    self.corr_samples.append(float(torch.dot(zc0, zc1).item() / denom))

        need_i = (
            self._enc_ref is None
            or self._gop_step >= self.gop_size
            or float((z - self._enc_ref).abs().max().item()) > self.refresh_linf
        )
        if need_i:
            q_i8, sc = quantize_flat_int8(z)
            self._enc_ref = dequantize_flat_int8(q_i8, sc)
            self._gop_step = 1
            self.i_frames += 1
            wire = PackedLatentWire(dtype="delta_i8", payload=q_i8.contiguous(), scale=sc.contiguous())
        else:
            assert self._enc_ref is not None
            residual = z - self._enc_ref
            if self.p_dtype == "int4":
                q_p4, sc = quantize_flat_int4(residual)
                dq_res = dequantize_flat_int4(q_p4, sc, self.flat_dim)
                wire = PackedLatentWire(dtype="delta_p4", payload=q_p4.contiguous(), scale=sc.contiguous())
            else:
                q_p8, sc = quantize_flat_int8(residual)
                dq_res = dequantize_flat_int8(q_p8, sc)
                wire = PackedLatentWire(dtype="delta_p8", payload=q_p8.contiguous(), scale=sc.contiguous())
            self._enc_ref = self._enc_ref + dq_res
            self._gop_step += 1
            self.p_frames += 1

        self.total_wire_bytes += wire.wire_bytes()
        return wire.pin_memory() if pin_memory else wire

    def decode_wire_to_device(
        self, wire: PackedLatentWire, device: torch.device, *, non_blocking: bool = True
    ) -> torch.Tensor:
        """Reconstruct latent tensor on target device from an I-frame, P-frame, or skip wire."""
        if wire.dtype == "delta_skip":
            assert self._dec_ref is not None
            return self._dec_ref
        if wire.dtype == "delta_i8":
            assert wire.scale is not None
            p_dev = wire.payload.to(device=device, non_blocking=non_blocking)
            s_dev = wire.scale.to(device=device, non_blocking=non_blocking)
            self._dec_ref = dequantize_flat_int8(p_dev, s_dev)
            return self._dec_ref
        if wire.dtype == "delta_p4":
            assert wire.scale is not None and self._dec_ref is not None
            p_dev = wire.payload.to(device=device, non_blocking=non_blocking)
            s_dev = wire.scale.to(device=device, non_blocking=non_blocking)
            self._dec_ref = self._dec_ref + dequantize_flat_int4(p_dev, s_dev, self.flat_dim)
            return self._dec_ref
        if wire.dtype == "delta_p8":
            assert wire.scale is not None and self._dec_ref is not None
            p_dev = wire.payload.to(device=device, non_blocking=non_blocking)
            s_dev = wire.scale.to(device=device, non_blocking=non_blocking)
            self._dec_ref = self._dec_ref + dequantize_flat_int8(p_dev, s_dev)
            return self._dec_ref
        # Fallback for standard intra wires
        out = wire.unpack_to_device(device, non_blocking=non_blocking)
        self._dec_ref = out
        return out

    def stats(self) -> dict[str, Any]:
        total = max(1, self.i_frames + self.p_frames + self.skip_frames)
        mean_rho = float(np.mean(self.corr_samples)) if self.corr_samples else 0.0
        mean_vz = float(np.mean(self.var_z_samples)) if self.var_z_samples else 0.0
        mean_vd = float(np.mean(self.var_dz_samples)) if self.var_dz_samples else 0.0
        snr_gain_db = (
            float(10.0 * math.log10(max(1e-9, mean_vz / max(1e-9, mean_vd)))) if mean_vz > 0 and mean_vd > 0 else 0.0
        )
        return {
            "i_frames": self.i_frames,
            "p_frames": self.p_frames,
            "skip_frames": self.skip_frames,
            "mean_wire_bytes": round(self.total_wire_bytes / total, 1),
            "lag1_corr_rho": round(mean_rho, 4),
            "residual_var_ratio": round(mean_vd / max(1e-9, mean_vz), 5) if mean_vz > 0 else 0.0,
            "theoretical_snr_gain_db": round(snr_gain_db, 2),
        }


@dataclass
class PackedLatentWire:
    """Genuine compact wire payload for CPU -> GPU PCIe transfer (zero fp32 bloat)."""

    dtype: str  # "fp32" | "fp16" | "int8"
    payload: torch.Tensor  # (B, flat_dim) float32 | float16 | int8
    scale: torch.Tensor | None = None  # (B, 1) float16 when dtype == "int8"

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
        """Transfer packed wire tensor(s) to target device and dequantize on-device to float32."""
        p_dev = self.payload.to(device=device, non_blocking=non_blocking)
        if self.dtype == "int8":
            assert self.scale is not None
            s_dev = self.scale.to(device=device, non_blocking=non_blocking)
            return dequantize_flat_int8(p_dev, s_dev)
        return p_dev.to(torch.float32)


def pack_flat_wire(flat: torch.Tensor, dtype: str) -> PackedLatentWire:
    """Pack flat CPU latent (B, D) into genuine wire representation ('fp32', 'fp16', 'int8')."""
    if dtype == "fp32":
        return PackedLatentWire(dtype="fp32", payload=flat.to(torch.float32).contiguous())
    if dtype == "fp16":
        return PackedLatentWire(dtype="fp16", payload=flat.to(torch.float16).contiguous())
    if dtype == "int8":
        q, sc = quantize_flat_int8(flat)
        return PackedLatentWire(dtype="int8", payload=q.contiguous(), scale=sc.contiguous())
    raise ValueError(f"Unsupported wire dtype: {dtype}")


def unpack_wire_sequence_to_device(
    wires: list[PackedLatentWire],
    device: torch.device,
    *,
    non_blocking: bool = True,
) -> torch.Tensor:
    """Batch-transfer a sequence of packed wires along dim=1 and dequantize on GPU in one transfer."""
    dtype = wires[0].dtype
    stacked_p = torch.stack([w.payload for w in wires], dim=1)
    p_dev = stacked_p.to(device=device, non_blocking=non_blocking)
    if dtype == "int8":
        stacked_s = torch.stack([w.scale for w in wires if w.scale is not None], dim=1)
        s_dev = stacked_s.to(device=device, non_blocking=non_blocking)
        return dequantize_flat_int8(p_dev, s_dev)
    return p_dev.to(torch.float32)


@dataclass
class LatentPacket:
    """Compact structured latent representation transferred from CPU -> GPU."""

    kp_xy: torch.Tensor        # (B, K, 2) in [-1, 1]
    feat_tokens: torch.Tensor  # (B, M, D_f)
    global_vec: torch.Tensor   # (B, D_g)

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
        """Pack this latent packet into genuine wire bytes ('fp32', 'fp16', 'int8')."""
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
        """Simulate exact PCIe/cache transport precision ('fp32', 'fp16', 'int8')."""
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
                kp_xy=_quant_dequant_int8(self.kp_xy),
                feat_tokens=_quant_dequant_int8(self.feat_tokens),
                global_vec=_quant_dequant_int8(self.global_vec),
            )
        raise ValueError(f"Unsupported latent dtype: {dtype}")


def _quant_dequant_int8(x: torch.Tensor) -> torch.Tensor:
    """Symmetric per-sample int8 quantization + dequantization."""
    orig_shape = x.shape
    xf = x.reshape(orig_shape[0], -1).to(torch.float32)
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.round(xf / scale).clamp(-127, 127).to(torch.int8)
    deq = q.to(torch.float32) * scale
    return deq.reshape(orig_shape)


def quantize_flat_int8(flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack flat float latent (..., D) into (int8 tensor, fp16 per-row scale)."""
    orig = flat.shape
    xf = flat.reshape(-1, orig[-1]).to(torch.float32)
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.round(xf / scale).clamp(-127, 127).to(torch.int8)
    return q.reshape(orig), scale.to(torch.float16).reshape(orig[:-1] + (1,))


def dequantize_flat_int8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.to(torch.float32) * scale.to(torch.float32)


# ---------------------------------------------------------------------------
# Sobel Edge Loss Utility (Preserves 2px Contact Boundaries)
# ---------------------------------------------------------------------------
class SobelEdgeLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("kx", kx.repeat(3, 1, 1, 1))
        self.register_buffer("ky", ky.repeat(3, 1, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        px = F.conv2d(pred, self.kx, padding=1, groups=3)
        py = F.conv2d(pred, self.ky, padding=1, groups=3)
        tx = F.conv2d(target, self.kx, padding=1, groups=3)
        ty = F.conv2d(target, self.ky, padding=1, groups=3)
        return F.l1_loss(px, tx) + F.l1_loss(py, ty)


# ---------------------------------------------------------------------------
# CPU-Native Depthwise-Separable Vision Building Blocks
# ---------------------------------------------------------------------------
class DWConvBlock(nn.Module):
    """CPU-friendly depthwise-separable residual/strided block with GroupNorm (zero BN drift)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.use_res = stride == 1 and in_ch == out_ch
        g = 16 if out_ch % 16 == 0 else (8 if out_ch % 8 == 0 else 4)
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(g, out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm(self.pw(self.dw(x))))
        return x + out if self.use_res else out


class AttendedKeypointBottleneck(nn.Module):
    """Compresses multi-scale spatial feature maps into (kp_xy, feat_tokens, global_vec)."""

    def __init__(
        self,
        fine_ch: int,
        coarse_ch: int,
        num_kp: int,
        num_tokens: int,
        token_dim: int,
        global_dim: int,
    ) -> None:
        super().__init__()
        self.num_kp = num_kp
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.global_dim = global_dim

        k_fine = max(1, (num_kp * 2) // 3)
        k_coarse = max(0, num_kp - k_fine)
        self.k_fine = k_fine
        self.k_coarse = k_coarse

        self.ssm_fine = SpatialSoftmax2D(fine_ch, num_kp=k_fine)
        self.ssm_coarse = SpatialSoftmax2D(coarse_ch, num_kp=k_coarse) if k_coarse > 0 else None

        # Attention-pooled local appearance tokens from fine spatial map
        self.tok_attn = nn.Conv2d(fine_ch, num_tokens, kernel_size=1)
        self.tok_val = nn.Conv2d(fine_ch, token_dim, kernel_size=1)
        self.tok_norm = nn.LayerNorm(token_dim)

        # Compact global scene summary from coarse spatial map
        self.glob_proj = nn.Sequential(
            nn.Linear(coarse_ch, global_dim),
            nn.LayerNorm(global_dim),
        )

    def forward(self, f_fine: torch.Tensor, f_coarse: torch.Tensor) -> LatentPacket:
        b = f_fine.shape[0]
        kp_f = self.ssm_fine(f_fine).reshape(b, self.k_fine, 2)
        if self.ssm_coarse is not None:
            kp_c = self.ssm_coarse(f_coarse).reshape(b, self.k_coarse, 2)
            kp_xy = torch.cat([kp_f, kp_c], dim=1)
        else:
            kp_xy = kp_f

        # Soft spatial attention pooling -> M local appearance tokens
        attn_logits = self.tok_attn(f_fine).reshape(b, self.num_tokens, -1)
        attn = F.softmax(attn_logits, dim=-1)  # (B, M, H*W)
        vals = self.tok_val(f_fine).reshape(b, self.token_dim, -1)  # (B, D_f, H*W)
        feat_tokens = self.tok_norm(torch.bmm(attn, vals.transpose(1, 2)))  # (B, M, D_f)

        glob = self.glob_proj(f_coarse.mean(dim=(-2, -1)))  # (B, D_g)
        return LatentPacket(kp_xy=kp_xy, feat_tokens=feat_tokens, global_vec=glob)


# ---------------------------------------------------------------------------
# A. Training-Free CPU Visual Compressors (Zero Backprop / Zero Stage-A GPU)
# ---------------------------------------------------------------------------
def _dct_matrix(n: int) -> torch.Tensor:
    """Orthonormal 1D DCT-II basis matrix of shape (n, n)."""
    k = torch.arange(n, dtype=torch.float32)[:, None]
    i = torch.arange(n, dtype=torch.float32)[None, :]
    mat = torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    mat[0] *= math.sqrt(1.0 / n)
    mat[1:] *= math.sqrt(2.0 / n)
    return mat


def _spatial_moments_xy(maps: torch.Tensor) -> torch.Tensor:
    """Compute analytical center-of-mass (x, y) in [-1, 1] for non-negative feature maps (B, C, H, W)."""
    b, c, h, w = maps.shape
    weights = maps.clamp(min=0.0)
    # Sharpen slightly so spatial peaks localize objects rather than uniform background
    weights = weights.pow(2)
    denom = weights.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    prob = weights / denom
    ys = torch.linspace(-1.0, 1.0, h, device=maps.device, dtype=maps.dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=maps.device, dtype=maps.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ex = (prob * gx[None, None]).sum(dim=(-2, -1))
    ey = (prob * gy[None, None]).sum(dim=(-2, -1))
    return torch.stack([ex, ey], dim=-1)  # (B, C, 2)


class TrainingFreeDCTEncoder(nn.Module):
    """Training-Free Analytical 2D DCT-II + Chromatic/Edge Spatial Moment CPU Compressor."""

    def __init__(self, cfg: CPUCompressorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        # Resize to fixed working grid for fast orthonormal 2D DCT (32x32)
        self.grid = 32
        self.register_buffer("dct_mat", _dct_matrix(self.grid))
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", kx.repeat(3, 1, 1, 1))
        self.register_buffer("sobel_y", ky.repeat(3, 1, 1, 1))

        # Fixed orthonormal projection matrices (seeded deterministically, zero training)
        gen = torch.Generator().manual_seed(12345)
        raw_dct_dim = 3 * 12 * 12  # 432 low-frequency DCT coeffs
        tok_need = cfg.num_tokens * cfg.token_dim
        self.register_buffer("proj_tok", self._ortho(raw_dct_dim, tok_need, gen))
        self.register_buffer("proj_glob", self._ortho(raw_dct_dim, cfg.global_dim, gen))

    @staticmethod
    def _ortho(in_d: int, out_d: int, gen: torch.Generator) -> torch.Tensor:
        w = torch.randn(in_d, out_d, generator=gen)
        if in_d >= out_d:
            q, _ = torch.linalg.qr(w)
            return q[:, :out_d].contiguous()
        q, _ = torch.linalg.qr(w.T)  # (out_d, in_d)
        return q.T.contiguous() * math.sqrt(out_d / float(in_d))

    @torch.inference_mode()
    def forward(self, img: torch.Tensor) -> LatentPacket:
        b = img.shape[0]
        x = F.interpolate(img, size=(self.grid, self.grid), mode="area")
        # 2D DCT: D @ x @ D^T -> take top-left 12x12 low/mid frequencies
        d = self.dct_mat[:12]  # (12, 32)
        dct_2d = torch.einsum("ih,bchw,jw->bcij", d, x, d)  # (B, 3, 12, 12)
        dct_flat = dct_2d.reshape(b, -1)
        dct_flat = (dct_flat - dct_flat.mean(dim=-1, keepdim=True)) / dct_flat.std(dim=-1, keepdim=True).clamp(min=1e-5)

        tok_flat = dct_flat @ self.proj_tok
        feat_tokens = tok_flat.reshape(b, self.cfg.num_tokens, self.cfg.token_dim)
        global_vec = dct_flat @ self.proj_glob

        # Analytical spatial keypoints from RGB, color-opponent, and Sobel edge maps
        gx = F.conv2d(x, self.sobel_x, padding=1, groups=3).abs()
        gy = F.conv2d(x, self.sobel_y, padding=1, groups=3).abs()
        grad_mag = (gx + gy)
        # Partition into 4 quadrants + full-frame chromatic/edge channels to get K rich analytical keypoints
        r, g, bl = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        maps = torch.cat(
            [
                x,
                (r - g).abs(), (g - bl).abs(), (bl - r).abs(),
                (r - 0.5 * (g + bl)).clamp(min=0),
                (g - 0.5 * (r + bl)).clamp(min=0),
                (bl - 0.5 * (r + g)).clamp(min=0),
                grad_mag,
                gx,
                gy,
                (x - x.mean(dim=(-2, -1), keepdim=True)).abs(),
                (1.0 - x).clamp(min=0),
            ],
            dim=1,
        )  # (B, 24, 32, 32)
        # Add fine 2x2 spatial grid sub-moments for high-resolution localization
        half = self.grid // 2
        q_maps = torch.cat(
            [
                grad_mag[:, :, :half, :half],
                grad_mag[:, :, :half, half:],
                grad_mag[:, :, half:, :half],
                grad_mag[:, :, half:, half:],
                maps[:, :12, :half, :half],
                maps[:, :12, half:, half:],
            ],
            dim=1,
        )
        kp_a = _spatial_moments_xy(maps)  # (B, 24, 2)
        kp_b = _spatial_moments_xy(q_maps)  # (B, 36, 2)
        kp_all = torch.cat([kp_a, kp_b], dim=1)  # (B, 60, 2)
        if kp_all.shape[1] >= self.cfg.num_kp:
            kp_xy = kp_all[:, : self.cfg.num_kp]
        else:
            reps = (self.cfg.num_kp + kp_all.shape[1] - 1) // kp_all.shape[1]
            kp_xy = kp_all.repeat(1, reps, 1)[:, : self.cfg.num_kp]
        return LatentPacket(kp_xy=kp_xy, feat_tokens=feat_tokens, global_vec=global_vec)


class TrainingFreeHaarEncoder(nn.Module):
    """Training-Free 3-Level 2D Haar Wavelet Edge-Moment + Subband CPU Compressor."""

    def __init__(self, cfg: CPUCompressorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.grid = 64
        gen = torch.Generator().manual_seed(54321)
        # Level-3 LL (3*8*8=192) + LH/HL/HH energies (3*3*8*8=576) -> 768 analytical features
        raw_dim = 3 * 8 * 8 * 4
        self.register_buffer("proj_tok", TrainingFreeDCTEncoder._ortho(raw_dim, cfg.num_tokens * cfg.token_dim, gen))
        self.register_buffer("proj_glob", TrainingFreeDCTEncoder._ortho(raw_dim, cfg.global_dim, gen))

    @staticmethod
    def _haar_step(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        ll = 0.5 * (x00 + x01 + x10 + x11)
        lh = 0.5 * (x00 - x01 + x10 - x11)
        hl = 0.5 * (x00 + x01 - x10 - x11)
        hh = 0.5 * (x00 - x01 - x10 + x11)
        return ll, lh, hl, hh

    @torch.inference_mode()
    def forward(self, img: torch.Tensor) -> LatentPacket:
        b = img.shape[0]
        x = F.interpolate(img, size=(self.grid, self.grid), mode="area")
        ll1, lh1, hl1, hh1 = self._haar_step(x)      # 32x32
        ll2, lh2, hl2, hh2 = self._haar_step(ll1)    # 16x16
        ll3, lh3, hl3, hh3 = self._haar_step(ll2)    # 8x8

        feat = torch.cat([ll3, lh3.abs(), hl3.abs(), hh3.abs()], dim=1).reshape(b, -1)
        feat = (feat - feat.mean(dim=-1, keepdim=True)) / feat.std(dim=-1, keepdim=True).clamp(min=1e-5)
        feat_tokens = (feat @ self.proj_tok).reshape(b, self.cfg.num_tokens, self.cfg.token_dim)
        global_vec = feat @ self.proj_glob

        # Multi-scale wavelet edge-energy spatial keypoints (level 1, 2, 3)
        kp1 = _spatial_moments_xy(torch.cat([lh1.abs(), hl1.abs(), hh1.abs(), lh1.clamp(min=0), hl1.clamp(min=0), (-lh1).clamp(min=0)], dim=1))  # 18
        kp2 = _spatial_moments_xy(torch.cat([lh2.abs(), hl2.abs(), hh2.abs(), ll2, (ll2 - ll2.mean((-2, -1), keepdim=True)).abs(), (-hl2).clamp(min=0)], dim=1))  # 18
        kp3 = _spatial_moments_xy(torch.cat([lh3.abs(), hl3.abs(), hh3.abs(), ll3, (1.0 - ll3).clamp(min=0)], dim=1))  # 15
        kp_all = torch.cat([kp1, kp2, kp3], dim=1)  # (B, 51, 2)
        if kp_all.shape[1] >= self.cfg.num_kp:
            kp_xy = kp_all[:, : self.cfg.num_kp]
        else:
            reps = (self.cfg.num_kp + kp_all.shape[1] - 1) // kp_all.shape[1]
            kp_xy = kp_all.repeat(1, reps, 1)[:, : self.cfg.num_kp]
        return LatentPacket(kp_xy=kp_xy, feat_tokens=feat_tokens, global_vec=global_vec)


class TrainingFreeFrozenR18Encoder(nn.Module):
    """Training-Free Frozen Local ImageNet ResNet-18 + Salience Keypoints + CPU SVD/PCA Compression.

    Uses zero backpropagation: fits a lightweight linear SVD/PCA subspace on CPU in <1 second
    to compress ResNet-18 layer2/layer3/layer4 representations into the target LatentPacket budget.
    """

    def __init__(self, cfg: CPUCompressorConfig, pretrained: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tv_models.resnet18(weights=weights)
        self.stem_l2 = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool, backbone.layer1, backbone.layer2
        )
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Top-salience channel indices & linear PCA projections (initialized orthogonally, optionally fit via CPU SVD)
        self.register_buffer("kp_ch_l2", torch.linspace(0, 127, steps=max(1, (cfg.num_kp * 2) // 3)).long())
        k_c = max(0, cfg.num_kp - len(self.kp_ch_l2))
        self.register_buffer("kp_ch_l3", torch.linspace(0, 255, steps=max(1, k_c)).long()[:k_c])

        gen = torch.Generator().manual_seed(98765)
        self.register_buffer("tok_mean", torch.zeros(128))
        self.register_buffer("tok_proj", TrainingFreeDCTEncoder._ortho(128, cfg.token_dim, gen))
        self.register_buffer("glob_mean", torch.zeros(512))
        self.register_buffer("glob_proj", TrainingFreeDCTEncoder._ortho(512, cfg.global_dim, gen))

    @torch.inference_mode()
    def fit_pca_subspace(self, sample_images: torch.Tensor) -> None:
        """Fit training-free SVD/PCA compression & channel-salience selection on CPU/GPU in <1s."""
        device = next(self.parameters()).device
        f2_list, f3_list, f4_list = [], [], []
        bs = 32
        for i in range(0, min(len(sample_images), 512), bs):
            x = sample_images[i : i + bs].to(device=device, dtype=torch.float32)
            if x.max() > 1.5:
                x = x / 255.0
            xn = (x - self.img_mean) / self.img_std
            f2 = self.stem_l2(xn)
            f3 = self.layer3(f2)
            f4 = self.layer4(f3)
            # Spatial variance per channel selects most dynamic task-salient channels!
            f2_list.append(f2.cpu())
            f3_list.append(f3.cpu())
            f4_list.append(f4.mean(dim=(-2, -1)).cpu())

        f2_all = torch.cat(f2_list, dim=0)  # (N, 128, H, W)
        f3_all = torch.cat(f3_list, dim=0)  # (N, 256, H', W')
        f4_all = torch.cat(f4_list, dim=0)  # (N, 512)

        # Pick channels whose spatial centroids vary MOST across frames (moving objects/arms!)
        k_f = len(self.kp_ch_l2)
        kp2_all = _spatial_moments_xy(F.relu(f2_all))  # (N, 128, 2)
        var2 = kp2_all.var(dim=0).sum(dim=-1)
        self.kp_ch_l2.copy_(torch.topk(var2, k=k_f).indices.to(self.kp_ch_l2.device))

        k_c = len(self.kp_ch_l3)
        if k_c > 0:
            kp3_all = _spatial_moments_xy(F.relu(f3_all))
            var3 = kp3_all.var(dim=0).sum(dim=-1)
            self.kp_ch_l3.copy_(torch.topk(var3, k=k_c).indices.to(self.kp_ch_l3.device))

        # Fit PCA on spatially-pooled grid tokens of f2 -> token_dim
        tok_samples = F.adaptive_avg_pool2d(f2_all, (2, 4)).flatten(2).transpose(1, 2).reshape(-1, 128)
        tm = tok_samples.mean(dim=0)
        _, _, vh_t = torch.linalg.svd(tok_samples - tm, full_matrices=False)
        self.tok_mean.copy_(tm.to(self.tok_mean.device))
        self.tok_proj.copy_(vh_t[: self.cfg.token_dim].T.contiguous().to(self.tok_proj.device))

        # Fit PCA on f4 global -> global_dim
        gm = f4_all.mean(dim=0)
        _, _, vh_g = torch.linalg.svd(f4_all - gm, full_matrices=False)
        self.glob_mean.copy_(gm.to(self.glob_mean.device))
        self.glob_proj.copy_(vh_g[: self.cfg.global_dim].T.contiguous().to(self.glob_proj.device))

    @torch.inference_mode()
    def forward(self, img: torch.Tensor) -> LatentPacket:
        xn = (img - self.img_mean) / self.img_std
        f2 = self.stem_l2(xn)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        kp_f = _spatial_moments_xy(F.relu(f2[:, self.kp_ch_l2]))
        if len(self.kp_ch_l3) > 0:
            kp_c = _spatial_moments_xy(F.relu(f3[:, self.kp_ch_l3]))
            kp_xy = torch.cat([kp_f, kp_c], dim=1)
        else:
            kp_xy = kp_f

        # Training-free spatial token merging (adaptive spatial grid -> M tokens -> PCA)
        m = self.cfg.num_tokens
        gh = int(math.floor(math.sqrt(m)))
        while m % gh != 0 and gh > 1:
            gh -= 1
        gw = m // gh
        grid_tok = F.adaptive_avg_pool2d(f2, (gh, gw)).flatten(2).transpose(1, 2)  # (B, M, 128)
        feat_tokens = (grid_tok - self.tok_mean) @ self.tok_proj  # (B, M, token_dim)
        global_vec = (f4.mean(dim=(-2, -1)) - self.glob_mean) @ self.glob_proj  # (B, global_dim)
        return LatentPacket(kp_xy=kp_xy, feat_tokens=feat_tokens, global_vec=global_vec)


# ---------------------------------------------------------------------------
# B. Learned Asymmetric CPU Encoder-Decoder Compressors (Decoder Discarded!)
# ---------------------------------------------------------------------------
class DWConvCPUEncoder(nn.Module):
    """Ultra-fast CPU-native DWConv visual encoder (~0.28ms @ 96p, ~2.59ms @ 480p bf16).

    Supports both:
      - Structured Geometry+Appearance Bottleneck (`coord_ae`, `coflow_zip*`)
      - Flat Global-Pooled Bottleneck (`naive_mse_ae` ablation)
    """

    def __init__(self, cfg: CPUCompressorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.naive_flat = cfg.arch == "naive_mse_ae"

        # 4-stage stride-16 pyramid (fine @ stride 8, coarse @ stride 16)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        self.stage2 = nn.Sequential(DWConvBlock(32, 64, stride=2), DWConvBlock(64, 64, stride=1))
        self.stage3_fine = nn.Sequential(DWConvBlock(64, 128, stride=2), DWConvBlock(128, 128, stride=1))
        self.stage4_coarse = nn.Sequential(DWConvBlock(128, 192, stride=2), DWConvBlock(192, 192, stride=1))

        if self.naive_flat:
            # Naive MSE-AE ablation: flat GAP -> linear projection (no SpatialSoftmax!)
            self.flat_proj = nn.Sequential(
                nn.Linear(192, cfg.flat_dim),
                nn.LayerNorm(cfg.flat_dim),
            )
            self.bottleneck = None
        else:
            self.flat_proj = None
            self.bottleneck = AttendedKeypointBottleneck(
                fine_ch=128,
                coarse_ch=192,
                num_kp=cfg.num_kp,
                num_tokens=cfg.num_tokens,
                token_dim=cfg.token_dim,
                global_dim=cfg.global_dim,
            )

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward_features(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (img - self.img_mean) / self.img_std
        h1 = self.stem(x)
        h2 = self.stage2(h1)
        f_fine = self.stage3_fine(h2)
        f_coarse = self.stage4_coarse(f_fine)
        return f_fine, f_coarse

    def forward(self, img: torch.Tensor) -> LatentPacket:
        f_fine, f_coarse = self.forward_features(img)
        if self.naive_flat:
            assert self.flat_proj is not None
            flat = self.flat_proj(f_coarse.mean(dim=(-2, -1)))
            pkt = LatentPacket.from_flat(flat, self.cfg)
            # Clamp pseudo-kp slot to [-1, 1] for fair downstream interface
            return LatentPacket(kp_xy=torch.tanh(pkt.kp_xy), feat_tokens=pkt.feat_tokens, global_vec=pkt.global_vec)
        assert self.bottleneck is not None
        return self.bottleneck(f_fine, f_coarse)


class RepDWBlock(nn.Module):
    """MobileOne/RepViT-style Structurally Reparameterized Depthwise-Separable Block (GroupNorm-safe).

    Training mode (`deploy=False`):
      - Spatial mixer: parallel 3x3 DWConv + 1x1 DWConv + identity (when stride==1) -> GroupNorm -> SiLU
      - Channel mixer: parallel dual 1x1 PWConvs -> GroupNorm -> SiLU
    Deployment mode (`deploy=True`, via `fuse_reparam()`):
      - Collapses strictly algebraically into ONE fused 3x3 DWConv and ONE fused 1x1 PWConv
        with zero approximation error (<1e-5) and zero branch memory-access overhead on CPU.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, *, deploy: bool = False) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stride = stride
        self.deploy = deploy
        self.use_id = stride == 1
        self.use_res = stride == 1 and in_ch == out_ch

        if deploy:
            self.dw_fused = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=True)
            self.pw_fused = nn.Conv2d(in_ch, out_ch, 1, bias=True)
            self.dw_3x3 = None
            self.dw_1x1 = None
            self.pw_a = None
            self.pw_b = None
        else:
            self.dw_fused = None
            self.pw_fused = None
            self.dw_3x3 = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=True)
            self.dw_1x1 = nn.Conv2d(in_ch, in_ch, 1, stride=stride, padding=0, groups=in_ch, bias=True)
            self.pw_a = nn.Conv2d(in_ch, out_ch, 1, bias=True)
            self.pw_b = nn.Conv2d(in_ch, out_ch, 1, bias=True)
            # Initialize secondary branch small for clean residual start
            nn.init.normal_(self.dw_1x1.weight, std=0.02)
            nn.init.zeros_(self.dw_1x1.bias)
            nn.init.normal_(self.pw_b.weight, std=0.02)
            nn.init.zeros_(self.pw_b.bias)

        self.gn1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            assert self.dw_fused is not None and self.pw_fused is not None
            h = self.act(self.gn1(self.dw_fused(x)))
            out = self.act(self.gn2(self.pw_fused(h)))
        else:
            assert self.dw_3x3 is not None and self.dw_1x1 is not None
            assert self.pw_a is not None and self.pw_b is not None
            dw = self.dw_3x3(x) + self.dw_1x1(x)
            if self.use_id:
                dw = dw + x
            h = self.act(self.gn1(dw))
            out = self.act(self.gn2(self.pw_a(h) + self.pw_b(h)))
        return x + out if self.use_res else out

    @torch.no_grad()
    def fuse_reparam(self) -> RepDWBlock:
        """Algebraically collapse multi-branch training convs into single fused CPU kernels."""
        if self.deploy:
            return self
        assert self.dw_3x3 is not None and self.dw_1x1 is not None
        assert self.pw_a is not None and self.pw_b is not None

        w_dw = self.dw_3x3.weight.detach().clone()
        w_dw[:, :, 1:2, 1:2] += self.dw_1x1.weight.detach()
        if self.use_id:
            w_dw[:, :, 1, 1] += 1.0
        b_dw = self.dw_3x3.bias.detach().clone() + self.dw_1x1.bias.detach()

        w_pw = self.pw_a.weight.detach().clone() + self.pw_b.weight.detach()
        b_pw = self.pw_a.bias.detach().clone() + self.pw_b.bias.detach()

        dev, dt = w_dw.device, w_dw.dtype
        self.dw_fused = nn.Conv2d(
            self.in_ch, self.in_ch, 3, stride=self.stride, padding=1, groups=self.in_ch, bias=True
        ).to(device=dev, dtype=dt)
        self.dw_fused.weight.copy_(w_dw)
        self.dw_fused.bias.copy_(b_dw)

        self.pw_fused = nn.Conv2d(self.in_ch, self.out_ch, 1, bias=True).to(device=dev, dtype=dt)
        self.pw_fused.weight.copy_(w_pw)
        self.pw_fused.bias.copy_(b_pw)

        self.dw_3x3 = None
        self.dw_1x1 = None
        self.pw_a = None
        self.pw_b = None
        self.deploy = True
        return self


class RepDWCPUEncoder(nn.Module):
    """CoFlow-Zip v2 CPU Visual Compressor: CoordConv + RepDW Pyramid + Top-Down FPN Fusion.

    Combines:
      1. Explicit 2D CoordConv channels (u, v in [-1, 1]) injected at the input stem.
      2. Multi-branch structurally reparameterized RepDW blocks that fuse into single-branch
         CPU depthwise+pointwise convolutions with zero runtime overhead.
      3. Two-scale top-down FPN semantic fusion injecting coarse object context into fine
         stride-8 features prior to multi-scale SpatialSoftmax2D + AttendedKeypointBottleneck.
    """

    def __init__(self, cfg: CPUCompressorConfig, *, deploy: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.deploy = deploy or cfg.reparam_fused
        self.naive_flat = False

        # CoordConv stem: 3 RGB + 2 (u, v) coordinates = 5 input channels
        self.stem = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            RepDWBlock(32, 64, stride=2, deploy=self.deploy),
            RepDWBlock(64, 64, stride=1, deploy=self.deploy),
        )
        self.stage3_fine = nn.Sequential(
            RepDWBlock(64, 128, stride=2, deploy=self.deploy),
            RepDWBlock(128, 128, stride=1, deploy=self.deploy),
        )
        self.stage4_coarse = nn.Sequential(
            RepDWBlock(128, 192, stride=2, deploy=self.deploy),
            RepDWBlock(192, 192, stride=1, deploy=self.deploy),
        )
        # Lightweight top-down FPN lateral fusion (coarse 192 -> fine 128)
        self.fpn_lat = nn.Sequential(
            nn.Conv2d(192, 128, kernel_size=1, bias=False),
            nn.GroupNorm(8, 128),
        )
        self.bottleneck = AttendedKeypointBottleneck(
            fine_ch=128,
            coarse_ch=192,
            num_kp=cfg.num_kp,
            num_tokens=cfg.num_tokens,
            token_dim=cfg.token_dim,
            global_dim=cfg.global_dim,
        )
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self._coord_cache: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}

    def _get_coords(self, b: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (h, w, str(device), dtype)
        grid = self._coord_cache.get(key)
        if grid is None:
            ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
            xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            grid = torch.stack([gx, gy], dim=0).unsqueeze(0).contiguous()  # (1, 2, H, W)
            self._coord_cache[key] = grid
        return grid.expand(b, -1, -1, -1)

    def fuse_reparam(self) -> RepDWCPUEncoder:
        """Fuse all RepDW blocks into single-branch CPU convolutions in-place."""
        for m in self.modules():
            if isinstance(m, RepDWBlock):
                m.fuse_reparam()
        self.deploy = True
        self.cfg.reparam_fused = True
        return self

    def forward_features(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (img - self.img_mean) / self.img_std
        b, _, h, w = x.shape
        coords = self._get_coords(b, h, w, x.device, x.dtype)
        x_in = torch.cat([x, coords], dim=1)
        h1 = self.stem(x_in)
        h2 = self.stage2(h1)
        f_fine_raw = self.stage3_fine(h2)
        f_coarse = self.stage4_coarse(f_fine_raw)
        up = F.interpolate(self.fpn_lat(f_coarse), size=f_fine_raw.shape[-2:], mode="bilinear", align_corners=False)
        f_fine = f_fine_raw + up
        return f_fine, f_coarse

    def forward(self, img: torch.Tensor) -> LatentPacket:
        f_fine, f_coarse = self.forward_features(img)
        return self.bottleneck(f_fine, f_coarse)


class SpatialSoftmax2DWithSpread(nn.Module):
    """Differentiable 2D Spatial Softmax emitting both keypoint centroids (x, y) and 2nd-order spatial spread."""

    def __init__(self, in_channels: int, num_kp: int, init_temp: float = 1.0) -> None:
        super().__init__()
        self.num_kp = num_kp
        self.conv = nn.Conv2d(in_channels, num_kp, kernel_size=1)
        self.log_temp = nn.Parameter(torch.full((1, num_kp, 1), math.log(init_temp)))

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = feat.shape
        logits = self.conv(feat).reshape(b, self.num_kp, h * w)
        temp = self.log_temp.exp().clamp(0.1, 10.0)
        prob = F.softmax(logits / temp, dim=-1)  # (B, K, H*W)

        ys = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        gx_flat = gx.reshape(1, 1, h * w)
        gy_flat = gy.reshape(1, 1, h * w)

        mu_x = (prob * gx_flat).sum(dim=-1)
        mu_y = (prob * gy_flat).sum(dim=-1)
        kp_xy = torch.stack([mu_x, mu_y], dim=-1)  # (B, K, 2)

        # 2nd-order spatial spread (keypoint localization uncertainty / sharpness)
        var_xy = (
            (prob * (gx_flat - mu_x.unsqueeze(-1)).pow(2)).sum(dim=-1)
            + (prob * (gy_flat - mu_y.unsqueeze(-1)).pow(2)).sum(dim=-1)
        )
        spread = torch.sqrt(var_xy.clamp(min=1e-6))  # (B, K) in [0, sqrt(2)]
        return kp_xy, spread


class PRISMKeypointBottleneck(nn.Module):
    """3-Scale PRISM Bottleneck (Stride-4 Hi-Res + Stride-8 Fine + Stride-16 Coarse + Spatial Spread)."""

    def __init__(
        self,
        hi_ch: int,
        fine_ch: int,
        coarse_ch: int,
        num_kp: int,
        num_tokens: int,
        token_dim: int,
        global_dim: int,
    ) -> None:
        super().__init__()
        self.num_kp = num_kp
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.global_dim = global_dim

        k_hi = max(1, num_kp // 3)
        k_fine = max(1, num_kp // 3)
        k_coarse = max(0, num_kp - k_hi - k_fine)
        self.k_hi = k_hi
        self.k_fine = k_fine
        self.k_coarse = k_coarse

        self.ssm_hi = SpatialSoftmax2DWithSpread(hi_ch, num_kp=k_hi)
        self.ssm_fine = SpatialSoftmax2DWithSpread(fine_ch, num_kp=k_fine)
        self.ssm_coarse = SpatialSoftmax2DWithSpread(coarse_ch, num_kp=k_coarse) if k_coarse > 0 else None

        # Multi-scale attention-pooled appearance tokens from stride-8 FPN map
        self.tok_attn = nn.Conv2d(fine_ch, num_tokens, kernel_size=1)
        self.tok_val = nn.Conv2d(fine_ch, token_dim, kernel_size=1)
        self.tok_norm = nn.LayerNorm(token_dim)

        # Global scene descriptor fuses coarse GAP + explicit keypoint spread vector (uncertainty)
        self.glob_proj = nn.Sequential(
            nn.Linear(coarse_ch + num_kp, global_dim),
            nn.LayerNorm(global_dim),
        )

    def forward(self, f_hi: torch.Tensor, f_fine: torch.Tensor, f_coarse: torch.Tensor) -> LatentPacket:
        b = f_fine.shape[0]
        kp_h, sp_h = self.ssm_hi(f_hi)
        kp_f, sp_f = self.ssm_fine(f_fine)
        if self.ssm_coarse is not None:
            kp_c, sp_c = self.ssm_coarse(f_coarse)
            kp_xy = torch.cat([kp_h, kp_f, kp_c], dim=1)
            spread = torch.cat([sp_h, sp_f, sp_c], dim=1)
        else:
            kp_xy = torch.cat([kp_h, kp_f], dim=1)
            spread = torch.cat([sp_h, sp_f], dim=1)

        attn_logits = self.tok_attn(f_fine).reshape(b, self.num_tokens, -1)
        attn = F.softmax(attn_logits, dim=-1)
        vals = self.tok_val(f_fine).reshape(b, self.token_dim, -1)
        feat_tokens = self.tok_norm(torch.bmm(attn, vals.transpose(1, 2)))

        glob_in = torch.cat([f_coarse.mean(dim=(-2, -1)), spread], dim=-1)
        glob = self.glob_proj(glob_in)
        return LatentPacket(kp_xy=kp_xy, feat_tokens=feat_tokens, global_vec=glob)


class PRISMRepDWCPUEncoder(nn.Module):
    """CoFlow-Zip v3 CPU Visual Compressor: Static CoordConv + 3-Scale PRISM RepDW FPN + Spread Readout.

    Advances RepDWCPUEncoder (v2) with:
      1. Registered static CoordConv buffer for OpenVINO constant folding & NPU static-graph compatibility.
      2. 3-scale top-down FPN pyramid (stride-4 hi-res + stride-8 fine + stride-16 coarse) preserving
         sub-pixel contact edges (PushT corners, ALOHA peg/socket rims) prior to keypoint readout.
      3. SpatialSoftmax2DWithSpread folding keypoint sharpness/uncertainty directly into global_vec
         within the identical compact 674 B I-frame / 338 B P-frame wire budget.
    """

    def __init__(self, cfg: CPUCompressorConfig, *, deploy: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.deploy = deploy or cfg.reparam_fused
        self.naive_flat = False

        self.stem = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        self.stage2_hi = nn.Sequential(
            RepDWBlock(32, 64, stride=2, deploy=self.deploy),
            RepDWBlock(64, 64, stride=1, deploy=self.deploy),
        )
        self.stage3_fine = nn.Sequential(
            RepDWBlock(64, 128, stride=2, deploy=self.deploy),
            RepDWBlock(128, 128, stride=1, deploy=self.deploy),
        )
        self.stage4_coarse = nn.Sequential(
            RepDWBlock(128, 192, stride=2, deploy=self.deploy),
            RepDWBlock(192, 192, stride=1, deploy=self.deploy),
        )
        # Top-down 3-scale FPN lateral bridges (coarse 192 -> fine 128 -> hi-res 64)
        self.fpn_c2f = nn.Sequential(nn.Conv2d(192, 128, kernel_size=1, bias=False), nn.GroupNorm(8, 128))
        self.fpn_f2h = nn.Sequential(nn.Conv2d(128, 64, kernel_size=1, bias=False), nn.GroupNorm(8, 64))

        self.bottleneck = PRISMKeypointBottleneck(
            hi_ch=64,
            fine_ch=128,
            coarse_ch=192,
            num_kp=cfg.num_kp,
            num_tokens=cfg.num_tokens,
            token_dim=cfg.token_dim,
            global_dim=cfg.global_dim,
        )
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Static precomputed CoordConv grid for constant-folded OpenVINO IR / NPU export
        ih, iw = cfg.image_size
        ys = torch.linspace(-1.0, 1.0, ih, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, iw, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("static_coords", torch.stack([gx, gy], dim=0).unsqueeze(0).contiguous())

    def fuse_reparam(self) -> PRISMRepDWCPUEncoder:
        """Algebraically collapse all multi-branch RepDW blocks into single-branch CPU convolutions."""
        for m in self.modules():
            if isinstance(m, RepDWBlock):
                m.fuse_reparam()
        self.deploy = True
        self.cfg.reparam_fused = True
        return self

    def _coords_for(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        if self.static_coords.shape[-2:] == (h, w):
            return self.static_coords.to(dtype=x.dtype).expand(b, -1, -1, -1)
        return F.interpolate(
            self.static_coords.to(dtype=x.dtype), size=(h, w), mode="bilinear", align_corners=True
        ).expand(b, -1, -1, -1)

    def forward_pyramid(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = (img - self.img_mean) / self.img_std
        x_in = torch.cat([x, self._coords_for(x)], dim=1)
        h1 = self.stem(x_in)
        f_hi_raw = self.stage2_hi(h1)
        f_fine_raw = self.stage3_fine(f_hi_raw)
        f_coarse = self.stage4_coarse(f_fine_raw)
        f_fine = f_fine_raw + F.interpolate(
            self.fpn_c2f(f_coarse), size=f_fine_raw.shape[-2:], mode="bilinear", align_corners=False
        )
        f_hi = f_hi_raw + F.interpolate(
            self.fpn_f2h(f_fine), size=f_hi_raw.shape[-2:], mode="bilinear", align_corners=False
        )
        return f_hi, f_fine, f_coarse

    def forward_features(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, f_fine, f_coarse = self.forward_pyramid(img)
        return f_fine, f_coarse

    def forward(self, img: torch.Tensor) -> LatentPacket:
        f_hi, f_fine, f_coarse = self.forward_pyramid(img)
        return self.bottleneck(f_hi, f_fine, f_coarse)


class AsymmetricPixelDecoder(nn.Module):
    """Lightweight Conv Decoder used STRICTLY during Stage A and DISCARDED at runtime."""

    def __init__(self, flat_dim: int, out_hw: tuple[int, int] = (64, 64)) -> None:
        super().__init__()
        self.out_hw = out_hw
        self.seed_h, self.seed_w = 8, 8
        self.fc = nn.Sequential(
            nn.Linear(flat_dim, 256 * self.seed_h * self.seed_w),
            nn.SiLU(inplace=True),
        )
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1), nn.GroupNorm(16, 128), nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.SiLU(inplace=True),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, flat_z: torch.Tensor) -> torch.Tensor:
        h = self.fc(flat_z).reshape(flat_z.shape[0], 256, self.seed_h, self.seed_w)
        out = self.net(h)
        if out.shape[-2:] != self.out_hw:
            out = F.interpolate(out, size=self.out_hw, mode="bilinear", align_corners=False)
        return out


class AsymmetricCompressorModel(nn.Module):
    """Stage-A Training Wrapper: Encoder + Discarded Decoder + InvDyn + FwdDyn + Optional R18-KD."""

    def __init__(self, cfg: CPUCompressorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.arch == "coflow_zip_v3":
            self.encoder: nn.Module = PRISMRepDWCPUEncoder(cfg)
        elif cfg.arch == "coflow_zip_v2":
            self.encoder = RepDWCPUEncoder(cfg)
        else:
            self.encoder = DWConvCPUEncoder(cfg)
        flat_d = cfg.flat_dim

        use_dec = (cfg.w_rec_l1 > 0.0) or (cfg.w_rec_mse > 0.0) or (cfg.w_sobel_edge > 0.0)
        self.decoder = AsymmetricPixelDecoder(flat_d, out_hw=cfg.dec_hw) if use_dec else None
        self.sobel_loss = SobelEdgeLoss() if cfg.w_sobel_edge > 0.0 else None

        if cfg.w_inv_dyn > 0.0:
            self.inv_dyn = nn.Sequential(
                nn.Linear(flat_d * 2 + cfg.state_dim, 512),
                nn.LayerNorm(512),
                nn.SiLU(),
                nn.Linear(512, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Linear(256, cfg.inv_dyn_horizon * cfg.action_dim),
            )
        else:
            self.inv_dyn = None

        if cfg.w_fwd_dyn > 0.0:
            self.fwd_dyn = nn.Sequential(
                nn.Linear(flat_d + cfg.state_dim + cfg.action_dim, 512),
                nn.LayerNorm(512),
                nn.SiLU(),
                nn.Linear(512, flat_d),
            )
        else:
            self.fwd_dyn = None

        if cfg.w_kd_r18 > 0.0:
            # Local offline ResNet-18 teacher (frozen, discarded after Stage A!)
            backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
            self.teacher_l2 = nn.Sequential(
                backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool, backbone.layer1, backbone.layer2
            )
            self.teacher_l3 = backbone.layer3
            for p in list(self.teacher_l2.parameters()) + list(self.teacher_l3.parameters()):
                p.requires_grad_(False)
            self.teacher_l2.eval()
            self.teacher_l3.eval()
            self.kd_proj_fine = nn.Conv2d(128, 128, 1)
            self.kd_proj_coarse = nn.Conv2d(192, 256, 1)
        else:
            self.teacher_l2 = None
            self.teacher_l3 = None
            self.kd_proj_fine = None
            self.kd_proj_coarse = None

    def compute_stage_a_loss(
        self,
        img_t: torch.Tensor,
        img_next: torch.Tensor,
        state_t: torch.Tensor,
        act_seq: torch.Tensor,
        *,
        return_latent: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]] | tuple[torch.Tensor, dict[str, float], torch.Tensor]:
        """Compute combined asymmetric reconstruction + edge + inverse/forward dynamics + KD loss."""
        if isinstance(self.encoder, PRISMRepDWCPUEncoder):
            f_hi_t, f_fine_t, f_coarse_t = self.encoder.forward_pyramid(img_t)
            pkt_t = self.encoder.bottleneck(f_hi_t, f_fine_t, f_coarse_t)
        else:
            f_fine_t, f_coarse_t = self.encoder.forward_features(img_t)
            if self.encoder.naive_flat:
                assert self.encoder.flat_proj is not None
                flat_raw = self.encoder.flat_proj(f_coarse_t.mean(dim=(-2, -1)))
                pkt_t = LatentPacket.from_flat(flat_raw, self.cfg)
                pkt_t = LatentPacket(kp_xy=torch.tanh(pkt_t.kp_xy), feat_tokens=pkt_t.feat_tokens, global_vec=pkt_t.global_vec)
            else:
                assert self.encoder.bottleneck is not None
                pkt_t = self.encoder.bottleneck(f_fine_t, f_coarse_t)
        z_t = pkt_t.to_flat()

        total = torch.tensor(0.0, device=img_t.device, dtype=z_t.dtype)
        stats: dict[str, float] = {}

        if self.decoder is not None:
            rec = self.decoder(z_t)
            targ = F.interpolate(img_t, size=self.cfg.dec_hw, mode="area")
            if self.cfg.w_rec_l1 > 0.0:
                l1 = F.l1_loss(rec, targ)
                total = total + self.cfg.w_rec_l1 * l1
                stats["rec_l1"] = float(l1.item())
            if self.cfg.w_rec_mse > 0.0:
                mse = F.mse_loss(rec, targ)
                total = total + self.cfg.w_rec_mse * mse
                stats["rec_mse"] = float(mse.item())
            if self.sobel_loss is not None and self.cfg.w_sobel_edge > 0.0:
                ed = self.sobel_loss(rec, targ)
                total = total + self.cfg.w_sobel_edge * ed
                stats["sobel"] = float(ed.item())

        if self.inv_dyn is not None or self.fwd_dyn is not None:
            pkt_n = self.encoder(img_next)
            z_n = pkt_n.to_flat()

            if self.inv_dyn is not None:
                pred_a = self.inv_dyn(torch.cat([z_t, z_n, state_t], dim=-1))
                targ_a = act_seq.reshape(img_t.shape[0], -1)
                l_id = F.mse_loss(pred_a, targ_a)
                total = total + self.cfg.w_inv_dyn * l_id
                stats["inv_dyn"] = float(l_id.item())

            if self.fwd_dyn is not None:
                # Predict latent delta (z_{t+1} - z_t) with stop-grad on target
                pred_zn = z_t + self.fwd_dyn(torch.cat([z_t, state_t, act_seq[:, 0]], dim=-1))
                l_fd = F.mse_loss(pred_zn, z_n.detach())
                total = total + self.cfg.w_fwd_dyn * l_fd
                stats["fwd_dyn"] = float(l_fd.item())

        if self.teacher_l2 is not None and self.teacher_l3 is not None and self.cfg.w_kd_r18 > 0.0:
            with torch.no_grad():
                xn = (img_t - self.encoder.img_mean) / self.encoder.img_std
                t_f2 = self.teacher_l2(xn)
                t_f3 = self.teacher_l3(t_f2)
            assert self.kd_proj_fine is not None and self.kd_proj_coarse is not None
            s_f2 = self.kd_proj_fine(f_fine_t)
            s_f3 = self.kd_proj_coarse(f_coarse_t)
            if s_f2.shape[-2:] != t_f2.shape[-2:]:
                s_f2 = F.interpolate(s_f2, size=t_f2.shape[-2:], mode="bilinear", align_corners=False)
            if s_f3.shape[-2:] != t_f3.shape[-2:]:
                s_f3 = F.interpolate(s_f3, size=t_f3.shape[-2:], mode="bilinear", align_corners=False)
            # Cosine feature alignment (scale-invariant across GroupNorm vs BatchNorm)
            l_kd = (
                (1.0 - F.cosine_similarity(s_f2, t_f2, dim=1)).mean()
                + (1.0 - F.cosine_similarity(s_f3, t_f3, dim=1)).mean()
            )
            total = total + self.cfg.w_kd_r18 * l_kd
            stats["kd_r18"] = float(l_kd.item())

        stats["loss"] = float(total.item())
        if return_latent:
            return total, stats, z_t
        return total, stats

    def export_cpu_encoder(self, precision: str = "fp32") -> DeployedCPUEncoder:
        """Strip decoder, dynamics heads, and teacher; fuse RepDW branches for lean CPU runtime."""
        enc_copy = copy.deepcopy(self.encoder).to("cpu").eval()
        if isinstance(enc_copy, (RepDWCPUEncoder, PRISMRepDWCPUEncoder)):
            enc_copy.fuse_reparam()
        for p in enc_copy.parameters():
            p.requires_grad_(False)
        enc_copy = enc_copy.to(memory_format=torch.channels_last)
        out_cfg = copy.deepcopy(self.cfg)
        if isinstance(enc_copy, (RepDWCPUEncoder, PRISMRepDWCPUEncoder)):
            out_cfg.reparam_fused = True
        return DeployedCPUEncoder(enc_copy, out_cfg, precision=precision)


class DeployedCPUEncoder(nn.Module):
    """Production CPU-only visual compressor (ZERO decoder/aux weights, ZERO GPU VRAM)."""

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
        # Apply dynamic INT8 quantization on Linear layers if requested
        if precision == "int8":
            with contextlib.suppress(Exception):
                self.encoder = torch.ao.quantization.quantize_dynamic(
                    self.encoder, {nn.Linear}, dtype=torch.qint8
                )

    @torch.inference_mode()
    def encode(self, img_cpu: torch.Tensor, *, apply_transport_quant: bool = True) -> LatentPacket:
        """Encode (B, 3, H, W) CPU float32 image in [0, 1] -> compact LatentPacket on CPU."""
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
        """Encode CPU image directly to genuine packed wire payload (fp32/fp16/int8+scale)."""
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
        """Export this deployed encoder to OpenVINO 2026 IR + optional NNCF Static INT8."""
        from robot_intel.coflow.openvino_compressor import (
            OpenVINOExportConfig,
            export_to_openvino_ir,
        )

        ov_cfg = OpenVINOExportConfig(
            device=device,
            precision=precision,
            core_type=core_type,
            num_threads=num_threads,
        )
        return export_to_openvino_ir(
            self, output_dir, ov_cfg, calibration_images=calibration_images
        )

    def save_pretrained(self, save_dir: str | Path) -> Path:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "compressor_config.json").write_text(
            json.dumps(self.cfg.to_dict(), indent=2), encoding="utf-8"
        )
        torch.save(self.encoder.state_dict(), out / "cpu_encoder.pt")
        return out

    @classmethod
    def from_pretrained(cls, load_dir: str | Path, precision: str | None = None) -> DeployedCPUEncoder:
        src = Path(load_dir)
        cfg = CPUCompressorConfig.from_dict(
            json.loads((src / "compressor_config.json").read_text(encoding="utf-8"))
        )
        prec = precision or cfg.cpu_precision
        enc = build_raw_cpu_encoder(cfg, pretrained_r18=False)
        sd = torch.load(src / "cpu_encoder.pt", map_location="cpu", weights_only=True)
        enc.load_state_dict(sd)
        return cls(enc, cfg, precision=prec)


def build_raw_cpu_encoder(cfg: CPUCompressorConfig, pretrained_r18: bool = True) -> nn.Module:
    if cfg.arch == "tf_dct":
        return TrainingFreeDCTEncoder(cfg)
    if cfg.arch == "tf_haar":
        return TrainingFreeHaarEncoder(cfg)
    if cfg.arch == "tf_frozen_r18":
        return TrainingFreeFrozenR18Encoder(cfg, pretrained=pretrained_r18)
    if cfg.arch == "coflow_zip_v3":
        return PRISMRepDWCPUEncoder(cfg, deploy=cfg.reparam_fused)
    if cfg.arch == "coflow_zip_v2":
        return RepDWCPUEncoder(cfg, deploy=cfg.reparam_fused)
    if cfg.arch in ("naive_mse_ae", "coord_ae", "coflow_zip_nodec", "coflow_zip", "coflow_zip_kd", "coflow_zip_policy_kd"):
        return DWConvCPUEncoder(cfg)
    raise ValueError(f"Unknown CPU compressor arch: {cfg.arch}")


def train_policy_guided_cpu_compressor(
    comp_cfg: CPUCompressorConfig,
    teacher_ckpt_dir: str | Path,
    train_cfg: TrainCompressorConfig,
    output_dir: str | Path,
) -> tuple[DeployedCPUEncoder, dict[str, Any]]:
    """Distill a fast CPU DWConv encoder directly from a trained end-to-end CoFlow teacher's
    task-optimal visual geometry (kp_raw + global context) + asymmetric reconstruction & dynamics!

    Proves whether the 1.34 KB CPU bottleneck itself limits precision, or strictly Stage-A task alignment.
    """
    from robot_intel.coflow.model import CoFlowPolicy

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    device = torch.device(train_cfg.device if torch.cuda.is_available() else "cpu")

    teacher = CoFlowPolicy.from_pretrained(teacher_ckpt_dir, device=str(device)).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    ds = load_image_dataset(train_cfg.repo_id, train_cfg.image_key, resize_hw=train_cfg.resize_hw)
    model = AsymmetricCompressorModel(comp_cfg).to(device)
    # Lightweight linear readout bridges matching teacher's exact (kp_raw, kp_tok, glob_tok) — discarded after Stage A!
    kp_t_dim = teacher.vision_encoder.kp_dim
    d_t = teacher.config.d_model
    bridge_kp = nn.Linear(comp_cfg.flat_dim, kp_t_dim).to(device)
    bridge_kptok = nn.Linear(comp_cfg.flat_dim, d_t).to(device)
    bridge_glob = nn.Linear(comp_cfg.flat_dim, d_t).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad] + list(bridge_kp.parameters()) + list(bridge_kptok.parameters()) + list(bridge_glob.parameters())
    opt = torch.optim.AdamW(trainable, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_cfg.steps, eta_min=train_cfg.lr * 0.05)

    h_id = comp_cfg.inv_dyn_horizon
    anchors = np.array(
        [idx for ep, st in ds.ep_starts.items() for idx in range(st, max(st + 1, ds.ep_ends[ep] - h_id))],
        dtype=np.int64,
    )
    s_min, s_max = ds.states.min(dim=0).values, ds.states.max(dim=0).values
    a_min, a_max = ds.actions.min(dim=0).values, ds.actions.max(dim=0).values
    s_den = (s_max - s_min).clamp(min=1e-6)
    a_den = (a_max - a_min).clamp(min=1e-6)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    rng = np.random.default_rng(train_cfg.seed)
    act_off = np.arange(0, h_id, dtype=np.int64)[None, :]
    last_stats: dict[str, float] = {}
    model.train()

    for step in range(1, train_cfg.steps + 1):
        ch = rng.choice(anchors, size=train_cfg.batch_size, replace=True)
        img_t = ds.get_images(ch).to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
        img_n = ds.get_images(ch + h_id).to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
        st_t = (2.0 * (ds.states[ch] - s_min) / s_den - 1.0).to(device=device, non_blocking=True)
        ac_s = (2.0 * (ds.actions[ch[:, None] + act_off] - a_min) / a_den - 1.0).to(device=device, non_blocking=True)

        with torch.no_grad():
            t_in = teacher._preprocess_images(img_t.unsqueeze(1), training=False).squeeze(1)
            t_kptok, t_glob, t_kpraw = teacher.vision_encoder(t_in)

        # Align spatial crop geometry between teacher and student, then apply robustness aug
        s_in = t_in if t_in.shape[-2:] == img_t.shape[-2:] else F.interpolate(
            t_in, size=img_t.shape[-2:], mode="bilinear", align_corners=False
        )
        t_in_next = teacher._preprocess_images(img_n.unsqueeze(1), training=False).squeeze(1)
        s_next = t_in_next if t_in_next.shape[-2:] == img_n.shape[-2:] else F.interpolate(
            t_in_next, size=img_n.shape[-2:], mode="bilinear", align_corners=False
        )
        s_in, s_next = apply_stage_a_augmentation(s_in, s_next, train_cfg.aug)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(train_cfg.use_bf16 and device.type == "cuda")):
            base_loss, stats, z_t = model.compute_stage_a_loss(
                s_in, s_next, st_t, ac_s, return_latent=True
            )
            l_tkp = F.mse_loss(bridge_kp(z_t), t_kpraw)
            l_tkptok = F.mse_loss(bridge_kptok(z_t), t_kptok)
            l_tglob = F.mse_loss(bridge_glob(z_t), t_glob)
            loss = base_loss + 4.0 * l_tkp + 2.0 * l_tkptok + 2.0 * l_tglob
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        stats["tkp"] = float(l_tkp.item())
        stats["tglob"] = float(l_tglob.item())
        last_stats = stats
        if step == 1 or step % train_cfg.log_freq == 0 or step == train_cfg.steps:
            print(f"  [StageA policy_kd step {step}/{train_cfg.steps}] loss={loss.item():.4f} tkp={l_tkp.item():.5f} tglob={l_tglob.item():.5f}", flush=True)

    peak_gb = float(torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    deployed = model.export_cpu_encoder(precision=comp_cfg.cpu_precision)
    deployed.save_pretrained(out / "cpu_encoder")
    meta = {
        "arch": "coflow_zip_policy_kd",
        "training_free": False,
        "policy_guided_kd": True,
        "stage_a_steps": train_cfg.steps,
        "stage_a_wall_seconds": round(time.perf_counter() - t0, 2),
        "stage_a_peak_vram_gb": round(peak_gb, 4),
        "cpu_encoder_params": sum(p.numel() for p in deployed.encoder.parameters()),
        "raw_frame_bytes": comp_cfg.raw_frame_bytes(),
        "packet_bytes": comp_cfg.packet_bytes(),
        "compression_ratio": round(comp_cfg.compression_ratio(), 2),
        "latent_dtype": comp_cfg.latent_dtype,
        "final_stats": last_stats,
    }
    (out / "compressor_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return deployed, meta


def is_training_free_arch(arch: str) -> bool:
    return arch in ("tf_dct", "tf_haar", "tf_frozen_r18")


# ---------------------------------------------------------------------------
# Memory-Mapped Dataset Loader for Native 480x640 ALOHA + Fast Latent Caching
# ---------------------------------------------------------------------------
@dataclass
class MemmapImageDataset:
    """Zero-RAM-spike disk-backed uint8 image array (handles 23 GB native 480x640 ALOHA cleanly)."""

    images: np.ndarray            # (N, 3, H, W) uint8 memmap or torch.Tensor
    states: torch.Tensor          # (N, S) float32
    actions: torch.Tensor         # (N, A) float32
    episode_indices: torch.Tensor # (N,) int64
    ep_starts: dict[int, int]
    ep_ends: dict[int, int]

    def get_images(self, indices: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(self.images, torch.Tensor):
            idx = indices if isinstance(indices, torch.Tensor) else torch.from_numpy(indices)
            return self.images[idx]
        idx_np = indices.numpy() if isinstance(indices, torch.Tensor) else np.asarray(indices)
        return torch.from_numpy(np.array(self.images[idx_np], copy=True))


def load_image_dataset(
    repo_id: str,
    image_key: str,
    resize_hw: tuple[int, int] | None = None,
) -> MemmapImageDataset:
    """Use fast RAMDataset for <=240p, or uint8 memmap for huge native 480x640 datasets."""
    if resize_hw is not None and (resize_hw[0] * resize_hw[1] <= 240 * 320):
        ds = load_ram_dataset(repo_id, image_key, resize_hw=resize_hw)
        return MemmapImageDataset(
            images=ds.images,
            states=ds.states,
            actions=ds.actions,
            episode_indices=ds.episode_indices,
            ep_starts=ds.ep_starts,
            ep_ends=ds.ep_ends,
        )
    if repo_id == "lerobot/pusht":
        ds = load_ram_dataset(repo_id, image_key, resize_hw=resize_hw)
        return MemmapImageDataset(
            images=ds.images,
            states=ds.states,
            actions=ds.actions,
            episode_indices=ds.episode_indices,
            ep_starts=ds.ep_starts,
            ep_ends=ds.ep_ends,
        )

    slug = repo_id.replace("/", "__")
    size_tag = f"{resize_hw[0]}x{resize_hw[1]}" if resize_hw else "native"
    cache_dir = project_root() / ".cache" / "coflow_ram"
    cache_dir.mkdir(parents=True, exist_ok=True)
    npy_path = cache_dir / f"{slug}_{size_tag}_imgs.npy"
    meta_path = cache_dir / f"{slug}_{size_tag}_meta.pt"

    if npy_path.exists() and meta_path.exists():
        meta = torch.load(meta_path, map_location="cpu", weights_only=False)
        imgs_mm = np.load(str(npy_path), mmap_mode="r")
        return MemmapImageDataset(images=imgs_mm, **meta)

    ds_root = local_dataset_root(repo_id)
    if ds_root is None:
        raise FileNotFoundError(f"Dataset {repo_id} not cached locally.")

    pq_files = sorted((ds_root / "data").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in pq_files], ignore_index=True)
    states_np = np.stack([np.asarray(x, dtype=np.float32) for x in df["observation.state"].tolist()], axis=0)
    actions_np = np.stack([np.asarray(x, dtype=np.float32) for x in df["action"].tolist()], axis=0)
    ep_idx_np = df["episode_index"].to_numpy(dtype=np.int64)
    n_frames = len(df)

    vid_files = sorted((ds_root / "videos" / image_key).rglob("*.mp4"))
    # Probe first frame shape
    with av.open(str(vid_files[0])) as c0:
        f0 = next(c0.decode(video=0)).to_ndarray(format="rgb24")
        h0, w0 = (resize_hw[0], resize_hw[1]) if resize_hw else (f0.shape[0], f0.shape[1])

    mm = np.lib.format.open_memmap(
        str(npy_path), mode="w+", dtype=np.uint8, shape=(n_frames, 3, h0, w0)
    )
    cursor = 0
    for vf in vid_files:
        with av.open(str(vf)) as container:
            container.streams.video[0].thread_type = "AUTO"
            for frame in container.decode(video=0):
                if cursor >= n_frames:
                    break
                arr = frame.to_ndarray(format="rgb24")
                if arr.shape[0] != h0 or arr.shape[1] != w0:
                    arr = cv2.resize(arr, (w0, h0), interpolation=cv2.INTER_AREA)
                mm[cursor] = np.transpose(arr, (2, 0, 1))
                cursor += 1
    mm.flush()
    del mm

    if cursor < n_frames:
        states_np = states_np[:cursor]
        actions_np = actions_np[:cursor]
        ep_idx_np = ep_idx_np[:cursor]

    ep_starts, ep_ends = {}, {}
    for ep in np.unique(ep_idx_np):
        pos = np.where(ep_idx_np == ep)[0]
        ep_starts[int(ep)] = int(pos[0])
        ep_ends[int(ep)] = int(pos[-1]) + 1

    meta = {
        "states": torch.from_numpy(states_np).contiguous(),
        "actions": torch.from_numpy(actions_np).contiguous(),
        "episode_indices": torch.from_numpy(ep_idx_np).contiguous(),
        "ep_starts": ep_starts,
        "ep_ends": ep_ends,
    }
    torch.save(meta, meta_path)
    imgs_mm = np.load(str(npy_path), mmap_mode="r")
    return MemmapImageDataset(images=imgs_mm, **meta)


# ---------------------------------------------------------------------------
# Stage-A Trainer & Dataset Latent Encoder
# ---------------------------------------------------------------------------
@dataclass
class TrainCompressorConfig:
    repo_id: str = "lerobot/pusht"
    image_key: str = "observation.image"
    resize_hw: tuple[int, int] | None = None
    seed: int = 42
    steps: int = 4_000
    batch_size: int = 64
    lr: float = 5e-4
    weight_decay: float = 1e-4
    use_bf16: bool = True
    device: str = "cuda"  # Stage A can train fast on GPU, then exports CPU-only encoder!
    log_freq: int = 1000
    aug: CompressorAugConfig = field(default_factory=CompressorAugConfig)
    checkpoint_every: int = 0
    resume: bool = False


def build_or_train_cpu_compressor(
    comp_cfg: CPUCompressorConfig,
    train_cfg: TrainCompressorConfig,
    output_dir: str | Path,
) -> tuple[DeployedCPUEncoder, dict[str, Any]]:
    """Build a training-free CPU compressor OR run Stage-A asymmetric pretraining & strip decoder."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)

    ds = load_image_dataset(train_cfg.repo_id, train_cfg.image_key, resize_hw=train_cfg.resize_hw)
    n_frames = len(ds.states)

    if is_training_free_arch(comp_cfg.arch):
        enc = build_raw_cpu_encoder(comp_cfg, pretrained_r18=True)
        if isinstance(enc, TrainingFreeFrozenR18Encoder):
            # Fit lightweight PCA + salience channels on 384 evenly-spaced frames (zero backprop!)
            sample_idx = np.linspace(0, n_frames - 1, num=min(384, n_frames), dtype=np.int64)
            sample_imgs = ds.get_images(sample_idx)
            fit_dev = "cuda" if (train_cfg.device == "cuda" and torch.cuda.is_available()) else "cpu"
            enc = enc.to(fit_dev)
            enc.fit_pca_subspace(sample_imgs)
            enc = enc.to("cpu")
        deployed = DeployedCPUEncoder(enc, comp_cfg, precision=comp_cfg.cpu_precision)
        deployed.save_pretrained(out / "cpu_encoder")
        meta = {
            "arch": comp_cfg.arch,
            "training_free": True,
            "stage_a_wall_seconds": round(time.perf_counter() - t0, 2),
            "stage_a_peak_vram_gb": 0.0,
            "cpu_encoder_params": sum(p.numel() for p in deployed.encoder.parameters()),
            "raw_frame_bytes": comp_cfg.raw_frame_bytes(),
            "packet_bytes": comp_cfg.packet_bytes(),
            "compression_ratio": round(comp_cfg.compression_ratio(), 2),
            "latent_dtype": comp_cfg.latent_dtype,
        }
        (out / "compressor_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return deployed, meta

    # Learned Asymmetric Stage-A Training
    device = torch.device(train_cfg.device if torch.cuda.is_available() else "cpu")
    model = AsymmetricCompressorModel(comp_cfg).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    def lr_fn(s: int) -> float:
        warm = min(300, max(1, train_cfg.steps // 10))
        if s < warm:
            return float(s + 1) / float(warm)
        prog = float(s - warm) / float(max(1, train_cfg.steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)

    # Precompute valid anchors with room for inv_dyn_horizon
    h_id = comp_cfg.inv_dyn_horizon
    anchors = np.array(
        [
            idx
            for ep, st in ds.ep_starts.items()
            for idx in range(st, max(st + 1, ds.ep_ends[ep] - h_id))
        ],
        dtype=np.int64,
    )
    # Normalize states & actions for well-conditioned dynamics losses
    s_min, s_max = ds.states.min(dim=0).values, ds.states.max(dim=0).values
    a_min, a_max = ds.actions.min(dim=0).values, ds.actions.max(dim=0).values
    s_den = (s_max - s_min).clamp(min=1e-6)
    a_den = (a_max - a_min).clamp(min=1e-6)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    rng = np.random.default_rng(train_cfg.seed)
    act_offsets = np.arange(0, h_id, dtype=np.int64)[None, :]
    last_stats: dict[str, float] = {}
    start_step = 1
    state_ckpt = out / "stage_a_train_state.pt"
    if train_cfg.resume and state_ckpt.exists():
        st_blob = torch.load(state_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st_blob["model"])
        optimizer.load_state_dict(st_blob["optimizer"])
        scheduler.load_state_dict(st_blob["scheduler"])
        start_step = int(st_blob["step"]) + 1
        print(f"  [StageA RESUME] Resuming {comp_cfg.arch} from step {start_step}", flush=True)

    model.train()
    for step in range(start_step, train_cfg.steps + 1):
        chosen = rng.choice(anchors, size=train_cfg.batch_size, replace=True)
        next_idx = chosen + h_id
        act_idx = chosen[:, None] + act_offsets

        img_t = ds.get_images(chosen).to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
        img_n = ds.get_images(next_idx).to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
        st_t = 2.0 * (ds.states[chosen] - s_min) / s_den - 1.0
        ac_s = 2.0 * (ds.actions[act_idx] - a_min) / a_den - 1.0
        st_t = st_t.to(device=device, non_blocking=True)
        ac_s = ac_s.to(device=device, non_blocking=True)

        # Photometric, sensor-noise, and matched spatial-jitter augmentation for HIL robustness
        img_t, img_n = apply_stage_a_augmentation(img_t, img_n, train_cfg.aug)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(train_cfg.use_bf16 and device.type == "cuda")):
            loss, stats = model.compute_stage_a_loss(img_t, img_n, st_t, ac_s)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        last_stats = stats

        if train_cfg.checkpoint_every > 0 and step % train_cfg.checkpoint_every == 0 and step < train_cfg.steps:
            tmp_ckpt = state_ckpt.with_suffix(".pt.tmp")
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, state_ckpt)

        if step == 1 or step % train_cfg.log_freq == 0 or step == train_cfg.steps:
            print(
                f"  [StageA {comp_cfg.arch} step {step}/{train_cfg.steps}] "
                + " ".join(f"{k}={v:.4f}" for k, v in stats.items()),
                flush=True,
            )

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    )
    total_stage_a_params = sum(p.numel() for p in model.parameters())
    deployed = model.export_cpu_encoder(precision=comp_cfg.cpu_precision)
    deployed.save_pretrained(out / "cpu_encoder")

    meta = {
        "arch": comp_cfg.arch,
        "training_free": False,
        "stage_a_steps": train_cfg.steps,
        "stage_a_wall_seconds": round(time.perf_counter() - t0, 2),
        "stage_a_peak_vram_gb": round(peak_vram_gb, 4),
        "stage_a_total_params": total_stage_a_params,
        "cpu_encoder_params": sum(p.numel() for p in deployed.encoder.parameters()),
        "discarded_params": total_stage_a_params - sum(p.numel() for p in deployed.encoder.parameters()),
        "final_stats": last_stats,
        "raw_frame_bytes": comp_cfg.raw_frame_bytes(),
        "packet_bytes": comp_cfg.packet_bytes(),
        "compression_ratio": round(comp_cfg.compression_ratio(), 2),
        "latent_dtype": comp_cfg.latent_dtype,
    }
    (out / "compressor_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return deployed, meta


@dataclass
class CompressedLatentDataset:
    """Tiny RAM-resident compressed latent dataset (~15-35 MB for 25k 480x640 frames!)."""

    latents_flat: torch.Tensor     # (N, flat_dim) float16 or int8
    latents_scale: torch.Tensor | None  # (N, 1) float16 if int8 else None
    states: torch.Tensor           # (N, S) float32
    actions: torch.Tensor          # (N, A) float32
    episode_indices: torch.Tensor  # (N,) int64
    ep_starts: dict[int, int]
    ep_ends: dict[int, int]
    compressor_cfg: CPUCompressorConfig
    encode_wall_seconds: float
    encode_fps: float
    compressed_ram_mb: float

    def fetch_latents(self, idx_t: torch.Tensor, device: torch.device) -> torch.Tensor:
        if self.latents_scale is not None:
            q = self.latents_flat[idx_t].to(device=device, non_blocking=True)
            sc = self.latents_scale[idx_t].to(device=device, non_blocking=True)
            return dequantize_flat_int8(q, sc)
        return self.latents_flat[idx_t].to(device=device, dtype=torch.float32, non_blocking=True)


@torch.inference_mode()
def encode_dataset_with_cpu_compressor(
    deployed: DeployedCPUEncoder,
    repo_id: str,
    image_key: str,
    resize_hw: tuple[int, int] | None,
    cache_path: str | Path | None = None,
    batch_size: int = 64,
    encode_on_gpu_if_avail: bool = False,
) -> CompressedLatentDataset:
    """Compress every frame of the dataset into a tiny latent tensor (~30 MB vs 23 GB!)."""
    if cache_path is not None and Path(cache_path).exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        blob["compressor_cfg"] = CPUCompressorConfig.from_dict(blob["compressor_cfg"])
        return CompressedLatentDataset(**blob)

    ds = load_image_dataset(repo_id, image_key, resize_hw=resize_hw)
    n = len(ds.states)
    cfg = deployed.cfg
    torch.set_num_threads(cfg.cpu_threads)

    # Optionally accelerate one-time offline bulk dataset pre-encoding on GPU while keeping exact numerical match
    # (Runtime inference ALWAYS runs on CPU!)
    use_gpu = encode_on_gpu_if_avail and torch.cuda.is_available() and deployed.precision != "int8"
    enc_mod = copy.deepcopy(deployed.encoder).to("cuda").eval() if use_gpu else deployed.encoder

    t0 = time.perf_counter()
    flats: list[torch.Tensor] = []
    for i in range(0, n, batch_size):
        idx = np.arange(i, min(n, i + batch_size), dtype=np.int64)
        imgs = ds.get_images(idx).to(dtype=torch.float32) / 255.0
        if use_gpu:
            pkt = enc_mod(imgs.to("cuda"))
            flat = pkt.to_flat().to("cpu", dtype=torch.float32)
        else:
            pkt = deployed.encode(imgs, apply_transport_quant=False)
            flat = pkt.to_flat().to(torch.float32)
        flats.append(flat)
    wall = time.perf_counter() - t0
    all_flat = torch.cat(flats, dim=0).contiguous()  # (N, flat_dim)

    if cfg.latent_dtype == "int8":
        lat_t, lat_sc = quantize_flat_int8(all_flat)
        ram_bytes = lat_t.numel() * lat_t.element_size() + lat_sc.numel() * lat_sc.element_size()
    elif cfg.latent_dtype == "fp16":
        lat_t, lat_sc = all_flat.to(torch.float16), None
        ram_bytes = lat_t.numel() * lat_t.element_size()
    else:
        lat_t, lat_sc = all_flat.to(torch.float32), None
        ram_bytes = lat_t.numel() * lat_t.element_size()

    if use_gpu:
        del enc_mod
        torch.cuda.empty_cache()

    res = CompressedLatentDataset(
        latents_flat=lat_t,
        latents_scale=lat_sc,
        states=ds.states,
        actions=ds.actions,
        episode_indices=ds.episode_indices,
        ep_starts=ds.ep_starts,
        ep_ends=ds.ep_ends,
        compressor_cfg=cfg,
        encode_wall_seconds=round(wall, 3),
        encode_fps=round(n / max(1e-6, wall), 1),
        compressed_ram_mb=round(ram_bytes / 1e6, 2),
    )
    if cache_path is not None:
        p = Path(cache_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        save_blob = asdict(res)
        save_blob["compressor_cfg"] = cfg.to_dict()
        torch.save(save_blob, p)
    return res
