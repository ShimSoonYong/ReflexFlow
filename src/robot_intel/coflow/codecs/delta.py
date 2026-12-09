"""Predictive I/P-frame temporal delta wire codec (DeltaCodec)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from robot_intel.coflow.codecs.wire import (
    dequantize_flat_int4,
    dequantize_flat_int8,
    quantize_flat_int4,
    quantize_flat_int8,
)
from robot_intel.coflow.core.types import PackedLatentWire


class PredictiveDeltaWireCodec:
    """Stateful I/P-frame temporal residual codec implementing the WireCodec protocol.

    Emits full int8 I-frames every `gop_size` frames (or upon exceeding `refresh_linf`),
    and nibble-packed int4 (or int8) P-frame residuals relative to the synchronized
    reconstructed reference state in between.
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

    def _record_correlation(self, z_prev: torch.Tensor, z_cur: torch.Tensor) -> None:
        z0 = z_prev.reshape(-1)
        z1 = z_cur.reshape(-1)
        v0 = float(z1.var().item())
        vd = float((z1 - z0).var().item())
        if v0 <= 1e-8:
            return
        self.var_z_samples.append(v0)
        self.var_dz_samples.append(vd)
        zc0 = z0 - z0.mean()
        zc1 = z1 - z1.mean()
        denom = float(zc0.norm().item() * zc1.norm().item())
        if denom > 1e-8:
            self.corr_samples.append(float(torch.dot(zc0, zc1).item() / denom))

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

        if self._enc_ref is not None:
            self._record_correlation(self._enc_ref, z)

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
        self,
        wire: PackedLatentWire,
        device: torch.device,
        *,
        non_blocking: bool = True,
    ) -> torch.Tensor:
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
        out = wire.unpack_to_device(device, non_blocking=non_blocking)
        self._dec_ref = out
        return out

    def stats(self) -> dict[str, Any]:
        total = max(1, self.i_frames + self.p_frames + self.skip_frames)
        mean_rho = float(np.mean(self.corr_samples)) if self.corr_samples else 0.0
        mean_vz = float(np.mean(self.var_z_samples)) if self.var_z_samples else 0.0
        mean_vd = float(np.mean(self.var_dz_samples)) if self.var_dz_samples else 0.0
        snr_gain_db = (
            float(10.0 * math.log10(max(1e-9, mean_vz / max(1e-9, mean_vd))))
            if mean_vz > 0 and mean_vd > 0
            else 0.0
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
