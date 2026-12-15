"""Intra-frame wire quantization (fp32/fp16/int8/int4) and QAT straight-through estimation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from reflex_flow.coflow.core.types import PackedLatentWire


def quant_dequant_int8(x: torch.Tensor) -> torch.Tensor:
    """Symmetric per-sample int8 quantization roundtrip."""
    orig_shape = x.shape
    xf = x.reshape(orig_shape[0], -1).to(torch.float32)
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.round(xf / scale).clamp(-127, 127).to(torch.int8)
    return (q.to(torch.float32) * scale).reshape(orig_shape)


def quantize_flat_int8(flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a flat latent tensor (..., D) to (int8, fp16 scale)."""
    orig = flat.shape
    xf = flat.reshape(-1, orig[-1]).to(torch.float32)
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.round(xf / scale).clamp(-127, 127).to(torch.int8)
    return q.reshape(orig), scale.to(torch.float16).reshape(orig[:-1] + (1,))


def dequantize_flat_int8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize an int8 latent tensor back to float32."""
    return q.to(torch.float32) * scale.to(torch.float32)


def quantize_flat_int4(flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a flat latent tensor (..., D) into signed int4 [-7, 7] nibbles and an fp16 scale."""
    orig = flat.shape
    dim = orig[-1]
    xf = flat.reshape(-1, dim).to(torch.float32)
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
    q = torch.round(xf / scale).clamp(-7, 7).to(torch.int16) + 8
    if dim % 2 == 1:
        q = F.pad(q, (0, 1), value=8)
    lo = q[:, 0::2].to(torch.uint8)
    hi = q[:, 1::2].to(torch.uint8)
    packed = (lo | (hi << 4)).contiguous()
    return packed.reshape(orig[:-1] + (packed.shape[-1],)), scale.to(torch.float16).reshape(orig[:-1] + (1,))


def dequantize_flat_int4(packed: torch.Tensor, scale: torch.Tensor, dim: int) -> torch.Tensor:
    """Unpack signed int4 nibbles back to float32 with last dimension `dim`."""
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


def ste_quantize_wire(flat: torch.Tensor, dtype: str) -> torch.Tensor:
    """Apply straight-through quantization noise matching wire precision during training."""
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


def pack_flat_wire(flat: torch.Tensor, dtype: str) -> PackedLatentWire:
    """Pack a flat float latent (B, D) into a PackedLatentWire."""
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
    """Transfer a sequence of packed wires along dim=1 and dequantize on device."""
    dtype = wires[0].dtype
    stacked_p = torch.stack([w.payload for w in wires], dim=1)
    p_dev = stacked_p.to(device=device, non_blocking=non_blocking)
    if dtype == "int8":
        stacked_s = torch.stack([w.scale for w in wires if w.scale is not None], dim=1)
        s_dev = stacked_s.to(device=device, non_blocking=non_blocking)
        return dequantize_flat_int8(p_dev, s_dev)
    return p_dev.to(torch.float32)


class IntraWireCodec:
    """Stateless per-frame wire codec implementing the WireCodec protocol."""

    def __init__(self, dtype: str = "int8") -> None:
        self.dtype = dtype
        self.frames: int = 0
        self.total_wire_bytes: int = 0

    def reset(self) -> None:
        return None

    def clear_telemetry(self) -> None:
        self.frames = 0
        self.total_wire_bytes = 0

    def encode_latent(
        self,
        flat_z: torch.Tensor,
        *,
        img_cpu: torch.Tensor | None = None,
        pin_memory: bool = False,
    ) -> PackedLatentWire:
        del img_cpu
        wire = pack_flat_wire(flat_z.detach().to(device="cpu", dtype=torch.float32), self.dtype)
        self.frames += 1
        self.total_wire_bytes += wire.wire_bytes()
        return wire.pin_memory() if pin_memory else wire

    def decode_wire_to_device(
        self,
        wire: PackedLatentWire,
        device: torch.device,
        *,
        non_blocking: bool = True,
    ) -> torch.Tensor:
        return wire.unpack_to_device(device, non_blocking=non_blocking)

    def stats(self) -> dict[str, Any]:
        return {
            "frames": self.frames,
            "mean_wire_bytes": round(self.total_wire_bytes / max(1, self.frames), 1),
        }
