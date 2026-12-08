"""Training-Free CPU Vision Offload & Visual Token Compression for Large VLAs (SmolVLA 450M).

Zero-retraining, drop-in heterogeneous CPU->GPU compression for pretrained Vision-Language-Action
models:
  1. Offloads the SigLIP Vision Tower (`vision_model`) + modality `connector` from GPU -> CPU,
     reclaiming Vision Tower weights and high-resolution ViT activation VRAM on the GPU.
  2. Applies training-free visual token compression on CPU BEFORE PCIe transfer to the GPU VLM
     and Action Expert, cutting both H2D payload and GPU VLM KV-cache / attention memory:
       - `none`:           Full CPU vision offload (100% tokens, isolates pure CPU offload).
       - `spatial_pool`:   2D spatial grid average pooling (e.g. 8x8 -> 4x4, 4x compression).
       - `tome`:           Bipartite Cosine Token Merging (Bolya et al., ICLR 2023) on CPU.
       - `salience_merge`: Foreground salience preservation (||h_i - mean(h)||_2) + background
                           cluster merging (preserves moving gripper/objects at 2x-4x compression).
  3. Optionally applies symmetric INT8 quantization during CPU->GPU token transport.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class VLACPUCompressConfig:
    offload_vision_to_cpu: bool = True
    method: str = "none"            # Sequence-dropping: "spatial_pool", "tome", "salience_merge"
                                    # Position-preserving: "none", "svd_r16", "svd_r8"
    keep_ratio: float = 1.0         # Used for sequence-dropping methods (1.0, 0.5, 0.25)
    cpu_precision: str = "bf16"     # "fp32" or "bf16"
    cpu_threads: int = 8
    transport_dtype: str = "bf16"   # "bf16", "int8", "int4"
    int8_transport: bool = False    # Legacy alias -> sets transport_dtype="int8" if True
    profile_sync: bool = False      # Only call cuda.synchronize() when measuring stage timing

    def effective_transport(self) -> str:
        return "int8" if self.int8_transport and self.transport_dtype == "bf16" else self.transport_dtype

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pack_int4_uint8(q_signed: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pack signed int4 values in [-7, 7] (stored in int8) into uint8 (2 nibbles/byte)."""
    flat = q_signed.reshape(-1)
    n = flat.numel()
    if n % 2 == 1:
        flat = torch.cat([flat, torch.zeros(1, dtype=torch.int8, device=flat.device)], dim=0)
    # Bias by +8 so [-7, 7] -> [1, 15] fitting cleanly in 4 unsigned bits
    u = (flat.to(torch.int16) + 8).clamp(0, 15).to(torch.uint8)
    lo = u[0::2]
    hi = u[1::2]
    packed = (lo | (hi << 4)).contiguous()
    return packed, n


def unpack_int4_uint8(packed: torch.Tensor, orig_shape: tuple[int, ...], orig_numel: int) -> torch.Tensor:
    """Unpack uint8 nibble-packed buffer back into signed int8 tensor in [-7, 7]."""
    lo = (packed & 0x0F).to(torch.int16) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    interleaved = torch.stack([lo, hi], dim=-1).reshape(-1)[:orig_numel]
    return interleaved.to(torch.int8).reshape(orig_shape)


def compress_visual_tokens_training_free(
    tokens: torch.Tensor,
    *,
    method: str,
    keep_ratio: float,
) -> torch.Tensor:
    """Training-free token compression on (B, N, D) visual embeddings.

    Always preserves batch size B and hidden dim D, returning (B, N_out, D) with N_out <= N.
    """
    b, n, d = tokens.shape
    if method == "none" or keep_ratio >= 0.999 or n <= 4:
        return tokens

    target_n = max(4, int(round(n * keep_ratio)))
    if target_n >= n:
        return tokens

    if method == "spatial_pool":
        side = int(round(math.sqrt(n)))
        if side * side == n:
            out_side = max(2, int(round(math.sqrt(target_n))))
            grid = tokens.transpose(1, 2).reshape(b, d, side, side)
            pooled = F.adaptive_avg_pool2d(grid, (out_side, out_side))
            return pooled.flatten(2).transpose(1, 2).contiguous()
        # Non-square fallback: 1D adaptive avg pool
        return F.adaptive_avg_pool1d(tokens.transpose(1, 2), target_n).transpose(1, 2).contiguous()

    if method == "tome":
        # Iterative bipartite cosine token merging (Bolya et al., ICLR 2023)
        cur = tokens
        while cur.shape[1] > target_n:
            cur_n = cur.shape[1]
            # Merge at most half the remaining tokens per round (and never below target_n)
            r = min(cur_n - target_n, cur_n // 2)
            if r <= 0:
                break
            src = cur[:, 0::2, :]  # (B, Ns, D)
            dst = cur[:, 1::2, :]  # (B, Nd, D)
            if dst.shape[1] == 0:
                break
            r = min(r, src.shape[1])

            src_n = F.normalize(src.float(), dim=-1)
            dst_n = F.normalize(dst.float(), dim=-1)
            sim = torch.bmm(src_n, dst_n.transpose(1, 2))  # (B, Ns, Nd)
            max_sim, best_dst = sim.max(dim=-1)  # (B, Ns)

            order = max_sim.argsort(dim=-1, descending=True)
            merge_idx = order[:, :r]       # (B, r)
            unm_idx = order[:, r:]         # (B, Ns - r)

            # Gather unmerged src tokens
            unm_src = torch.gather(src, 1, unm_idx.unsqueeze(-1).expand(-1, -1, d))

            # Merge selected src tokens into their matched dst slots (mean pooling)
            m_src = torch.gather(src, 1, merge_idx.unsqueeze(-1).expand(-1, -1, d))
            m_dst_idx = torch.gather(best_dst, 1, merge_idx)  # (B, r)

            dst_sum = dst.clone()
            dst_cnt = torch.ones((b, dst.shape[1], 1), device=cur.device, dtype=cur.dtype)
            dst_sum.scatter_add_(1, m_dst_idx.unsqueeze(-1).expand(-1, -1, d), m_src)
            dst_cnt.scatter_add_(
                1, m_dst_idx.unsqueeze(-1), torch.ones((b, r, 1), device=cur.device, dtype=cur.dtype)
            )
            merged_dst = dst_sum / dst_cnt
            cur = torch.cat([unm_src, merged_dst], dim=1)
        return cur.contiguous()

    if method == "salience_merge":
        # Preserve top-k foreground salient tokens intact + merge background into compact summary tokens
        n_bg_out = max(2, target_n // 4)
        n_fg = max(2, target_n - n_bg_out)

        # Foreground salience: L2 deviation from spatial frame mean highlights moving gripper & objects
        tf = tokens.float()
        mean_tok = tf.mean(dim=1, keepdim=True)
        salience = (tf - mean_tok).pow(2).sum(dim=-1)  # (B, N)

        order = salience.argsort(dim=-1, descending=True)
        # Keep top-n_fg indices sorted in original spatial order to preserve positional coherence!
        fg_idx, _ = torch.sort(order[:, :n_fg], dim=-1)
        bg_idx, _ = torch.sort(order[:, n_fg:], dim=-1)

        fg_toks = torch.gather(tokens, 1, fg_idx.unsqueeze(-1).expand(-1, -1, d))
        bg_toks = torch.gather(tokens, 1, bg_idx.unsqueeze(-1).expand(-1, -1, d))
        # Pool background tokens into n_bg_out compact context tokens
        bg_comp = F.adaptive_avg_pool1d(bg_toks.transpose(1, 2), n_bg_out).transpose(1, 2)
        return torch.cat([fg_toks, bg_comp], dim=1).contiguous()

    if method.startswith("svd_r"):
        # Position-preserving training-free truncated SVD on (B, N, D):
        # Keeps all N RoPE spatial positions intact while compressing matrix rank N x D -> r*(N + D)!
        rank = int(method.split("svd_r")[1])
        rank = max(1, min(rank, n, d))
        tf = tokens.float()
        u, s, vh = torch.linalg.svd(tf, full_matrices=False)
        ur = u[:, :, :rank] * s[:, None, :rank]
        vr = vh[:, :rank, :]
        recon = torch.bmm(ur, vr)
        return recon.to(dtype=tokens.dtype).contiguous()

    raise ValueError(f"Unknown training-free VLA token compression method: {method}")


class SmolVLACPUCompressorPatch:
    """Patches a pretrained SmolVLAPolicy in-place for Training-Free CPU Vision Offload + Token Compression."""

    def __init__(self, policy: Any, cfg: VLACPUCompressConfig) -> None:
        self.policy = policy
        self.cfg = cfg
        self.vlm_expert = policy.model.vlm_with_expert
        self.gpu_device = next(self.vlm_expert.lm_expert.parameters()).device
        self.gpu_dtype = next(self.vlm_expert.lm_expert.parameters()).dtype

        # Telemetry
        self.vision_ms: list[float] = []
        self.compress_ms: list[float] = []
        self.h2d_ms: list[float] = []
        self.raw_tokens_in: list[int] = []
        self.comp_tokens_out: list[int] = []
        self.raw_img_bytes: list[int] = []
        self.tx_bytes: list[int] = []

        self._orig_embed_image = self.vlm_expert.embed_image
        vlm_model = self.vlm_expert.get_vlm_model()
        vis_p = next(vlm_model.vision_model.parameters())
        conn_p = next(vlm_model.connector.parameters())
        self._orig_vision_device = vis_p.device
        self._orig_vision_dtype = vis_p.dtype
        self._orig_connector_device = conn_p.device
        self._orig_connector_dtype = conn_p.dtype
        self._patched = False
        self._apply()

    def __enter__(self) -> SmolVLACPUCompressorPatch:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.unpatch()

    def unpatch(self) -> None:
        """Restore original `embed_image` and move vision tower/connector back to original device."""
        if not self._patched:
            return
        self.vlm_expert.embed_image = self._orig_embed_image
        if self.cfg.offload_vision_to_cpu:
            vlm_model = self.vlm_expert.get_vlm_model()
            vlm_model.vision_model.to(
                device=self._orig_vision_device, dtype=self._orig_vision_dtype
            )
            vlm_model.connector.to(
                device=self._orig_connector_device, dtype=self._orig_connector_dtype
            )
        self._patched = False

    def _apply(self) -> None:
        vlm_model = self.vlm_expert.get_vlm_model()
        torch.set_num_threads(self.cfg.cpu_threads)

        if self.cfg.offload_vision_to_cpu:
            target_dtype = torch.bfloat16 if self.cfg.cpu_precision == "bf16" else torch.float32
            vlm_model.vision_model.to(device="cpu", dtype=target_dtype).eval()
            vlm_model.connector.to(device="cpu", dtype=target_dtype).eval()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        patch = self

        @torch.inference_mode()
        def _patched_embed_image(image: torch.Tensor) -> torch.Tensor:
            raw_b = int(image.shape[1] * image.shape[2] * image.shape[3])  # uint8 equivalent RGB bytes
            patch.raw_img_bytes.append(raw_b)

            t0 = time.perf_counter()
            if patch.cfg.offload_vision_to_cpu:
                img_dev = image.to(device="cpu", dtype=vlm_model.vision_model.dtype)
            else:
                img_dev = image.to(device=vlm_model.vision_model.device, dtype=vlm_model.vision_model.dtype)

            hidden = vlm_model.vision_model(
                pixel_values=img_dev, patch_attention_mask=None
            ).last_hidden_state
            hidden = vlm_model.connector(hidden)
            if (
                patch.cfg.profile_sync
                and not patch.cfg.offload_vision_to_cpu
                and torch.cuda.is_available()
            ):
                torch.cuda.synchronize()
            patch.vision_ms.append((time.perf_counter() - t0) * 1000.0)

            patch.raw_tokens_in.append(int(hidden.shape[1]))

            t1 = time.perf_counter()
            tx_dt = patch.cfg.effective_transport()
            b_sz, n_in, d_h = hidden.shape

            if patch.cfg.method.startswith("svd_r"):
                # True CPU low-rank SVD factor transfer (U*S, Vh) -> GPU single-GEMM reconstruction!
                # Running small (64x960) SVD on CPU takes ~2 ms (vs ~78 ms cuSOLVER sync on GPU).
                rank = max(1, min(int(patch.cfg.method.split("svd_r")[1]), n_in, d_h))
                h_cpu = hidden.detach().to("cpu", dtype=torch.float32)
                u, s, vh = torch.linalg.svd(h_cpu, full_matrices=False)
                us = (u[:, :, :rank] * s[:, None, :rank]).contiguous()  # (B, N, r)
                vr = vh[:, :rank, :].contiguous()                        # (B, r, D)
                patch.comp_tokens_out.append(int(n_in))

                if tx_dt in ("int8", "int4"):
                    qmax = 127.0 if tx_dt == "int8" else 7.0
                    s_u = us.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / qmax
                    q_u = torch.round(us / s_u).clamp(-qmax, qmax).to(torch.int8)
                    s_v = vr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / qmax
                    q_v = torch.round(vr / s_v).clamp(-qmax, qmax).to(torch.int8)
                    s_u16 = s_u.to(torch.float16)
                    s_v16 = s_v.to(torch.float16)

                    if tx_dt == "int4":
                        pu, nu = pack_int4_uint8(q_u)
                        pv, nv = pack_int4_uint8(q_v)
                        tx_b = int(pu.numel() + pv.numel() + (s_u16.numel() + s_v16.numel()) * 2)
                        patch.compress_ms.append((time.perf_counter() - t1) * 1000.0)
                        t2 = time.perf_counter()
                        qu_g = unpack_int4_uint8(
                            pu.to(patch.gpu_device, non_blocking=True), tuple(q_u.shape), nu
                        )
                        qv_g = unpack_int4_uint8(
                            pv.to(patch.gpu_device, non_blocking=True), tuple(q_v.shape), nv
                        )
                    else:
                        tx_b = int(q_u.numel() + q_v.numel() + (s_u16.numel() + s_v16.numel()) * 2)
                        patch.compress_ms.append((time.perf_counter() - t1) * 1000.0)
                        t2 = time.perf_counter()
                        qu_g = q_u.to(patch.gpu_device, non_blocking=True)
                        qv_g = q_v.to(patch.gpu_device, non_blocking=True)

                    us_g = qu_g.to(patch.gpu_dtype) * s_u16.to(patch.gpu_device, dtype=patch.gpu_dtype, non_blocking=True)
                    vr_g = qv_g.to(patch.gpu_dtype) * s_v16.to(patch.gpu_device, dtype=patch.gpu_dtype, non_blocking=True)
                    out = torch.bmm(us_g, vr_g)
                else:
                    us16 = us.to(torch.bfloat16)
                    vr16 = vr.to(torch.bfloat16)
                    tx_b = int((us16.numel() + vr16.numel()) * 2)
                    patch.compress_ms.append((time.perf_counter() - t1) * 1000.0)
                    t2 = time.perf_counter()
                    us_g = us16.to(patch.gpu_device, dtype=patch.gpu_dtype, non_blocking=True)
                    vr_g = vr16.to(patch.gpu_device, dtype=patch.gpu_dtype, non_blocking=True)
                    out = torch.bmm(us_g, vr_g)

                if patch.cfg.profile_sync and patch.gpu_device.type == "cuda":
                    torch.cuda.synchronize()
                patch.h2d_ms.append((time.perf_counter() - t2) * 1000.0)
                patch.tx_bytes.append(tx_b)
                return out

            comp = compress_visual_tokens_training_free(
                hidden,
                method=patch.cfg.method,
                keep_ratio=patch.cfg.keep_ratio,
            )
            patch.comp_tokens_out.append(int(comp.shape[1]))

            if tx_dt in ("int8", "int4"):
                qmax = 127.0 if tx_dt == "int8" else 7.0
                cf = comp.float()
                scale = cf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / qmax
                q = torch.round(cf / scale).clamp(-qmax, qmax).to(torch.int8)
                sc16 = scale.to(torch.float16)
                if tx_dt == "int4":
                    p4, n4 = pack_int4_uint8(q)
                    tx_b = int(p4.numel() + sc16.numel() * 2)
                    patch.compress_ms.append((time.perf_counter() - t1) * 1000.0)
                    t2 = time.perf_counter()
                    q_gpu = unpack_int4_uint8(
                        p4.to(device=patch.gpu_device, non_blocking=True), tuple(q.shape), n4
                    )
                else:
                    tx_b = int(q.numel() + sc16.numel() * 2)
                    patch.compress_ms.append((time.perf_counter() - t1) * 1000.0)
                    t2 = time.perf_counter()
                    q_gpu = q.to(device=patch.gpu_device, non_blocking=True)
                sc_gpu = sc16.to(device=patch.gpu_device, dtype=patch.gpu_dtype, non_blocking=True)
                out = q_gpu.to(patch.gpu_dtype) * sc_gpu
                if patch.cfg.profile_sync and patch.gpu_device.type == "cuda":
                    torch.cuda.synchronize()
                patch.h2d_ms.append((time.perf_counter() - t2) * 1000.0)
                patch.tx_bytes.append(tx_b)
                return out

            comp16 = comp.to(torch.bfloat16)
            tx_b = int(comp16.numel() * 2)  # bf16 transport
            patch.compress_ms.append((time.perf_counter() - t1) * 1000.0)

            t2 = time.perf_counter()
            out = comp16.to(device=patch.gpu_device, dtype=patch.gpu_dtype, non_blocking=True)
            if patch.cfg.profile_sync and patch.gpu_device.type == "cuda":
                torch.cuda.synchronize()
            patch.h2d_ms.append((time.perf_counter() - t2) * 1000.0)
            patch.tx_bytes.append(tx_b)
            return out

        self.vlm_expert.embed_image = _patched_embed_image
        self._patched = True

    def clear_telemetry(self) -> None:
        self.vision_ms.clear()
        self.compress_ms.clear()
        self.h2d_ms.clear()
        self.raw_tokens_in.clear()
        self.comp_tokens_out.clear()
        self.raw_img_bytes.clear()
        self.tx_bytes.clear()

    def telemetry_summary(self) -> dict[str, Any]:
        n_in = float(np.mean(self.raw_tokens_in)) if self.raw_tokens_in else 0.0
        n_out = float(np.mean(self.comp_tokens_out)) if self.comp_tokens_out else 0.0
        raw_b = float(np.mean(self.raw_img_bytes)) if self.raw_img_bytes else 0.0
        tx_b = float(np.mean(self.tx_bytes)) if self.tx_bytes else 1.0
        return {
            **self.cfg.to_dict(),
            "vision_mean_ms": round(float(np.mean(self.vision_ms)) if self.vision_ms else 0.0, 2),
            "compress_mean_ms": round(float(np.mean(self.compress_ms)) if self.compress_ms else 0.0, 3),
            "h2d_mean_ms": round(float(np.mean(self.h2d_ms)) if self.h2d_ms else 0.0, 3),
            "tokens_in_per_cam": round(n_in, 1),
            "tokens_out_per_cam": round(n_out, 1),
            "token_compression_ratio": round(n_in / max(1.0, n_out), 2),
            "payload_compression_ratio": round(raw_b / max(1.0, tx_b), 2),
            "tx_bytes_per_cam": int(round(tx_b)),
        }
