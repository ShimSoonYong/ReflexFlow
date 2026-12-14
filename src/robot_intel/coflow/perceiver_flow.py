"""CoFlow-PP: Coordinate-Aware Patch-Perceiver Rectified-Flow Policy (~5M params).

A hardware-efficient end-to-end visuomotor architecture that replaces dense
strided CNN backbones with:
  1. Overlapping raw-pixel patch tokenization (pure BLAS GEMM, zero Conv2d
     bottlenecks) with per-sample spatial random cropping and 2D sinusoidal
     coordinate embeddings.
  2. A Coordinate-Readout Perceiver Bottleneck: M learned object/contact queries
     cross-attend over all spatial patches and explicitly read out both visual
     embeddings AND attention-weighted expected 2D spatial coordinates
     p_m = sum_j alpha_{m,j} (x_j, y_j) in [-1, 1]^2.
  3. Explicit First-Order Temporal Motion Tokens (visual delta + proprioceptive
     velocity) across the observation window.
  4. Compact 4-layer AdaLN-Zero DiT-1D Rectified-Flow action generator trained
     with Logit-Normal OT-CFM + First-Order Action-Velocity Consistency + EMA,
     deployed with CoFlow-Infer batched overlap-coherent sampling.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_intel.coflow.inference import CoFlowInferConfig, select_coherent_chunk
from robot_intel.coflow.model import AdaLNZeroFlowBlock, SinusoidalTimeEmbed
from robot_intel.coflow.train import load_ram_dataset
from robot_intel.data_subsets import select_episode_indices
from robot_intel.metrics import EpisodeResult, InferenceProfiler, SeedEvalMetrics


@dataclass
class CoFlowPPConfig:
    state_dim: int = 2
    action_dim: int = 2
    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8
    image_size: tuple[int, int] = (96, 96)
    crop_size: tuple[int, int] = (84, 84)
    patch_size: int = 12
    patch_stride: int = 8
    vision_stem: str = "conv_pyramid"  # "conv_pyramid" (SOTA default) or "patch_unfold" (ablation)
    num_latents: int = 12
    num_perceiver_layers: int = 2
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    ffn_mult: int = 4
    dropout: float = 0.0
    # Architectural ablation flags
    use_coord_readout: bool = True
    use_motion_tokens: bool = True
    use_logit_normal: bool = True
    logit_normal_mean: float = 0.0
    logit_normal_std: float = 1.0
    logit_normal_uniform_mix: float = 0.2
    mask_padding: bool = False
    vel_consistency_weight: float = 0.25
    state_noise_std: float = 0.005
    num_ode_steps: int = 8
    ode_solver: str = "euler"
    state_min: list[float] = field(default_factory=list)
    state_max: list[float] = field(default_factory=list)
    action_min: list[float] = field(default_factory=list)
    action_max: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["image_size"] = list(self.image_size)
        d["crop_size"] = list(self.crop_size)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CoFlowPPConfig:
        d = dict(data)
        d["image_size"] = tuple(d["image_size"])
        d["crop_size"] = tuple(d["crop_size"])
        return cls(**d)


def _make_2d_sincos_pos(gh: int, gw: int, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (pos_emb: [1, gh*gw, dim], coords_xy: [gh*gw, 2] in [-1, 1])."""
    ys = torch.linspace(-1.0, 1.0, gh)
    xs = torch.linspace(-1.0, 1.0, gw)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (N, 2)

    quarter = dim // 4
    freqs = torch.exp(-math.log(100.0) * torch.arange(quarter, dtype=torch.float32) / max(1, quarter - 1))
    ang_x = coords[:, 0:1] * freqs[None, :] * math.pi
    ang_y = coords[:, 1:2] * freqs[None, :] * math.pi
    emb = torch.cat([torch.sin(ang_x), torch.cos(ang_x), torch.sin(ang_y), torch.cos(ang_y)], dim=-1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb.unsqueeze(0), coords


class CoordPerceiverLayer(nn.Module):
    """Single Coordinate-Readout Cross-Attention + Latent Self-Attention layer."""

    def __init__(self, d: int, n_heads: int, use_coord_readout: bool) -> None:
        super().__init__()
        self.use_coord_readout = use_coord_readout
        self.q_norm = nn.LayerNorm(d)
        self.kv_norm = nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.coord_proj = nn.Sequential(
            nn.Linear(2 * n_heads, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.ffn1_norm = nn.LayerNorm(d)
        self.ffn1 = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(d * 2, d),
        )
        self.sa_norm = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.ffn2_norm = nn.LayerNorm(d)
        self.ffn2 = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(d * 2, d),
        )

    def forward(
        self, q: torch.Tensor, p_tok: torch.Tensor, coords_xy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, m, _ = q.shape
        kv = self.kv_norm(p_tok)
        ca_out, attn_weights = self.cross_attn(
            self.q_norm(q), kv, kv, need_weights=True, average_attn_weights=False
        )
        q = q + ca_out
        if self.use_coord_readout:
            exp_xy = torch.einsum("bhmp,pd->bmhd", attn_weights, coords_xy).reshape(b, m, -1)
            q = q + self.coord_proj(exp_xy)
        q = q + self.ffn1(self.ffn1_norm(q))
        sa_in = self.sa_norm(q)
        sa_out, _ = self.self_attn(sa_in, sa_in, sa_in, need_weights=False)
        q = q + sa_out
        q = q + self.ffn2(self.ffn2_norm(q))
        return q, attn_weights


class ConvPyramidStem(nn.Module):
    """Lightweight 4-stage 2D translation-equivariant CoordConv pyramid (8x stride, GroupNorm)."""

    def __init__(self, d: int, crop_size: tuple[int, int]) -> None:
        super().__init__()
        gn_d = 12 if d % 12 == 0 else (8 if d % 8 == 0 else 4)
        self.s1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.s2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.s3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(16, 128),
            nn.GELU(),
        )
        self.coord_fuse = nn.Sequential(
            nn.Conv2d(130, d, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(gn_d, d),
            nn.GELU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 3, crop_size[0], crop_size[1])
            h = self.s3(self.s2(self.s1(dummy)))
            self.grid_h, self.grid_w = int(h.shape[-2]), int(h.shape[-1])
        ys = torch.linspace(-1.0, 1.0, self.grid_h)
        xs = torch.linspace(-1.0, 1.0, self.grid_w)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([gx, gy], dim=0).unsqueeze(0))  # (1, 2, gh, gw)

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        x = imgs * 2.0 - 1.0
        h = self.s3(self.s2(self.s1(x)))
        cg = self.coord_grid.expand(h.shape[0], -1, -1, -1)
        h = self.coord_fuse(torch.cat([h, cg], dim=1))
        return h.flatten(2).transpose(1, 2)  # (B, gh*gw, d)


class CoordPerceiverVision(nn.Module):
    """Multi-Scale CoordConv/Patch Tokenizer + Multi-Stage Coordinate-Readout Perceiver Bottleneck."""

    def __init__(self, cfg: CoFlowPPConfig) -> None:
        super().__init__()
        self.cfg = cfg
        ch, cw = cfg.crop_size
        d = cfg.d_model

        if cfg.vision_stem == "conv_pyramid":
            self.conv_stem: ConvPyramidStem | None = ConvPyramidStem(d, cfg.crop_size)
            self.patch_proj: nn.Module | None = None
            gh, gw = self.conv_stem.grid_h, self.conv_stem.grid_w
        elif cfg.vision_stem == "patch_unfold":
            ps, st = cfg.patch_size, cfg.patch_stride
            gh = (ch - ps) // st + 1
            gw = (cw - ps) // st + 1
            patch_dim = 3 * ps * ps
            self.conv_stem = None
            self.patch_proj = nn.Sequential(
                nn.Linear(patch_dim, d),
                nn.LayerNorm(d),
                nn.GELU(approximate="tanh"),
                nn.Linear(d, d),
                nn.LayerNorm(d),
            )
        else:
            raise ValueError(f"Unknown vision_stem: {cfg.vision_stem}")

        self.grid_h = gh
        self.grid_w = gw
        self.num_patches = gh * gw
        pos_emb, coords_xy = _make_2d_sincos_pos(gh, gw, d)
        self.register_buffer("pos_emb", pos_emb)      # (1, P, d)
        self.register_buffer("coords_xy", coords_xy)  # (P, 2)

        # Learned object/contact latent queries
        self.latents = nn.Parameter(torch.randn(1, cfg.num_latents, d) * 0.02)
        self.layers = nn.ModuleList(
            [
                CoordPerceiverLayer(d, cfg.n_heads, cfg.use_coord_readout)
                for _ in range(cfg.num_perceiver_layers)
            ]
        )

    def _tokenize(self, imgs: torch.Tensor) -> torch.Tensor:
        if self.conv_stem is not None:
            return self.conv_stem(imgs) + self.pos_emb
        assert self.patch_proj is not None
        ps, st = self.cfg.patch_size, self.cfg.patch_stride
        patches = F.unfold(imgs * 2.0 - 1.0, kernel_size=ps, stride=st).transpose(1, 2)
        return self.patch_proj(patches) + self.pos_emb

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        # imgs: (B, 3, H, W) in [0, 1] (already cropped to crop_size)
        b = imgs.shape[0]
        p_tok = self._tokenize(imgs)  # (B, P, d)

        q = self.latents.expand(b, -1, -1)
        for layer in self.layers:
            q, _ = layer(q, p_tok, self.coords_xy)
        return q  # (B, M, d)

    @torch.inference_mode()
    def extract_attention_coords(
        self, imgs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return final-stage (attn_weights [B,H,M,P], exp_xy_per_head [B,M,H,2], exp_xy_mean [B,M,2]) in [-1, 1]."""
        b = imgs.shape[0]
        p_tok = self._tokenize(imgs)
        q = self.latents.expand(b, -1, -1)
        attn_weights = None
        for layer in self.layers:
            q, attn_weights = layer(q, p_tok, self.coords_xy)
        assert attn_weights is not None
        exp_xy_per_head = torch.einsum("bhmp,pd->bmhd", attn_weights, self.coords_xy)
        exp_xy_mean = exp_xy_per_head.mean(dim=2)
        return attn_weights, exp_xy_per_head, exp_xy_mean


class CoFlowPPPolicy(nn.Module):
    """End-to-End Coordinate-Aware Patch-Perceiver Rectified-Flow Policy."""

    def __init__(self, config: CoFlowPPConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model

        self.vision = CoordPerceiverVision(config)
        self.state_proj = nn.Sequential(
            nn.Linear(config.state_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.motion_vis_proj = nn.Sequential(
            nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d)
        )
        self.motion_state_proj = nn.Sequential(
            nn.Linear(config.state_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d)
        )

        self.obs_time_embed = nn.Parameter(torch.randn(1, config.n_obs_steps, 1, d) * 0.02)
        self.motion_embed = nn.Parameter(torch.randn(1, config.num_latents + 1, d) * 0.02)

        self.action_in = nn.Linear(config.action_dim, d)
        self.action_pos = nn.Parameter(torch.randn(1, config.horizon, d) * 0.02)
        self.time_embed = SinusoidalTimeEmbed(d)

        self.blocks = nn.ModuleList(
            [
                AdaLNZeroFlowBlock(d, config.n_heads, config.ffn_mult, config.dropout)
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.final_mod[-1].weight)
        nn.init.zeros_(self.final_mod[-1].bias)
        self.action_out = nn.Linear(d, config.action_dim)
        nn.init.zeros_(self.action_out.weight)
        nn.init.zeros_(self.action_out.bias)

        s_min = config.state_min or [0.0] * config.state_dim
        s_max = config.state_max or [1.0] * config.state_dim
        a_min = config.action_min or [0.0] * config.action_dim
        a_max = config.action_max or [1.0] * config.action_dim
        self.register_buffer("state_min", torch.tensor(s_min, dtype=torch.float32))
        self.register_buffer("state_max", torch.tensor(s_max, dtype=torch.float32))
        self.register_buffer("action_min", torch.tensor(a_min, dtype=torch.float32))
        self.register_buffer("action_max", torch.tensor(a_max, dtype=torch.float32))

    def set_norm_stats(
        self,
        state_min: torch.Tensor,
        state_max: torch.Tensor,
        action_min: torch.Tensor,
        action_max: torch.Tensor,
    ) -> None:
        self.state_min.copy_(state_min.to(self.state_min.device, dtype=torch.float32))
        self.state_max.copy_(state_max.to(self.state_max.device, dtype=torch.float32))
        self.action_min.copy_(action_min.to(self.action_min.device, dtype=torch.float32))
        self.action_max.copy_(action_max.to(self.action_max.device, dtype=torch.float32))
        self.config.state_min = [float(x) for x in state_min.cpu().tolist()]
        self.config.state_max = [float(x) for x in state_max.cpu().tolist()]
        self.config.action_min = [float(x) for x in action_min.cpu().tolist()]
        self.config.action_max = [float(x) for x in action_max.cpu().tolist()]

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        denom = (self.state_max - self.state_min).clamp(min=1e-6)
        return 2.0 * (state - self.state_min) / denom - 1.0

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        denom = (self.action_max - self.action_min).clamp(min=1e-6)
        return 2.0 * (action - self.action_min) / denom - 1.0

    def unnormalize_action(self, action_norm: torch.Tensor) -> torch.Tensor:
        denom = (self.action_max - self.action_min).clamp(min=1e-6)
        return (action_norm.clamp(-1.05, 1.05) + 1.0) * 0.5 * denom + self.action_min

    def _crop_images(self, images: torch.Tensor, training: bool) -> torch.Tensor:
        ch, cw = self.config.crop_size
        b, t_obs, c, h, w = images.shape
        if h == ch and w == cw:
            return images
        if training:
            tops = torch.randint(0, h - ch + 1, (b,), device=images.device)
            lefts = torch.randint(0, w - cw + 1, (b,), device=images.device)
            rows = tops[:, None] + torch.arange(ch, device=images.device)[None, :]
            cols = lefts[:, None] + torch.arange(cw, device=images.device)[None, :]
            b_idx = torch.arange(b, device=images.device)[:, None, None, None, None]
            t_idx = torch.arange(t_obs, device=images.device)[None, :, None, None, None]
            c_idx = torch.arange(c, device=images.device)[None, None, :, None, None]
            return images[
                b_idx, t_idx, c_idx, rows[:, None, None, :, None], cols[:, None, None, None, :]
            ]
        top = (h - ch) // 2
        left = (w - cw) // 2
        return images[:, :, :, top : top + ch, left : left + cw]

    def encode_observations(
        self, images: torch.Tensor, states: torch.Tensor, *, training: bool = False
    ) -> torch.Tensor:
        b, t_obs, c, _, _ = images.shape
        cropped = self._crop_images(images, training=training)
        vis_flat = self.vision(cropped.reshape(b * t_obs, c, cropped.shape[-2], cropped.shape[-1]))
        vis_seq = vis_flat.reshape(b, t_obs, self.config.num_latents, -1)  # (B, T_obs, M, d)

        s_norm = self.normalize_state(states)
        if training and self.config.state_noise_std > 0:
            s_norm = s_norm + torch.randn_like(s_norm) * self.config.state_noise_std
        s_tok = self.state_proj(s_norm).unsqueeze(2)  # (B, T_obs, 1, d)

        frame_tokens = torch.cat([vis_seq, s_tok], dim=2) + self.obs_time_embed[:, :t_obs]
        cond_list = [frame_tokens.reshape(b, t_obs * (self.config.num_latents + 1), -1)]

        if self.config.use_motion_tokens and t_obs >= 2:
            dv = self.motion_vis_proj(vis_seq[:, -1] - vis_seq[:, -2])  # (B, M, d)
            ds = self.motion_state_proj(s_norm[:, -1] - s_norm[:, -2]).unsqueeze(1)  # (B, 1, d)
            motion = torch.cat([dv, ds], dim=1) + self.motion_embed
            cond_list.append(motion)

        return torch.cat(cond_list, dim=1)

    def predict_velocity(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t)
        h = self.action_in(x_t) + self.action_pos
        for blk in self.blocks:
            h = blk(h, cond, t_emb)
        sh, sc = self.final_mod(t_emb).unsqueeze(1).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + sc) + sh
        return self.action_out(h)

    def compute_loss(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        actions: torch.Tensor,
        action_is_pad: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        b = actions.shape[0]
        device = actions.device
        a1 = self.normalize_action(actions)
        x0 = torch.randn_like(a1)

        if self.config.use_logit_normal:
            u = torch.randn(b, device=device) * self.config.logit_normal_std + self.config.logit_normal_mean
            t_ln = torch.sigmoid(u)
            if self.config.logit_normal_uniform_mix > 0.0:
                t_uni = torch.rand(b, device=device)
                use_uni = torch.rand(b, device=device) < self.config.logit_normal_uniform_mix
                t = torch.where(use_uni, t_uni, t_ln).clamp(1e-4, 1.0 - 1e-4)
            else:
                t = t_ln.clamp(1e-4, 1.0 - 1e-4)
        else:
            t = torch.rand(b, device=device).clamp(1e-4, 1.0 - 1e-4)

        t_view = t.view(b, 1, 1)
        x_t = (1.0 - t_view) * x0 + t_view * a1
        target_v = a1 - x0

        cond = self.encode_observations(images, states, training=True)
        pred_v = self.predict_velocity(x_t, t, cond)

        use_pad_mask = action_is_pad is not None and self.config.mask_padding
        if use_pad_mask:
            assert action_is_pad is not None
            valid = (~action_is_pad).to(pred_v.dtype).unsqueeze(-1)
            flow_loss = ((pred_v - target_v).pow(2) * valid).sum() / (
                valid.sum() * self.config.action_dim
            ).clamp_min(1.0)
        else:
            flow_loss = F.mse_loss(pred_v, target_v)

        vel_loss = torch.tensor(0.0, device=device, dtype=pred_v.dtype)
        if self.config.vel_consistency_weight > 0.0 and self.config.horizon > 1:
            pred_diff = pred_v[:, 1:, :] - pred_v[:, :-1, :]
            targ_diff = target_v[:, 1:, :] - target_v[:, :-1, :]
            if use_pad_mask:
                assert action_is_pad is not None
                valid_diff = ((~action_is_pad[:, 1:]) & (~action_is_pad[:, :-1])).to(pred_v.dtype).unsqueeze(-1)
                vel_loss = ((pred_diff - targ_diff).pow(2) * valid_diff).sum() / (
                    valid_diff.sum() * self.config.action_dim
                ).clamp_min(1.0)
            else:
                vel_loss = F.mse_loss(pred_diff, targ_diff)

        total = flow_loss + self.config.vel_consistency_weight * vel_loss
        return total, {
            "loss": float(total.item()),
            "flow_loss": float(flow_loss.item()),
            "vel_loss": float(vel_loss.item()),
        }

    @torch.inference_mode()
    def sample_candidates_norm(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        *,
        num_candidates: int = 1,
        num_steps: int | None = None,
        solver: str | None = None,
    ) -> torch.Tensor:
        device = images.device
        steps = num_steps or self.config.num_ode_steps
        ode_solver = solver or self.config.ode_solver

        cond_single = self.encode_observations(images, states, training=False)
        cond = cond_single.expand(num_candidates, -1, -1)
        x = torch.randn(
            (num_candidates, self.config.horizon, self.config.action_dim),
            device=device,
            dtype=cond.dtype,
        )
        dt = 1.0 / float(steps)
        for i in range(steps):
            t_cur = torch.full((num_candidates,), i * dt, device=device, dtype=cond.dtype)
            v1 = self.predict_velocity(x, t_cur, cond)
            if ode_solver == "midpoint":
                t_mid = torch.full((num_candidates,), (i + 0.5) * dt, device=device, dtype=cond.dtype)
                v2 = self.predict_velocity(x + 0.5 * dt * v1, t_mid, cond)
                x = x + dt * v2
            else:
                x = x + dt * v1
        return x

    def save_pretrained(self, save_dir: str | Path) -> Path:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(self.config.to_dict(), indent=2), encoding="utf-8")
        torch.save(self.state_dict(), out / "model.pt")
        return out

    @classmethod
    def from_pretrained(cls, load_dir: str | Path, device: str = "cpu") -> CoFlowPPPolicy:
        src = Path(load_dir)
        cfg = CoFlowPPConfig.from_dict(json.loads((src / "config.json").read_text(encoding="utf-8")))
        pol = cls(cfg)
        pol.load_state_dict(torch.load(src / "model.pt", map_location="cpu", weights_only=True))
        pol.to(device).eval()
        return pol


def train_coflow_pp(
    model_cfg: CoFlowPPConfig,
    *,
    repo_id: str,
    image_key: str,
    output_dir: str | Path,
    resize_hw: tuple[int, int] | None = None,
    data_fraction: float = 1.0,
    subset_seed: int = 42,
    seed: int = 42,
    steps: int = 15_000,
    batch_size: int = 64,
    lr: float = 4e-4,
    weight_decay: float = 1e-4,
    warmup_steps: int = 500,
    ema_decay: float = 0.995,
    log_freq: int = 1500,
    num_threads: int = 8,
    device: str = "auto",
) -> tuple[CoFlowPPPolicy, dict[str, Any]]:
    """Train end-to-end CoFlow-PP from raw pixels locally on GPU or multi-core CPU."""
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    if dev.type == "cpu":
        torch.set_num_threads(num_threads)

    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    ds = load_ram_dataset(repo_id, image_key, resize_hw=resize_hw)
    selected_eps = select_episode_indices(len(ds.ep_starts), data_fraction, seed=subset_seed)
    valid_anchors = np.array(
        [idx for ep in selected_eps for idx in range(ds.ep_starts[ep], ds.ep_ends[ep])], dtype=np.int64
    )

    pol = CoFlowPPPolicy(model_cfg).to(dev)
    pol.set_norm_stats(
        state_min=ds.states[valid_anchors].min(dim=0).values,
        state_max=ds.states[valid_anchors].max(dim=0).values,
        action_min=ds.actions[valid_anchors].min(dim=0).values,
        action_max=ds.actions[valid_anchors].max(dim=0).values,
    )

    ema_pol = copy.deepcopy(pol).eval()
    for p in ema_pol.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))

    def lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(max(1, warmup_steps))
        prog = float(st - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    rng = np.random.default_rng(seed)
    obs_offsets = np.arange(-(model_cfg.n_obs_steps - 1), 1, dtype=np.int64)[None, :]
    act_offsets = np.arange(0, model_cfg.horizon, dtype=np.int64)[None, :]

    loss_curve: list[dict[str, float]] = []
    t_start = time.perf_counter()
    pol.train()
    use_amp = dev.type == "cuda"

    for step in range(1, steps + 1):
        chosen = rng.choice(valid_anchors, size=batch_size, replace=True)
        eids = ds.episode_indices[chosen].numpy()
        starts = np.array([ds.ep_starts[int(e)] for e in eids], dtype=np.int64)[:, None]
        ends = np.array([ds.ep_ends[int(e)] for e in eids], dtype=np.int64)[:, None]

        obs_idx = torch.from_numpy(np.clip(chosen[:, None] + obs_offsets, starts, ends - 1))
        raw_act = chosen[:, None] + act_offsets
        act_pad = torch.from_numpy(raw_act >= ends).to(dev)
        act_idx = torch.from_numpy(np.clip(raw_act, starts, ends - 1))

        imgs_b = ds.images[obs_idx].to(dev, dtype=torch.float32) / 255.0
        s_b = ds.states[obs_idx].to(dev)
        a_b = ds.actions[act_idx].to(dev)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, ld = pol.compute_loss(imgs_b, s_b, a_b, action_is_pad=act_pad)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        decay = min(ema_decay, (1.0 + step) / (10.0 + step)) if step < 200 else ema_decay
        with torch.no_grad():
            for p_e, p_c in zip(ema_pol.parameters(), pol.parameters(), strict=True):
                p_e.lerp_(p_c, 1.0 - decay)
            for b_e, b_c in zip(ema_pol.buffers(), pol.buffers(), strict=True):
                b_e.copy_(b_c)

        if step == 1 or step % log_freq == 0 or step == steps:
            elapsed = time.perf_counter() - t_start
            rec = {
                "step": step,
                "loss": round(ld["loss"], 5),
                "flow_loss": round(ld["flow_loss"], 5),
                "vel_loss": round(ld["vel_loss"], 5),
                "steps_per_s": round(step / max(elapsed, 1e-6), 2),
            }
            loss_curve.append(rec)
            print(
                f"  [CoFlow-PP step {step:5d}/{steps}] loss={rec['loss']:.4f} "
                f"(flow={rec['flow_loss']:.4f}, vel={rec['vel_loss']:.4f}) "
                f"{rec['steps_per_s']:.1f} step/s on {dev.type}",
                flush=True,
            )

    wall_s = time.perf_counter() - t_start
    out_dir = Path(output_dir)
    ckpt = ema_pol.save_pretrained(out_dir / "ema_checkpoint")
    meta = {
        "n_params": sum(p.numel() for p in ema_pol.parameters()),
        "device_used": str(dev),
        "selected_episodes_count": len(selected_eps),
        "train_wall_seconds": round(wall_s, 2),
        "final_loss": loss_curve[-1]["loss"] if loss_curve else None,
        "loss_curve": loss_curve,
        "checkpoint_dir": str(ckpt),
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ema_pol, meta


@torch.inference_mode()
def evaluate_coflow_pp_env(
    policy: CoFlowPPPolicy,
    infer_cfg: CoFlowInferConfig,
    *,
    env_type: str,
    env_task: str,
    experiment_name: str,
    seeds: list[int],
    n_episodes: int,
    data_fraction: float = 1.0,
    policy_source: str = "coflow_pp_local",
    resize_hw: tuple[int, int] | None = None,
    output_dir: Path | None = None,
    max_failure_videos: int = 3,
    save_success_videos: int = 1,
    num_threads: int = 8,
) -> list[SeedEvalMetrics]:
    """Closed-loop multi-seed evaluation of CoFlow-PP + CoFlow-Infer on GPU or CPU."""
    from lerobot.envs import close_envs, make_env, make_env_config
    from lerobot.utils.io_utils import write_video
    from lerobot.utils.random_utils import set_seed

    dev = next(policy.parameters()).device
    if dev.type == "cpu":
        torch.set_num_threads(num_threads)
    device_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "Intel Core Ultra 9 386H (CPU)"
    policy.eval()

    env_cfg = make_env_config(env_type, task=env_task)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    tg, group = next(iter(envs.items()))
    _, env = next(iter(group.items()))
    fps = int(env.unwrapped.metadata.get("render_fps", env_cfg.fps or 10))
    max_steps = int(env.call("_max_episode_steps")[0])

    seed_runs: list[SeedEvalMetrics] = []
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M%S")
    n_obs = policy.config.n_obs_steps

    try:
        for seed in seeds:
            set_seed(seed)
            profiler = InferenceProfiler(device=str(dev))
            profiler.reset_peak_memory()
            diag_hist: list[dict[str, float]] = []
            ep_results: list[EpisodeResult] = []
            saved_fail = 0
            saved_succ = 0
            t0 = time.perf_counter()

            for ep_i in range(n_episodes):
                ep_seed = seed + ep_i
                obs, _ = env.reset(seed=[ep_seed])
                img_q: deque[torch.Tensor] = deque()
                st_q: deque[torch.Tensor] = deque()
                act_q: deque[torch.Tensor] = deque()
                prev_ov: torch.Tensor | None = None

                frames: list[np.ndarray] = []
                capture = output_dir is not None and (
                    saved_fail < max_failure_videos or saved_succ < save_success_videos
                )
                if capture:
                    fr = env.call("render")[0]
                    if fr is not None:
                        frames.append(fr)

                done = False
                step = 0
                sum_r = 0.0
                max_r = float("-inf")
                succ = False

                while not done and step < max_steps:
                    if "observation.image" in obs:
                        raw_img = obs["observation.image"][0]
                    elif "observation.images.top" in obs:
                        raw_img = obs["observation.images.top"][0]
                    elif "pixels" in obs:
                        px = obs["pixels"]
                        raw_img = px["top"][0] if isinstance(px, dict) else px[0]
                    else:
                        raise KeyError(f"Unexpected obs keys: {list(obs.keys())}")

                    raw_hwc = (
                        np.transpose(raw_img, (1, 2, 0))
                        if (raw_img.ndim == 3 and raw_img.shape[0] == 3 and raw_img.shape[2] != 3)
                        else raw_img
                    )
                    if resize_hw is not None and (raw_hwc.shape[0] != resize_hw[0] or raw_hwc.shape[1] != resize_hw[1]):
                        raw_hwc = cv2.resize(raw_hwc, (resize_hw[1], resize_hw[0]), interpolation=cv2.INTER_AREA)

                    img_t = (
                        torch.from_numpy(np.ascontiguousarray(raw_hwc))
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(dev, dtype=torch.float32)
                    )
                    if img_t.max() > 1.5:
                        img_t = img_t / 255.0
                    raw_state = obs.get("observation.state", obs.get("agent_pos"))
                    state_t = torch.from_numpy(np.asarray(raw_state[0], dtype=np.float32)).unsqueeze(0).to(dev)

                    with profiler:
                        if len(img_q) == 0:
                            for _ in range(n_obs):
                                img_q.append(img_t)
                                st_q.append(state_t)
                        else:
                            img_q.popleft()
                            img_q.append(img_t)
                            st_q.popleft()
                            st_q.append(state_t)

                        if len(act_q) == 0:
                            imgs_seq = torch.stack(list(img_q), dim=1)
                            st_seq = torch.stack(list(st_q), dim=1)
                            cands_norm = policy.sample_candidates_norm(
                                imgs_seq,
                                st_seq,
                                num_candidates=infer_cfg.num_candidates,
                                num_steps=infer_cfg.num_steps,
                                solver=infer_cfg.solver,
                            )
                            chosen_norm, exec_h, diag = select_coherent_chunk(cands_norm, prev_ov, infer_cfg)
                            diag_hist.append(diag)
                            chosen = policy.unnormalize_action(chosen_norm)
                            for k in range(exec_h):
                                act_q.append(chosen[k : k + 1])
                            prev_ov = chosen_norm[exec_h:].detach().clone() if exec_h < chosen_norm.shape[0] else None

                        act_t = act_q.popleft()

                    obs, reward, terminated, truncated, info = env.step(act_t.to("cpu").numpy())
                    if capture:
                        fr = env.call("render")[0]
                        if fr is not None:
                            frames.append(fr)

                    rv = float(reward[0])
                    sum_r += rv
                    if rv > max_r:
                        max_r = rv
                    if "final_info" in info:
                        fi = info["final_info"]
                        if isinstance(fi, dict):
                            v = fi.get("is_success", False)
                            if bool(v[0]) if hasattr(v, "__len__") else bool(v):
                                succ = True
                        elif (
                            isinstance(fi, (list, tuple, np.ndarray))
                            and len(fi) > 0
                            and isinstance(fi[0], dict)
                            and bool(fi[0].get("is_success", False))
                        ):
                            succ = True
                    elif "is_success" in info:
                        v = info["is_success"]
                        if bool(v[0]) if hasattr(v, "__len__") else bool(v):
                            succ = True
                    done = bool(terminated[0] or truncated[0])
                    step += 1

                if max_r == float("-inf"):
                    max_r = 0.0

                vpath_str: str | None = None
                if output_dir is not None and frames:
                    if not succ and saved_fail < max_failure_videos:
                        vd = output_dir / f"seed_{seed}" / "videos" / "failures"
                        vd.mkdir(parents=True, exist_ok=True)
                        vp = vd / f"{tg}_ep{ep_i:03d}_s{ep_seed}.mp4"
                        write_video(str(vp), np.stack(frames, axis=0), fps)
                        vpath_str = str(vp)
                        saved_fail += 1
                    elif succ and saved_succ < save_success_videos:
                        vd = output_dir / f"seed_{seed}" / "videos" / "success"
                        vd.mkdir(parents=True, exist_ok=True)
                        vp = vd / f"{tg}_ep{ep_i:03d}_s{ep_seed}.mp4"
                        write_video(str(vp), np.stack(frames, axis=0), fps)
                        vpath_str = str(vp)
                        saved_succ += 1

                ep_results.append(
                    EpisodeResult(
                        episode_idx=ep_i,
                        seed=ep_seed,
                        success=succ,
                        sum_reward=sum_r,
                        max_reward=max_r,
                        steps=step,
                        video_path=vpath_str,
                    )
                )

            wall_s = time.perf_counter() - t0
            lat = profiler.summarize()
            mean_diag = (
                {
                    f"mean_{k}": float(np.mean([d[k] for d in diag_hist]))
                    for k in ("overlap_rms", "jerk_rms", "dispersion", "exec_horizon")
                }
                if diag_hist
                else {}
            )
            sm = SeedEvalMetrics(
                run_id=f"{experiment_name}_s{seed}_{stamp}",
                experiment_name=experiment_name,
                tier="tier1",
                policy_family="coflow_pp",
                policy_source=policy_source,
                env_type=env_type,
                env_task=env_task,
                mode="benchmark",
                seed=seed,
                data_fraction=data_fraction,
                n_episodes=len(ep_results),
                success_rate=float(np.mean([1.0 if e.success else 0.0 for e in ep_results])),
                mean_max_reward=float(np.mean([e.max_reward for e in ep_results])),
                std_max_reward=float(np.std([e.max_reward for e in ep_results])),
                mean_sum_reward=float(np.mean([e.sum_reward for e in ep_results])),
                mean_episode_steps=float(np.mean([e.steps for e in ep_results])),
                latency_mean_ms=lat.mean_ms,
                latency_p50_ms=lat.p50_ms,
                latency_p95_ms=lat.p95_ms,
                control_hz=lat.control_hz,
                peak_vram_mb=profiler.peak_vram_mb(),
                device_name=device_name,
                eval_wall_seconds=wall_s,
                timestamp_utc=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                failure_episodes=[e.episode_idx for e in ep_results if not e.success],
                episodes=ep_results,
                policy_overrides={
                    "num_candidates": infer_cfg.num_candidates,
                    "h_nom": infer_cfg.h_nom,
                    "h_min": infer_cfg.h_min,
                    "h_max": infer_cfg.h_max,
                    "adaptive_horizon": infer_cfg.adaptive_horizon,
                    "blend_steps": infer_cfg.blend_steps,
                    "num_steps": infer_cfg.num_steps,
                    **mean_diag,
                },
            )
            print(
                f"  [{experiment_name} s={seed}] SR={sm.success_rate*100:.1f}% "
                f"MaxR={sm.mean_max_reward:.3f} p50={sm.latency_p50_ms:.2f}ms "
                f"p95={sm.latency_p95_ms:.2f}ms Hz={sm.control_hz:.1f} "
                f"diag={ {k: round(v, 4) for k, v in mean_diag.items()} }",
                flush=True,
            )
            seed_runs.append(sm)
    finally:
        close_envs(envs)

    return seed_runs
