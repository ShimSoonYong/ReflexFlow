"""Scaled Dense-Token Flow-Matching Transformer (`CoFlowDensePolicy`, up to ~185M params within 8 GB VRAM).

Key 2026 architectural upgrades over legacy LatentCoFlowPolicy:
  - RMSNorm + QK-Norm + SwiGLU FFN + 1D Action RoPE + 2D Spatial Grid PosEmbed for stable >100M scaling
  - Chunk-relative delta-action parameterization (`action_mode="delta"`) with optional absolute gripper dims
  - History-anchored Delta-Flow source prior (optional) + exact-interval MeanFlow-EX `(t, dt)` conditioning
  - Classifier-Free Visual Guidance (CFG) for sharp contact/alignment precision
  - Per-block activation checkpointing (`use_grad_checkpoint=True`) to fit 140M-185M models under 8 GB VRAM
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from robot_intel.coflow.model import SinusoidalTimeEmbed


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def _build_1d_rope(seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(seq_len, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = torch.outer(pos, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    t = x.shape[2]
    c = cos[:t].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin[:t].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack([out1, out2], dim=-1).flatten(-2)


def _build_2d_sincos(grid_side: int, dim: int) -> torch.Tensor:
    half = dim // 2
    quarter = half // 2
    omega = 1.0 / (10000.0 ** (torch.arange(quarter, dtype=torch.float32) / max(1, quarter)))
    gy, gx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, grid_side, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, grid_side, dtype=torch.float32),
        indexing="ij",
    )
    ang_x = gx.reshape(-1, 1) * omega.unsqueeze(0) * math.pi
    ang_y = gy.reshape(-1, 1) * omega.unsqueeze(0) * math.pi
    emb = torch.cat([torch.sin(ang_x), torch.cos(ang_x), torch.sin(ang_y), torch.cos(ang_y)], dim=-1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb[:, :dim]


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class DenseAdaLNFlowBlock(nn.Module):
    """AdaLN-Zero DiT block with QK-Norm self/cross attention, 1D action RoPE, and SwiGLU FFN."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: float = 8.0 / 3.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm1 = RMSNorm(self.head_dim)
        self.k_norm1 = RMSNorm(self.head_dim)
        self.proj1 = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.norm_c = RMSNorm(d_model)
        self.cq = nn.Linear(d_model, d_model, bias=False)
        self.ckv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.q_norm2 = RMSNorm(self.head_dim)
        self.k_norm2 = RMSNorm(self.head_dim)
        self.proj2 = nn.Linear(d_model, d_model, bias=False)

        self.norm3 = RMSNorm(d_model)
        hidden = int(round((d_model * ffn_mult) / 64.0) * 64)
        self.ffn = SwiGLU(d_model, max(128, hidden), dropout=dropout)

        ada_rank = min(256, max(128, d_model // 3))
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, ada_rank, bias=False),
            nn.SiLU(),
            nn.Linear(ada_rank, 9 * d_model),
        )
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        t_emb: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        b, t, d = x.shape
        sh1, sc1, g1, sh2, sc2, g2, sh3, sc3, g3 = self.ada(t_emb).unsqueeze(1).chunk(9, dim=-1)

        # 1. RoPE + QK-Norm Self-Attention over action horizon
        h = self.norm1(x) * (1.0 + sc1) + sh1
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = _apply_rope(self.q_norm1(q.view(b, t, self.n_heads, self.head_dim)).transpose(1, 2), rope_cos, rope_sin)
        k = _apply_rope(self.k_norm1(k.view(b, t, self.n_heads, self.head_dim)).transpose(1, 2), rope_cos, rope_sin)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        dp = self.dropout if self.training else 0.0
        sa = F.scaled_dot_product_attention(q, k, v, dropout_p=dp).transpose(1, 2).reshape(b, t, d)
        x = x + g1 * self.proj1(sa)

        # 2. QK-Norm Cross-Attention into dense spatial visual + proprioceptive tokens
        h2 = self.norm2(x) * (1.0 + sc2) + sh2
        c2 = self.norm_c(cond)
        s = c2.shape[1]
        cq = self.q_norm2(self.cq(h2).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
        ck, cv = self.ckv(c2).chunk(2, dim=-1)
        ck = self.k_norm2(ck.view(b, s, self.n_heads, self.head_dim)).transpose(1, 2)
        cv = cv.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        ca = F.scaled_dot_product_attention(cq, ck, cv, dropout_p=dp).transpose(1, 2).reshape(b, t, d)
        x = x + g2 * self.proj2(ca)

        # 3. SwiGLU FFN
        h3 = self.norm3(x) * (1.0 + sc3) + sh3
        x = x + g3 * self.ffn(h3)
        return x


@dataclass
class CoFlowDenseConfig:
    """Configuration for CoFlow-Dense-Base / CoFlow-Dense-XL policies."""

    num_kp: int = 48
    num_tokens: int = 36  # G*G dense grid (36=6x6 for 96p, 64=8x8 for 480p)
    token_dim: int = 48
    global_dim: int = 64
    state_dim: int = 2
    action_dim: int = 2
    n_obs_steps: int = 2
    n_cameras: int = 1
    horizon: int = 16
    n_action_steps: int = 4
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    ffn_mult: float = 8.0 / 3.0
    dropout: float = 0.05
    use_motion_tokens: bool = True
    use_grad_checkpoint: bool = True
    action_mode: str = "absolute"  # "absolute" | "delta"
    abs_action_dims: list[int] = field(default_factory=list)  # e.g. [6, 13] grippers kept absolute in delta mode
    history_delta_flow: bool = False
    history_prior_std: float = 0.35
    use_anchor_flow: bool = False
    anchor_sigma: float = 0.25
    anchor_loss_weight: float = 1.5
    cfg_drop_prob: float = 0.10
    kp_noise_std: float = 0.001
    tok_noise_std: float = 0.005
    state_noise_std: float = 0.001
    use_logit_normal: bool = True
    logit_normal_mean: float = 0.0
    logit_normal_std: float = 1.0
    logit_normal_uniform_mix: float = 0.2
    vel_consistency_weight: float = 0.25
    action_horizon_decay: float = 0.96
    num_ode_steps: int = 4
    ode_solver: str = "midpoint"
    use_meanflow: bool = True
    state_min: list[float] = field(default_factory=list)
    state_max: list[float] = field(default_factory=list)
    action_min: list[float] = field(default_factory=list)
    action_max: list[float] = field(default_factory=list)
    tok_mean: list[float] = field(default_factory=list)
    tok_std: list[float] = field(default_factory=list)
    glob_mean: list[float] = field(default_factory=list)
    glob_std: list[float] = field(default_factory=list)

    @property
    def flat_latent_dim(self) -> int:
        return self.num_kp * 2 + self.num_tokens * self.token_dim + self.global_dim

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CoFlowDenseConfig:
        valid = {k: v for k, v in dict(data).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def build_scale_preset(scale: str) -> dict[str, Any]:
    """Return calibrated (d_model, n_layers, n_heads, dropout) presets for 8 GB GPUs."""
    presets: dict[str, dict[str, Any]] = {
        "compact": {"d_model": 256, "n_layers": 6, "n_heads": 8, "dropout": 0.0},
        "base": {"d_model": 512, "n_layers": 8, "n_heads": 8, "dropout": 0.05},
        "xl": {"d_model": 768, "n_layers": 12, "n_heads": 12, "dropout": 0.05},
    }
    if scale not in presets:
        raise ValueError(f"Unknown scale preset: {scale}")
    return dict(presets[scale])


class CoFlowDensePolicy(nn.Module):
    """Scaled dense-token flow-matching transformer implementing ActionFlowPolicy."""

    def __init__(self, config: CoFlowDenseConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        kp_dim = config.num_kp * 2
        grid_side = int(round(math.sqrt(config.num_tokens)))
        if grid_side * grid_side != config.num_tokens:
            raise ValueError(f"num_tokens must be a square grid, got {config.num_tokens}")

        self.kp_proj = nn.Sequential(nn.Linear(kp_dim, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.kp_groups = 4 if config.num_kp % 4 == 0 else 1
        g_dim = (config.num_kp // self.kp_groups) * 2
        self.kp_group_proj = nn.Sequential(nn.Linear(g_dim, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.kp_group_embed = nn.Parameter(torch.randn(1, 1, self.kp_groups, d) * 0.02)

        self.tok_proj = nn.Sequential(nn.Linear(config.token_dim, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.register_buffer("grid_2d_pos", _build_2d_sincos(grid_side, d).view(1, 1, config.num_tokens, d))
        self.glob_proj = nn.Sequential(nn.Linear(config.global_dim, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.state_proj = nn.Sequential(nn.Linear(config.state_dim, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d))

        self.kp_vel_proj = nn.Sequential(nn.Linear(kp_dim, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.tok_vel_proj = nn.Sequential(nn.Linear(config.token_dim, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.state_vel_proj = nn.Sequential(nn.Linear(config.state_dim, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d))

        self.obs_time_embed = nn.Parameter(torch.randn(1, config.n_obs_steps * config.n_cameras, 1, d) * 0.02)
        n_mod_slots = 3 + self.kp_groups + config.num_tokens
        self.modality_embed = nn.Parameter(torch.randn(1, 1, n_mod_slots, d) * 0.02)
        self.motion_embed = nn.Parameter(torch.randn(1, 3, d) * 0.02)
        self.null_visual_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        self.action_in = nn.Linear(config.action_dim, d)
        self.action_pos = nn.Parameter(torch.randn(1, config.horizon, d) * 0.02)
        self.time_embed = SinusoidalTimeEmbed(d)
        if config.use_meanflow:
            self.dt_embed: nn.Module | None = SinusoidalTimeEmbed(d)
            self.dt_proj: nn.Linear | None = nn.Linear(d, d)
            nn.init.zeros_(self.dt_proj.weight)
            nn.init.zeros_(self.dt_proj.bias)
        else:
            self.dt_embed = None
            self.dt_proj = None

        cos, sin = _build_1d_rope(max(128, config.horizon), d // config.n_heads)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

        self.blocks = nn.ModuleList(
            [DenseAdaLNFlowBlock(d, config.n_heads, config.ffn_mult, config.dropout) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(d)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.final_mod[-1].weight)
        nn.init.zeros_(self.final_mod[-1].bias)
        self.action_out = nn.Linear(d, config.action_dim)
        nn.init.zeros_(self.action_out.weight)
        nn.init.zeros_(self.action_out.bias)

        if config.use_anchor_flow:
            self.anchor_queries: nn.Parameter | None = nn.Parameter(torch.randn(1, config.horizon, d) * 0.02)
            dec_l = nn.TransformerDecoderLayer(
                d_model=d,
                nhead=config.n_heads,
                dim_feedforward=min(2048, d * 2),
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.anchor_decoder: nn.Module | None = nn.TransformerDecoder(dec_l, num_layers=2)
            self.anchor_out: nn.Linear | None = nn.Linear(d, config.action_dim)
        else:
            self.anchor_queries = None
            self.anchor_decoder = None
            self.anchor_out = None

        self.register_buffer("state_min", torch.tensor(config.state_min or [0.0] * config.state_dim, dtype=torch.float32))
        self.register_buffer("state_max", torch.tensor(config.state_max or [1.0] * config.state_dim, dtype=torch.float32))
        self.register_buffer("action_min", torch.tensor(config.action_min or [0.0] * config.action_dim, dtype=torch.float32))
        self.register_buffer("action_max", torch.tensor(config.action_max or [1.0] * config.action_dim, dtype=torch.float32))
        self.register_buffer("tok_mean", torch.tensor(config.tok_mean or [0.0] * config.token_dim, dtype=torch.float32))
        self.register_buffer("tok_std", torch.tensor(config.tok_std or [1.0] * config.token_dim, dtype=torch.float32))
        self.register_buffer("glob_mean", torch.tensor(config.glob_mean or [0.0] * config.global_dim, dtype=torch.float32))
        self.register_buffer("glob_std", torch.tensor(config.glob_std or [1.0] * config.global_dim, dtype=torch.float32))

        delta_mask = torch.ones(config.action_dim, dtype=torch.float32)
        for idx in config.abs_action_dims:
            if 0 <= idx < config.action_dim:
                delta_mask[idx] = 0.0
        self.register_buffer("delta_mask", delta_mask)

    def set_norm_stats(
        self,
        state_min: torch.Tensor,
        state_max: torch.Tensor,
        action_min: torch.Tensor,
        action_max: torch.Tensor,
        tok_mean: torch.Tensor,
        tok_std: torch.Tensor,
        glob_mean: torch.Tensor,
        glob_std: torch.Tensor,
    ) -> None:
        for attr, val, cfg_key in [
            ("state_min", state_min, "state_min"),
            ("state_max", state_max, "state_max"),
            ("action_min", action_min, "action_min"),
            ("action_max", action_max, "action_max"),
            ("tok_mean", tok_mean, "tok_mean"),
            ("tok_std", tok_std.clamp(min=1e-4), "tok_std"),
            ("glob_mean", glob_mean, "glob_mean"),
            ("glob_std", glob_std.clamp(min=1e-4), "glob_std"),
        ]:
            buf = getattr(self, attr)
            buf.copy_(val.to(buf.device, dtype=torch.float32))
            setattr(self.config, cfg_key, [float(x) for x in val.cpu().tolist()])

    def raw_to_target_action(self, actions: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """Convert absolute physical actions into chunk-relative deltas when action_mode == 'delta'."""
        if self.config.action_mode != "delta" or states.shape[-1] != actions.shape[-1]:
            return actions
        anchor = states[:, -1:, :] * self.delta_mask.to(actions.device, actions.dtype).view(1, 1, -1)
        return actions - anchor

    def target_to_raw_action(self, target_actions: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        if self.config.action_mode != "delta" or states.shape[-1] != target_actions.shape[-1]:
            return target_actions
        anchor = states[:, -1:, :] * self.delta_mask.to(target_actions.device, target_actions.dtype).view(1, 1, -1)
        return target_actions + anchor

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        denom = (self.state_max - self.state_min).clamp(min=1e-6)
        return 2.0 * (state - self.state_min) / denom - 1.0

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        denom = (self.action_max - self.action_min).clamp(min=1e-6)
        return 2.0 * (action - self.action_min) / denom - 1.0

    def unnormalize_action(self, action_norm: torch.Tensor) -> torch.Tensor:
        denom = (self.action_max - self.action_min).clamp(min=1e-6)
        return (action_norm.clamp(-1.1, 1.1) + 1.0) * 0.5 * denom + self.action_min

    def unpack_flat_latents(self, flat_latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_slots, _ = flat_latents.shape
        k2 = self.config.num_kp * 2
        md = self.config.num_tokens * self.config.token_dim
        kp = flat_latents[:, :, :k2].reshape(b, t_slots, self.config.num_kp, 2)
        tok = flat_latents[:, :, k2 : k2 + md].reshape(b, t_slots, self.config.num_tokens, self.config.token_dim)
        glob = flat_latents[:, :, k2 + md : k2 + md + self.config.global_dim]
        return kp, tok, glob

    def encode_observations(
        self,
        flat_latents: torch.Tensor,
        states: torch.Tensor,
        *,
        training: bool = False,
        drop_visual_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t_slots, _ = flat_latents.shape
        t_obs = states.shape[1]
        kp, tok, glob = self.unpack_flat_latents(flat_latents)
        tok_n = (tok - self.tok_mean) / self.tok_std
        glob_n = (glob - self.glob_mean) / self.glob_std
        s_n = self.normalize_state(states)
        s_n_slots = s_n.repeat_interleave(t_slots // t_obs, dim=1) if (t_slots != t_obs and t_slots % t_obs == 0) else s_n

        if training:
            if self.config.kp_noise_std > 0.0:
                kp = kp + torch.randn_like(kp) * self.config.kp_noise_std
            if self.config.tok_noise_std > 0.0:
                tok_n = tok_n + torch.randn_like(tok_n) * self.config.tok_noise_std
                glob_n = glob_n + torch.randn_like(glob_n) * self.config.tok_noise_std
            if self.config.state_noise_std > 0.0:
                s_n = s_n + torch.randn_like(s_n) * self.config.state_noise_std
                s_n_slots = s_n_slots + torch.randn_like(s_n_slots) * self.config.state_noise_std

        kp_flat = kp.reshape(b, t_slots, -1)
        kp_emb = self.kp_proj(kp_flat).unsqueeze(2)
        kp_g_emb = self.kp_group_proj(kp.reshape(b, t_slots, self.kp_groups, -1)) + self.kp_group_embed
        tok_emb = self.tok_proj(tok_n) + self.grid_2d_pos.to(dtype=tok_n.dtype)
        glob_emb = self.glob_proj(glob_n).unsqueeze(2)
        s_emb = self.state_proj(s_n_slots).unsqueeze(2)

        vis_block = torch.cat([kp_emb, kp_g_emb, tok_emb, glob_emb], dim=2)
        if drop_visual_mask is not None:
            m = drop_visual_mask.view(b, 1, 1, 1).to(dtype=vis_block.dtype)
            vis_block = vis_block * (1.0 - m) + self.null_visual_token.view(1, 1, 1, -1) * m

        per_t = torch.cat([vis_block, s_emb], dim=2)
        per_t = per_t + self.obs_time_embed[:, :t_slots] + self.modality_embed
        cond = per_t.reshape(b, t_slots * per_t.shape[2], -1)

        if self.config.use_motion_tokens and t_obs >= 2:
            stride = max(1, t_slots // t_obs)
            dkp = self.kp_vel_proj(kp_flat[:, -1] - kp_flat[:, -1 - stride]).unsqueeze(1)
            dtok = self.tok_vel_proj((tok_n[:, -1] - tok_n[:, -1 - stride]).mean(dim=1)).unsqueeze(1)
            ds = self.state_vel_proj(s_n[:, -1] - s_n[:, -2]).unsqueeze(1)
            if drop_visual_mask is not None:
                m2 = drop_visual_mask.view(b, 1, 1).to(dtype=dkp.dtype)
                dkp = dkp * (1.0 - m2)
                dtok = dtok * (1.0 - m2)
            cond = torch.cat([cond, torch.cat([dkp, dtok, ds], dim=1) + self.motion_embed], dim=1)
        return cond

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        dt: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_emb = self.time_embed(t)
        if self.dt_embed is not None and self.dt_proj is not None:
            dt_use = torch.zeros_like(t) if dt is None else dt
            t_emb = t_emb + self.dt_proj(self.dt_embed(dt_use))
        h = self.action_in(x_t) + self.action_pos
        use_ckpt = self.training and self.config.use_grad_checkpoint
        for blk in self.blocks:
            if use_ckpt:
                h = grad_checkpoint(blk, h, cond, t_emb, self.rope_cos, self.rope_sin, use_reentrant=False)
            else:
                h = blk(h, cond, t_emb, self.rope_cos, self.rope_sin)
        sh, sc = self.final_mod(t_emb).unsqueeze(1).chunk(2, dim=-1)
        return self.action_out(self.final_norm(h) * (1.0 + sc) + sh)

    def predict_anchor(self, cond: torch.Tensor) -> torch.Tensor:
        assert self.anchor_queries is not None and self.anchor_decoder is not None and self.anchor_out is not None
        q = self.anchor_queries.expand(cond.shape[0], -1, -1).to(dtype=cond.dtype)
        return self.anchor_out(self.anchor_decoder(q, cond))

    def _sample_source_x0(
        self,
        a1_shape: tuple[int, int, int],
        states: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
        anchor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eps = torch.randn(a1_shape, device=device, dtype=dtype, generator=generator)
        if anchor is not None:
            return anchor.to(dtype=dtype) + self.config.anchor_sigma * eps
        if not self.config.history_delta_flow:
            return eps
        if self.config.action_mode == "delta":
            # Zero-delta anchor around current state with calibrated noise
            zero_norm = self.normalize_action(torch.zeros((1, 1, self.config.action_dim), device=device, dtype=dtype))
            return zero_norm + self.config.history_prior_std * eps
        if states.shape[-1] == self.config.action_dim:
            cur_norm = self.normalize_action(states[:, -1:, :]).to(dtype)
            return cur_norm.expand(a1_shape) + self.config.history_prior_std * eps
        return eps

    def compute_loss(
        self,
        flat_latents: torch.Tensor,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        b = actions.shape[0]
        device = actions.device
        tgt_actions = self.raw_to_target_action(actions, states)
        a1 = self.normalize_action(tgt_actions)

        drop_mask = (
            (torch.rand(b, device=device) < self.config.cfg_drop_prob)
            if self.config.cfg_drop_prob > 0.0
            else None
        )
        cond = self.encode_observations(flat_latents, states, training=True, drop_visual_mask=drop_mask)

        anchor_loss = torch.tensor(0.0, device=device, dtype=a1.dtype)
        anchor_prior: torch.Tensor | None = None
        if self.config.use_anchor_flow:
            cond_clean = (
                self.encode_observations(flat_latents, states, training=True, drop_visual_mask=None)
                if drop_mask is not None
                else cond
            )
            mu = self.predict_anchor(cond_clean)
            anchor_loss = F.l1_loss(mu, a1)
            anchor_prior = mu.detach()

        x0 = self._sample_source_x0(a1.shape, states, device, a1.dtype, anchor=anchor_prior)

        if self.config.use_logit_normal:
            u = torch.randn(b, device=device) * self.config.logit_normal_std + self.config.logit_normal_mean
            t_ln = torch.sigmoid(u)
            t_uni = torch.rand(b, device=device)
            t = torch.where(torch.rand(b, device=device) < self.config.logit_normal_uniform_mix, t_uni, t_ln)
            t = t.clamp(1e-4, 1.0 - 1e-4)
        else:
            t = torch.rand(b, device=device).clamp(1e-4, 1.0 - 1e-4)

        t_view = t.view(b, 1, 1)
        x_t = (1.0 - t_view) * x0 + t_view * a1
        target_v = a1 - x0

        pred_v = self.predict_velocity(x_t, t, cond)

        decay = float(self.config.action_horizon_decay)
        if 0.0 < decay < 1.0 and self.config.horizon > 1:
            w_h = torch.pow(
                torch.tensor(decay, device=device, dtype=pred_v.dtype),
                torch.arange(self.config.horizon, device=device, dtype=pred_v.dtype),
            )
            w_h = (w_h / w_h.mean().clamp_min(1e-6)).view(1, self.config.horizon, 1)
            flow_loss = ((pred_v - target_v).pow(2) * w_h).mean()
        else:
            flow_loss = F.mse_loss(pred_v, target_v)

        vel_loss = (
            F.mse_loss(pred_v[:, 1:] - pred_v[:, :-1], target_v[:, 1:] - target_v[:, :-1])
            if (self.config.vel_consistency_weight > 0.0 and self.config.horizon > 1)
            else torch.tensor(0.0, device=device, dtype=pred_v.dtype)
        )
        total = flow_loss + self.config.vel_consistency_weight * vel_loss + self.config.anchor_loss_weight * anchor_loss
        return total, {
            "loss": float(total.item()),
            "flow_loss": float(flow_loss.item()),
            "vel_loss": float(vel_loss.item()),
            "anchor_loss": float(anchor_loss.item()),
        }

    @torch.inference_mode()
    def sample_candidates(
        self,
        flat_latents: torch.Tensor,
        states: torch.Tensor,
        *,
        num_candidates: int = 1,
        num_steps: int | None = None,
        solver: str | None = None,
        cfg_scale: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        device = flat_latents.device
        steps = num_steps or self.config.num_ode_steps
        ode_solver = solver or self.config.ode_solver
        use_cfg = cfg_scale > 1.0 + 1e-4

        cond = self.encode_observations(flat_latents, states, training=False).expand(num_candidates, -1, -1)
        uncond = (
            self.encode_observations(
                flat_latents,
                states,
                training=False,
                drop_visual_mask=torch.ones(1, device=device, dtype=torch.bool),
            ).expand(num_candidates, -1, -1)
            if use_cfg
            else None
        )
        states_exp = states.expand(num_candidates, -1, -1)
        anchor_prior = self.predict_anchor(cond[:1]).expand(num_candidates, -1, -1) if self.config.use_anchor_flow else None
        x = self._sample_source_x0(
            (num_candidates, self.config.horizon, self.config.action_dim),
            states_exp,
            device,
            flat_latents.dtype,
            generator=generator,
            anchor=anchor_prior,
        )
        dt_val = 1.0 / float(steps)

        def _vel(x_in: torch.Tensor, t_in: torch.Tensor, dt_in: torch.Tensor | None) -> torch.Tensor:
            if uncond is not None:
                x_cat = torch.cat([x_in, x_in], dim=0)
                t_cat = torch.cat([t_in, t_in], dim=0)
                c_cat = torch.cat([cond, uncond], dim=0)
                dt_cat = torch.cat([dt_in, dt_in], dim=0) if dt_in is not None else None
                v_c, v_u = self.predict_velocity(x_cat, t_cat, c_cat, dt=dt_cat).chunk(2, dim=0)
                return v_u + cfg_scale * (v_c - v_u)
            return self.predict_velocity(x_in, t_in, cond, dt=dt_in)

        if ode_solver == "euler" and self.config.use_meanflow and steps <= 2:
            dt_t = torch.full((num_candidates,), dt_val, device=device, dtype=x.dtype)
            for k in range(steps):
                t_cur = torch.full((num_candidates,), k * dt_val, device=device, dtype=x.dtype)
                x = x + dt_val * _vel(x, t_cur, dt_t)
        elif ode_solver == "midpoint":
            for k in range(steps):
                t0 = torch.full((num_candidates,), k * dt_val, device=device, dtype=x.dtype)
                v1 = _vel(x, t0, None)
                t_mid = torch.full((num_candidates,), (k + 0.5) * dt_val, device=device, dtype=x.dtype)
                v_mid = _vel(x + 0.5 * dt_val * v1, t_mid, None)
                x = x + dt_val * v_mid
        else:
            for k in range(steps):
                t0 = torch.full((num_candidates,), k * dt_val, device=device, dtype=x.dtype)
                x = x + dt_val * _vel(x, t0, None)

        raw_tgt = self.unnormalize_action(x)
        return self.target_to_raw_action(raw_tgt, states_exp)

    def save_pretrained(self, save_dir: str | Path) -> None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(self.config.to_dict(), indent=2), encoding="utf-8")
        torch.save(self.state_dict(), out / "model.pt")

    @classmethod
    def from_pretrained(cls, load_dir: str | Path, device: str | torch.device = "cpu") -> CoFlowDensePolicy:
        p = Path(load_dir)
        cfg = CoFlowDenseConfig.from_dict(json.loads((p / "config.json").read_text(encoding="utf-8")))
        pol = cls(cfg)
        state = torch.load(p / "model.pt", map_location="cpu", weights_only=True)
        pol.load_state_dict(state, strict=True)
        return pol.to(device).eval()
