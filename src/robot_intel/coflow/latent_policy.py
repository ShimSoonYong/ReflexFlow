"""LatentCoFlowPolicy: Zero-Vision-VRAM GPU Latent Rectified-Flow Action-Chunking Policy.

Consumes ONLY compact structured LatentPackets z_t = (kp_xy, feat_tokens, global_vec)
produced by a CPU visual compressor (training-free or asymmetric encoder-decoder),
holding ZERO vision encoder weights or CNN activations in GPU VRAM.

Freed GPU VRAM can be reinvested into:
  - Native 480x640 high-resolution observations (via CPU compression)
  - Longer temporal observation history (T_obs = 4 or 8) at negligible VRAM cost
  - Larger GPU DiT-1D policy capacity (Base 10.9M -> Reinvested Large ~32M)
  - Larger training batch sizes (bs = 128-256) and 10x faster Stage-2 Latent Reflow (2R)
  - Higher-candidate DA-CoFlow-Infer test-time coherence (N = 8, 16)
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_intel.coflow.cpu_compressor import (
    CompressedLatentDataset,
    CompressorAugConfig,
    CPUCompressorConfig,
    DeployedCPUEncoder,
    DWConvCPUEncoder,
    PRISMRepDWCPUEncoder,
    RepDWCPUEncoder,
    apply_temporal_drq_augmentation,
    encode_dataset_with_cpu_compressor,
    load_image_dataset,
    ste_quantize_wire,
)
from robot_intel.coflow.model import SinusoidalTimeEmbed
from robot_intel.data_subsets import select_episode_indices


@dataclass
class LatentCoFlowConfig:
    # Compressor latent schema
    num_kp: int = 48
    num_tokens: int = 8
    token_dim: int = 64
    global_dim: int = 64
    # Robot I/O & temporal window
    state_dim: int = 2
    action_dim: int = 2
    n_obs_steps: int = 2
    n_cameras: int = 1
    horizon: int = 16
    n_action_steps: int = 8
    # DiT-1D Policy backbone
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    ffn_mult: int = 4
    dropout: float = 0.0
    use_motion_tokens: bool = True
    # Latent data augmentation during GPU training (sub-pixel preserving!)
    kp_noise_std: float = 0.003
    kp_shift_std: float = 0.0
    tok_noise_std: float = 0.01
    state_noise_std: float = 0.003
    # Flow-matching objective hyperparameters
    use_logit_normal: bool = True
    logit_normal_mean: float = 0.0
    logit_normal_std: float = 1.0
    logit_normal_uniform_mix: float = 0.2
    vel_consistency_weight: float = 0.25
    num_ode_steps: int = 4
    ode_solver: str = "midpoint"
    # MeanFlow interval-duration conditioning (CoFlow-Zip v3-MF; False for backward compat)
    use_meanflow: bool = False
    # Stored normalization stats
    state_min: list[float] = field(default_factory=list)
    state_max: list[float] = field(default_factory=list)
    action_min: list[float] = field(default_factory=list)
    action_max: list[float] = field(default_factory=list)
    # Latent feature standardization (computed on training episodes)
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
    def from_dict(cls, data: dict[str, Any]) -> LatentCoFlowConfig:
        return cls(**dict(data))


class FastAdaLNZeroFlowBlock(nn.Module):
    """Mathematically identical AdaLN-Zero DiT block using Flash/SDPA (4x faster on Blackwell GPUs)."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.sa_qkv = nn.Linear(d_model, 3 * d_model)
        self.sa_out = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.norm_cond = nn.LayerNorm(d_model, eps=1e-6)
        self.ca_q = nn.Linear(d_model, d_model)
        self.ca_kv = nn.Linear(d_model, 2 * d_model)
        self.ca_out = nn.Linear(d_model, d_model)

        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
        )
        self.ada_mod = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 9 * d_model))
        nn.init.zeros_(self.ada_mod[-1].weight)
        nn.init.zeros_(self.ada_mod[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        lc = cond.shape[1]
        nh, hd = self.n_heads, self.head_dim
        sh1, sc1, g1, sh2, sc2, g2, sh3, sc3, g3 = self.ada_mod(t_emb).unsqueeze(1).chunk(9, dim=-1)

        # Self-attention via SDPA
        h = self.norm1(x) * (1.0 + sc1) + sh1
        q, k, v = self.sa_qkv(h).reshape(b, seq_len, 3, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
        sa = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + g1 * self.sa_out(sa.transpose(1, 2).reshape(b, seq_len, d))

        # Cross-attention via SDPA
        h = self.norm2(x) * (1.0 + sc2) + sh2
        c = self.norm_cond(cond)
        q = self.ca_q(h).reshape(b, seq_len, nh, hd).transpose(1, 2)
        k, v = self.ca_kv(c).reshape(b, lc, 2, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
        ca = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + g2 * self.ca_out(ca.transpose(1, 2).reshape(b, seq_len, d))

        # FFN
        h = self.norm3(x) * (1.0 + sc3) + sh3
        return x + g3 * self.ffn(h)


class LatentCoFlowPolicy(nn.Module):
    """Pure GPU Latent Rectified-Flow Action-Chunking Policy (ZERO GPU vision parameters)."""

    def __init__(self, config: LatentCoFlowConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        kp_dim = config.num_kp * 2

        # Structured projections for compressed CPU latent packets
        self.kp_proj = nn.Sequential(
            nn.Linear(kp_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.tok_proj = nn.Sequential(
            nn.Linear(config.token_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.tok_slot_embed = nn.Parameter(torch.randn(1, 1, config.num_tokens, d) * 0.02)
        self.glob_proj = nn.Sequential(
            nn.Linear(config.global_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.state_proj = nn.Sequential(
            nn.Linear(config.state_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # First-order latent velocity / motion tokens
        self.kp_vel_proj = nn.Sequential(
            nn.Linear(kp_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.tok_vel_proj = nn.Sequential(
            nn.Linear(config.token_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.state_vel_proj = nn.Sequential(
            nn.Linear(config.state_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        self.obs_time_embed = nn.Parameter(
            torch.randn(1, config.n_obs_steps * config.n_cameras, 1, d) * 0.02
        )
        # 3 summary slots (kp, global, state) + num_tokens appearance slots per timestep
        self.modality_embed = nn.Parameter(torch.randn(1, 1, 3 + config.num_tokens, d) * 0.02)
        self.motion_embed = nn.Parameter(torch.randn(1, 3, d) * 0.02)

        # AdaLN-Zero DiT-1D Rectified-Flow Backbone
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
        self.blocks = nn.ModuleList(
            [
                FastAdaLNZeroFlowBlock(d, config.n_heads, config.ffn_mult, config.dropout)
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

        # Normalization buffers
        self.register_buffer("state_min", torch.tensor(config.state_min or [0.0] * config.state_dim, dtype=torch.float32))
        self.register_buffer("state_max", torch.tensor(config.state_max or [1.0] * config.state_dim, dtype=torch.float32))
        self.register_buffer("action_min", torch.tensor(config.action_min or [0.0] * config.action_dim, dtype=torch.float32))
        self.register_buffer("action_max", torch.tensor(config.action_max or [1.0] * config.action_dim, dtype=torch.float32))
        self.register_buffer("tok_mean", torch.tensor(config.tok_mean or [0.0] * config.token_dim, dtype=torch.float32))
        self.register_buffer("tok_std", torch.tensor(config.tok_std or [1.0] * config.token_dim, dtype=torch.float32))
        self.register_buffer("glob_mean", torch.tensor(config.glob_mean or [0.0] * config.global_dim, dtype=torch.float32))
        self.register_buffer("glob_std", torch.tensor(config.glob_std or [1.0] * config.global_dim, dtype=torch.float32))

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

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        denom = (self.state_max - self.state_min).clamp(min=1e-6)
        return 2.0 * (state - self.state_min) / denom - 1.0

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        denom = (self.action_max - self.action_min).clamp(min=1e-6)
        return 2.0 * (action - self.action_min) / denom - 1.0

    def unnormalize_action(self, action_norm: torch.Tensor) -> torch.Tensor:
        denom = (self.action_max - self.action_min).clamp(min=1e-6)
        return (action_norm.clamp(-1.05, 1.05) + 1.0) * 0.5 * denom + self.action_min

    def unpack_flat_latents(
        self, flat_latents: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unpack (B, T_obs, flat_dim) -> (kp_xy [B,T,K,2], feat_tok [B,T,M,D_f], glob [B,T,D_g])."""
        b, t_obs, _ = flat_latents.shape
        k2 = self.config.num_kp * 2
        md = self.config.num_tokens * self.config.token_dim
        kp = flat_latents[:, :, :k2].reshape(b, t_obs, self.config.num_kp, 2)
        tok = flat_latents[:, :, k2 : k2 + md].reshape(b, t_obs, self.config.num_tokens, self.config.token_dim)
        glob = flat_latents[:, :, k2 + md : k2 + md + self.config.global_dim]
        return kp, tok, glob

    def encode_observations(
        self,
        flat_latents: torch.Tensor,
        states: torch.Tensor,
        *,
        training: bool = False,
    ) -> torch.Tensor:
        """Encode compressed latent history + proprioception + 1st-order latent motion tokens."""
        b, t_slots, _ = flat_latents.shape
        t_obs = states.shape[1]
        kp, tok, glob = self.unpack_flat_latents(flat_latents)
        tok_n = (tok - self.tok_mean) / self.tok_std
        glob_n = (glob - self.glob_mean) / self.glob_std
        s_n = self.normalize_state(states)
        if t_slots != t_obs and t_slots % t_obs == 0:
            # Broadcast proprioceptive state across multi-camera visual slots at each timestep
            n_cams = t_slots // t_obs
            s_n_slots = s_n.repeat_interleave(n_cams, dim=1)
        else:
            s_n_slots = s_n

        if training:
            # Coherent spatial-shift augmentation in keypoint space (mimics random crop across T_obs!)
            if self.config.kp_shift_std > 0.0:
                shift = torch.randn((b, 1, 1, 2), device=kp.device, dtype=kp.dtype) * self.config.kp_shift_std
                kp = (kp + shift).clamp(-1.1, 1.1)
            if self.config.kp_noise_std > 0.0:
                kp = kp + torch.randn_like(kp) * self.config.kp_noise_std
            if self.config.tok_noise_std > 0.0:
                tok_n = tok_n + torch.randn_like(tok_n) * self.config.tok_noise_std
                glob_n = glob_n + torch.randn_like(glob_n) * self.config.tok_noise_std
            if self.config.state_noise_std > 0.0:
                s_n = s_n + torch.randn_like(s_n) * self.config.state_noise_std
                s_n_slots = s_n_slots + torch.randn_like(s_n_slots) * self.config.state_noise_std

        kp_flat = kp.reshape(b, t_slots, -1)
        kp_emb = self.kp_proj(kp_flat).unsqueeze(2)                 # (B, T*C, 1, D)
        tok_emb = self.tok_proj(tok_n) + self.tok_slot_embed        # (B, T*C, M, D)
        glob_emb = self.glob_proj(glob_n).unsqueeze(2)              # (B, T*C, 1, D)
        s_emb = self.state_proj(s_n_slots).unsqueeze(2)             # (B, T*C, 1, D)

        # Concatenate [kp, tok_1..M, global, state] per slot -> (B, T*C, 3+M, D)
        per_t = torch.cat([kp_emb, tok_emb, glob_emb, s_emb], dim=2)
        per_t = per_t + self.obs_time_embed[:, :t_slots] + self.modality_embed
        cond = per_t.reshape(b, t_slots * (3 + self.config.num_tokens), -1)

        if self.config.use_motion_tokens and t_obs >= 2:
            stride = max(1, t_slots // t_obs)
            dkp = self.kp_vel_proj(kp_flat[:, -1] - kp_flat[:, -1 - stride]).unsqueeze(1)
            dtok = self.tok_vel_proj((tok_n[:, -1] - tok_n[:, -1 - stride]).mean(dim=1)).unsqueeze(1)
            ds = self.state_vel_proj(s_n[:, -1] - s_n[:, -2]).unsqueeze(1)
            motion = torch.cat([dkp, dtok, ds], dim=1) + self.motion_embed
            cond = torch.cat([cond, motion], dim=1)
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
        for blk in self.blocks:
            h = blk(h, cond, t_emb)
        sh, sc = self.final_mod(t_emb).unsqueeze(1).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + sc) + sh
        return self.action_out(h)

    def compute_loss(
        self,
        flat_latents: torch.Tensor,
        states: torch.Tensor,
        actions: torch.Tensor,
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
                t = torch.where(torch.rand(b, device=device) < self.config.logit_normal_uniform_mix, t_uni, t_ln)
            else:
                t = t_ln
            t = t.clamp(1e-4, 1.0 - 1e-4)
        else:
            t = torch.rand(b, device=device).clamp(1e-4, 1.0 - 1e-4)

        t_view = t.view(b, 1, 1)
        x_t = (1.0 - t_view) * x0 + t_view * a1
        target_v = a1 - x0

        cond = self.encode_observations(flat_latents, states, training=True)
        pred_v = self.predict_velocity(x_t, t, cond)

        flow_loss = F.mse_loss(pred_v, target_v)
        vel_loss = torch.tensor(0.0, device=device, dtype=pred_v.dtype)
        if self.config.vel_consistency_weight > 0.0 and self.config.horizon > 1:
            vel_loss = F.mse_loss(pred_v[:, 1:] - pred_v[:, :-1], target_v[:, 1:] - target_v[:, :-1])

        total = flow_loss + self.config.vel_consistency_weight * vel_loss
        return total, {
            "loss": float(total.item()),
            "flow_loss": float(flow_loss.item()),
            "vel_loss": float(vel_loss.item()),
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
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Generate N candidate action chunks (N, H, A) in ONE shared-conditioning GPU pass."""
        device = flat_latents.device
        steps = num_steps or self.config.num_ode_steps
        ode_solver = solver or self.config.ode_solver

        cond_single = self.encode_observations(flat_latents, states, training=False)
        cond = cond_single.expand(num_candidates, -1, -1)

        x = torch.randn(
            (num_candidates, self.config.horizon, self.config.action_dim),
            device=device,
            dtype=cond.dtype,
            generator=generator,
        )
        dt = 1.0 / float(steps)
        dt_vec = torch.full((num_candidates,), dt, device=device, dtype=cond.dtype) if self.config.use_meanflow else None
        for i in range(steps):
            t_cur = torch.full((num_candidates,), i * dt, device=device, dtype=cond.dtype)
            if ode_solver == "midpoint":
                # Instantaneous velocity for midpoint integration (dt=0 for MeanFlow models)
                dt_zero = torch.zeros_like(t_cur) if self.config.use_meanflow else None
                v1 = self.predict_velocity(x, t_cur, cond, dt=dt_zero)
                t_mid = torch.full((num_candidates,), (i + 0.5) * dt, device=device, dtype=cond.dtype)
                v2 = self.predict_velocity(x + 0.5 * dt * v1, t_mid, cond, dt=dt_zero)
                x = x + dt * v2
            else:
                v1 = self.predict_velocity(x, t_cur, cond, dt=dt_vec)
                x = x + dt * v1
        return self.unnormalize_action(x.to(torch.float32))

    def save_pretrained(self, save_dir: str | Path) -> Path:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(self.config.to_dict(), indent=2), encoding="utf-8")
        torch.save(self.state_dict(), out / "model.pt")
        return out

    @classmethod
    def from_pretrained(cls, load_dir: str | Path, device: str = "cuda") -> LatentCoFlowPolicy:
        src = Path(load_dir)
        cfg = LatentCoFlowConfig.from_dict(json.loads((src / "config.json").read_text(encoding="utf-8")))
        pol = cls(cfg)
        sd = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
        pol.load_state_dict(sd)
        pol.to(device)
        pol.eval()
        return pol


# ---------------------------------------------------------------------------
# Fast Stage-B Latent Policy Trainer & Stage-2 Latent 2-Rectification (2R)
# ---------------------------------------------------------------------------
@dataclass
class TrainLatentCoFlowConfig:
    seed: int = 42
    data_fraction: float = 1.0
    subset_seed: int = 42
    steps: int = 20_000
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    grad_clip: float = 1.0
    ema_decay: float = 0.996
    drop_n_last_frames: int = 7
    use_bf16: bool = True
    log_freq: int = 4000
    device: str = "cuda"
    checkpoint_every: int = 0
    resume: bool = False


class _GPULatentSampler:
    """Keeps the tiny (~34 MB) compressed latent dataset resident on GPU for zero-overhead sampling."""

    def __init__(
        self,
        lds: CompressedLatentDataset,
        valid_anchors: np.ndarray,
        n_obs_steps: int,
        horizon: int,
        device: torch.device,
    ) -> None:
        self.device = device
        self.n_anchors = len(valid_anchors)
        self.anchors = torch.from_numpy(valid_anchors).to(device=device, dtype=torch.long)
        ep_ids = lds.episode_indices[valid_anchors].numpy()
        self.ep_starts = torch.tensor(
            [lds.ep_starts[int(e)] for e in ep_ids], device=device, dtype=torch.long
        )[:, None]
        self.ep_ends = torch.tensor(
            [lds.ep_ends[int(e)] for e in ep_ids], device=device, dtype=torch.long
        )[:, None]
        self.obs_off = torch.arange(-(n_obs_steps - 1), 1, device=device, dtype=torch.long)[None, :]
        self.act_off = torch.arange(0, horizon, device=device, dtype=torch.long)[None, :]

        # Entire 25k-frame compressed dataset is only ~17-34 MB — fits trivially on GPU!
        self.lat_flat = lds.latents_flat.to(device=device)
        self.lat_scale = lds.latents_scale.to(device=device) if lds.latents_scale is not None else None
        self.states = lds.states.to(device=device)
        self.actions = lds.actions.to(device=device)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = torch.randint(0, self.n_anchors, (batch_size,), device=self.device)
        ch = self.anchors[r][:, None]
        st = self.ep_starts[r]
        en = self.ep_ends[r] - 1
        oi = torch.clamp(ch + self.obs_off, st, en)
        ai = torch.clamp(ch + self.act_off, st, en)
        if self.lat_scale is not None:
            lat = self.lat_flat[oi].to(torch.float32) * self.lat_scale[oi].to(torch.float32)
        else:
            lat = self.lat_flat[oi].to(torch.float32)
        return lat, self.states[oi], self.actions[ai]


def train_latent_coflow(
    model_cfg: LatentCoFlowConfig,
    train_cfg: TrainLatentCoFlowConfig,
    lds: CompressedLatentDataset,
    output_dir: str | Path,
) -> tuple[LatentCoFlowPolicy, dict[str, Any]]:
    """Train GPU LatentCoFlowPolicy directly on CPU-compressed latent packets (0 vision VRAM!)."""
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.seed)

    device = torch.device(train_cfg.device if torch.cuda.is_available() else "cpu")
    selected_eps = select_episode_indices(
        total_episodes=len(lds.ep_starts),
        fraction=train_cfg.data_fraction,
        seed=train_cfg.subset_seed,
    )
    drop_k = max(0, int(train_cfg.drop_n_last_frames))
    valid_anchors = np.array(
        [
            idx
            for ep in selected_eps
            for idx in range(lds.ep_starts[ep], max(lds.ep_starts[ep] + 1, lds.ep_ends[ep] - drop_k))
        ],
        dtype=np.int64,
    )
    all_sel = np.array(
        [idx for ep in selected_eps for idx in range(lds.ep_starts[ep], lds.ep_ends[ep])],
        dtype=np.int64,
    )

    sel_states = lds.states[all_sel]
    sel_actions = lds.actions[all_sel]
    sel_lat = lds.fetch_latents(torch.from_numpy(all_sel), device=torch.device("cpu"))
    k2 = model_cfg.num_kp * 2
    md = model_cfg.num_tokens * model_cfg.token_dim
    sel_tok = sel_lat[:, k2 : k2 + md].reshape(-1, model_cfg.token_dim)
    sel_glob = sel_lat[:, k2 + md : k2 + md + model_cfg.global_dim]

    policy = LatentCoFlowPolicy(model_cfg).to(device)
    policy.set_norm_stats(
        state_min=sel_states.min(dim=0).values,
        state_max=sel_states.max(dim=0).values,
        action_min=sel_actions.min(dim=0).values,
        action_max=sel_actions.max(dim=0).values,
        tok_mean=sel_tok.mean(dim=0),
        tok_std=sel_tok.std(dim=0),
        glob_mean=sel_glob.mean(dim=0),
        glob_std=sel_glob.std(dim=0),
    )

    ema_policy = copy.deepcopy(policy).eval()
    for p in ema_policy.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    def lr_lambda(step: int) -> float:
        if step < train_cfg.warmup_steps:
            return float(step + 1) / float(max(1, train_cfg.warmup_steps))
        prog = float(step - train_cfg.warmup_steps) / float(max(1, train_cfg.steps - train_cfg.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    sampler = _GPULatentSampler(lds, valid_anchors, model_cfg.n_obs_steps, model_cfg.horizon, device)
    ema_params = list(ema_policy.parameters())
    cur_params = list(policy.parameters())
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    state_ckpt = out / "latent_train_state.pt"
    start_step = 1
    if train_cfg.resume and state_ckpt.exists():
        blob = torch.load(state_ckpt, map_location=device, weights_only=False)
        policy.load_state_dict(blob["policy"])
        ema_policy.load_state_dict(blob["ema_policy"])
        optimizer.load_state_dict(blob["optimizer"])
        scheduler.load_state_dict(blob["scheduler"])
        start_step = int(blob["step"]) + 1
        print(f"  [LatentCoFlow RESUME] Resuming from step {start_step}", flush=True)

    t0 = time.perf_counter()
    last_stats: dict[str, float] = {}
    ema_loss_track: float | None = None
    skipped_spikes = 0

    policy.train()
    for step in range(start_step, train_cfg.steps + 1):
        lat_b, st_b, act_b = sampler.sample(train_cfg.batch_size)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(train_cfg.use_bf16 and device.type == "cuda")):
            loss, stats = policy.compute_loss(lat_b, st_b, act_b)
        loss_val = float(loss.detach())
        if not math.isfinite(loss_val) or (
            step > 1500 and ema_loss_track is not None and loss_val > max(0.35, 12.0 * ema_loss_track)
        ):
            skipped_spikes += 1
            optimizer.zero_grad(set_to_none=True)
            # Recover weights from stable EMA snapshot on sudden late-training divergence
            if skipped_spikes % 3 == 0:
                with torch.no_grad():
                    for cp, ep in zip(cur_params, ema_params, strict=True):
                        cp.copy_(ep)
            scheduler.step()
            continue
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(cur_params, train_cfg.grad_clip))
        if not math.isfinite(grad_norm):
            skipped_spikes += 1
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            continue
        optimizer.step()
        scheduler.step()
        ema_loss_track = loss_val if ema_loss_track is None else (0.98 * ema_loss_track + 0.02 * loss_val)

        # Vectorized fused EMA update
        d_ema = min(train_cfg.ema_decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, cur_params, 1.0 - d_ema)

        last_stats = stats
        if train_cfg.checkpoint_every > 0 and step % train_cfg.checkpoint_every == 0 and step < train_cfg.steps:
            tmp_ckpt = state_ckpt.with_suffix(".pt.tmp")
            torch.save(
                {
                    "step": step,
                    "policy": policy.state_dict(),
                    "ema_policy": ema_policy.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, state_ckpt)
        if step == 1 or step % train_cfg.log_freq == 0 or step == train_cfg.steps:
            dt_s = time.perf_counter() - t0
            print(
                f"  [LatentCoFlow step {step}/{train_cfg.steps} ({step/max(dt_s,1e-3):.0f} st/s)] "
                f"loss={stats['loss']:.4f} flow={stats['flow_loss']:.4f} vel={stats['vel_loss']:.4f}",
                flush=True,
            )

    wall = time.perf_counter() - t0
    peak_gb = float(torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0

    ema_policy.save_pretrained(out / "ema_checkpoint")
    meta = {
        "n_params": sum(p.numel() for p in ema_policy.parameters()),
        "vision_params_on_gpu": 0,
        "train_wall_seconds": round(wall, 2),
        "steps_per_second": round(train_cfg.steps / max(1e-6, wall), 1),
        "peak_train_mem_gb": round(peak_gb, 4),
        "final_loss": round(last_stats.get("loss", 0.0), 6),
        "compressed_dataset_ram_mb": lds.compressed_ram_mb,
        "stage": "stage1_latent_coflow",
    }
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ema_policy, meta


def train_latent_coflow_reflow(
    teacher_policy: LatentCoFlowPolicy,
    lds: CompressedLatentDataset,
    output_dir: str | Path,
    *,
    seed: int = 42,
    steps: int = 8_000,
    batch_size: int = 128,
    lr: float = 1.5e-4,
    teacher_ode_steps: int = 4,
    real_anchor_weight: float = 0.25,
    t0_prob: float = 0.35,
    drop_n_last_frames: int = 7,
    device: str = "cuda",
) -> tuple[LatentCoFlowPolicy, dict[str, Any]]:
    """Stage-2 Real-Anchored Latent 2-Rectification (CoFlow-Zip-2R) straightening 1-NFE ODE paths.

    Combines deterministic teacher couplings (x0, T(x0 | z)) with a real-data OT-CFM anchor
    (`real_anchor_weight`) to prevent teacher smoothing drift while enforcing straight t=0 flows.
    """
    torch.manual_seed(seed + 1000)
    np.random.seed(seed + 1000)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    teacher = copy.deepcopy(teacher_policy).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = copy.deepcopy(teacher_policy).to(dev).train()
    for p in student.parameters():
        p.requires_grad_(True)
    ema_student = copy.deepcopy(student).eval()
    for p in ema_student.parameters():
        p.requires_grad_(False)

    cfg = student.config
    drop_k = max(0, int(drop_n_last_frames))
    valid_anchors = np.array(
        [
            idx
            for ep, st in lds.ep_starts.items()
            for idx in range(st, max(st + 1, lds.ep_ends[ep] - drop_k))
        ],
        dtype=np.int64,
    )

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.95), fused=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    sampler = _GPULatentSampler(lds, valid_anchors, cfg.n_obs_steps, cfg.horizon, dev)
    ema_params = list(ema_student.parameters())
    stu_params = list(student.parameters())
    t0 = time.perf_counter()
    dt = 1.0 / float(teacher_ode_steps)
    last_loss = 0.0

    for step in range(1, steps + 1):
        lat_b, st_b, act_b = sampler.sample(batch_size)
        b = lat_b.shape[0]
        x0 = torch.randn((b, cfg.horizon, cfg.action_dim), device=dev, dtype=torch.float32)

        # Generate deterministic teacher coupling (x0, T(x0 | z)) strictly in latent space
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            cond_t = teacher.encode_observations(lat_b, st_b, training=False)
            x = x0.to(cond_t.dtype)
            for i in range(teacher_ode_steps):
                tc = torch.full((b,), i * dt, device=dev, dtype=cond_t.dtype)
                v1 = teacher.predict_velocity(x, tc, cond_t)
                tm = torch.full((b,), (i + 0.5) * dt, device=dev, dtype=cond_t.dtype)
                v2 = teacher.predict_velocity(x + 0.5 * dt * v1, tm, cond_t)
                x = x + dt * v2
            a1_hat = x.to(torch.float32)

        # Mix uniform t with strong t=0 emphasis for sharp 1-NFE straight trajectories
        t = torch.rand(b, device=dev)
        t = torch.where(torch.rand(b, device=dev) < t0_prob, torch.zeros_like(t), t).clamp(0.0, 1.0 - 1e-4)
        tv = t.view(b, 1, 1)
        xt = (1.0 - tv) * x0 + tv * a1_hat
        targ_v = a1_hat - x0

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            cond_s = student.encode_observations(lat_b, st_b, training=True)
            pred_v = student.predict_velocity(xt, t, cond_s)
            loss = F.mse_loss(pred_v, targ_v)
            if cfg.vel_consistency_weight > 0.0 and cfg.horizon > 1:
                loss = loss + cfg.vel_consistency_weight * F.mse_loss(
                    pred_v[:, 1:] - pred_v[:, :-1], targ_v[:, 1:] - targ_v[:, :-1]
                )
            # Real-data OT-CFM anchor prevents teacher smoothing drift during reflow
            if real_anchor_weight > 0.0:
                a1_real = student.normalize_action(act_b)
                x0_r = torch.randn_like(a1_real)
                t_r = torch.rand(b, device=dev)
                t_r = torch.where(torch.rand(b, device=dev) < 0.25, torch.zeros_like(t_r), t_r).clamp(0.0, 1.0 - 1e-4)
                tv_r = t_r.view(b, 1, 1)
                xt_r = (1.0 - tv_r) * x0_r + tv_r * a1_real
                targ_vr = a1_real - x0_r
                pred_vr = student.predict_velocity(xt_r, t_r, cond_s)
                l_anc = F.mse_loss(pred_vr, targ_vr)
                if cfg.vel_consistency_weight > 0.0 and cfg.horizon > 1:
                    l_anc = l_anc + cfg.vel_consistency_weight * F.mse_loss(
                        pred_vr[:, 1:] - pred_vr[:, :-1], targ_vr[:, 1:] - targ_vr[:, :-1]
                    )
                loss = loss + real_anchor_weight * l_anc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()

        d_ema = min(0.996, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, stu_params, 1.0 - d_ema)

        last_loss = float(loss.item())
        if step == 1 or step % 2000 == 0 or step == steps:
            print(f"  [LatentReflow-2R step {step}/{steps}] loss={last_loss:.4f}", flush=True)

    wall = time.perf_counter() - t0
    peak_gb = float(torch.cuda.max_memory_allocated() / 1e9) if dev.type == "cuda" else 0.0
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ema_student.save_pretrained(out / "ema_checkpoint")
    meta = {
        "n_params": sum(p.numel() for p in ema_student.parameters()),
        "vision_params_on_gpu": 0,
        "train_wall_seconds": round(wall, 2),
        "peak_train_mem_gb": round(peak_gb, 4),
        "final_loss": round(last_loss, 6),
        "real_anchor_weight": real_anchor_weight,
        "stage": "stage2_latent_2r_reflow_anchored",
    }
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ema_student, meta


def train_latent_meanflow(
    teacher_policy: LatentCoFlowPolicy,
    lds: CompressedLatentDataset,
    output_dir: str | Path,
    *,
    seed: int = 42,
    steps: int = 12_000,
    batch_size: int = 128,
    lr: float = 1.5e-4,
    teacher_ode_steps: int = 4,
    dir_align_weight: float = 0.15,
    vel_weight: float = 0.25,
    fd_eps: float = 2e-3,
    ema_decay: float = 0.996,
    drop_n_last_frames: int = 7,
    use_bf16: bool = True,
    device: str = "cuda",
) -> tuple[LatentCoFlowPolicy, dict[str, Any]]:
    """Stage-2 Directionally-Aligned MeanFlow Distillation (CoFlow-Zip v3-MF).

    Combines:
      1. Real-data instantaneous OT-CFM anchor (dt=0, 35% of batch) preventing teacher drift.
      2. MeanFlow Identity self-consistency over random intervals [r, t] (40% of batch) via
         O(eps^2) centered finite-difference directional derivative along (v*, 1).
      3. Direct 1-NFE endpoint coupling (t=0, dt=1, 25% of batch) from frozen 4-step Midpoint teacher.
      4. Directional cosine velocity alignment (OMP) eliminating low-velocity gradient starvation.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    teacher = copy.deepcopy(teacher_policy).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    mf_cfg = copy.deepcopy(teacher.config)
    mf_cfg.use_meanflow = True
    student = LatentCoFlowPolicy(mf_cfg).to(dev)
    student.load_state_dict(teacher.state_dict(), strict=False)
    for p in student.parameters():
        p.requires_grad_(True)
    ema_student = copy.deepcopy(student).eval()
    for p in ema_student.parameters():
        p.requires_grad_(False)

    drop_k = max(0, int(drop_n_last_frames))
    valid_anchors = np.array(
        [
            idx
            for ep in range(len(lds.ep_starts))
            for idx in range(lds.ep_starts[ep], max(lds.ep_starts[ep] + 1, lds.ep_ends[ep] - drop_k))
        ],
        dtype=np.int64,
    )
    sampler = _GPULatentSampler(lds, valid_anchors, mf_cfg.n_obs_steps, mf_cfg.horizon, dev)

    opt = torch.optim.AdamW(
        student.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.95), fused=(dev.type == "cuda")
    )
    warm = min(300, max(1, steps // 10))

    def _lr_mult(s: int) -> float:
        if s < warm:
            return float(s + 1) / float(warm)
        prog = float(s - warm) / float(max(1, steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    ema_p = list(ema_student.parameters())
    cur_p = list(student.parameters())
    t0 = time.perf_counter()
    last_loss = 0.0
    ema_loss_track: float | None = None
    skipped_spikes = 0

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    student.train()
    for step in range(1, steps + 1):
        lat_b, st_b, act_b = sampler.sample(batch_size)
        a1_real = student.normalize_action(act_b)
        x0 = torch.randn_like(a1_real)
        b_sz = x0.shape[0]
        b_inst = int(round(0.35 * b_sz))
        b_mf = int(round(0.40 * b_sz))
        b_end = b_sz - b_inst - b_mf

        # 1) Frozen teacher 4-step Midpoint endpoint couplings ONLY for the endpoint slice (fast!)
        with torch.inference_mode():
            cond_t = teacher.encode_observations(lat_b[b_inst + b_mf :], st_b[b_inst + b_mf :], training=False)
            x_cur = x0[b_inst + b_mf :].clone()
            dt_t = 1.0 / float(teacher_ode_steps)
            for k in range(teacher_ode_steps):
                tc = torch.full((b_end,), k * dt_t, device=dev, dtype=x_cur.dtype)
                tm = torch.full((b_end,), (k + 0.5) * dt_t, device=dev, dtype=x_cur.dtype)
                v1 = teacher.predict_velocity(x_cur, tc, cond_t)
                v2 = teacher.predict_velocity(x_cur + 0.5 * dt_t * v1, tm, cond_t)
                x_cur = x_cur + dt_t * v2
            a1_teacher = x_cur.clamp(-1.05, 1.05)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
            cond_s = student.encode_observations(lat_b, st_b, training=True)

            # Slice A: Instantaneous real-data OT-CFM anchor (dt = 0)
            t_a = torch.rand(b_inst, device=dev).clamp(1e-4, 1.0 - 1e-4)
            dt_a = torch.zeros_like(t_a)
            x_a = (1.0 - t_a.view(-1, 1, 1)) * x0[:b_inst] + t_a.view(-1, 1, 1) * a1_real[:b_inst]
            tgt_a = a1_real[:b_inst] - x0[:b_inst]

            # Slice B: MeanFlow Identity on random intervals [r, t] via centered FD directional derivative
            u1 = torch.rand(b_mf, device=dev)
            u2 = torch.rand(b_mf, device=dev)
            r_b = torch.minimum(u1, u2).clamp(0.0, 0.96)
            t_b = torch.maximum(u1, u2).clamp(0.04, 1.0 - fd_eps - 1e-4)
            dt_b = (t_b - r_b).clamp(min=fd_eps + 1e-4)
            v_b = a1_real[b_inst : b_inst + b_mf] - x0[b_inst : b_inst + b_mf]
            x_b = (1.0 - t_b.view(-1, 1, 1)) * x0[b_inst : b_inst + b_mf] + t_b.view(-1, 1, 1) * a1_real[b_inst : b_inst + b_mf]
            with torch.no_grad():
                cond_ema = ema_student.encode_observations(
                    lat_b[b_inst : b_inst + b_mf], st_b[b_inst : b_inst + b_mf], training=False
                )
                u_plus = ema_student.predict_velocity(x_b + fd_eps * v_b, t_b + fd_eps, cond_ema, dt=dt_b + fd_eps)
                u_minus = ema_student.predict_velocity(x_b - fd_eps * v_b, t_b - fd_eps, cond_ema, dt=(dt_b - fd_eps).clamp(min=0.0))
                dudt = ((u_plus - u_minus) / (2.0 * fd_eps)).clamp(-10.0, 10.0)
                tgt_b = (v_b - dt_b.view(-1, 1, 1) * dudt).detach()

            # Slice C: Full-interval 1-NFE endpoint (t = 0, dt = 1) directly targeting 4-step Midpoint teacher
            t_c = torch.zeros(b_end, device=dev)
            dt_c = torch.ones(b_end, device=dev)
            x_c = x0[b_inst + b_mf :]
            tgt_c = a1_teacher - x_c

            x_all = torch.cat([x_a, x_b, x_c], dim=0)
            t_all = torch.cat([t_a, t_b, t_c], dim=0)
            dt_all = torch.cat([dt_a, dt_b, dt_c], dim=0)
            tgt_all = torch.cat([tgt_a, tgt_b, tgt_c], dim=0)

            pred = student.predict_velocity(x_all, t_all, cond_s, dt=dt_all)
            l_mse = F.mse_loss(pred, tgt_all)
            l_vel = (
                F.mse_loss(pred[:, 1:] - pred[:, :-1], tgt_all[:, 1:] - tgt_all[:, :-1])
                if mf_cfg.horizon > 1
                else torch.tensor(0.0, device=dev)
            )
            # Directional cosine velocity alignment (OMP): scale-invariant angle supervision
            pred_flat = pred.reshape(b_sz, -1).to(torch.float32)
            tgt_flat = tgt_all.reshape(b_sz, -1).to(torch.float32)
            l_cos = (1.0 - F.cosine_similarity(pred_flat, tgt_flat, dim=-1, eps=1e-6)).mean()
            loss = l_mse + vel_weight * l_vel + dir_align_weight * l_cos

        loss_val = float(loss.detach())
        if not math.isfinite(loss_val) or (
            step > 1500 and ema_loss_track is not None and loss_val > max(0.5, 12.0 * ema_loss_track)
        ):
            skipped_spikes += 1
            opt.zero_grad(set_to_none=True)
            if skipped_spikes % 3 == 0:
                with torch.no_grad():
                    for cp, ep in zip(cur_p, ema_p, strict=True):
                        cp.copy_(ep)
            sched.step()
            continue

        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(cur_p, 1.0))
        if not math.isfinite(gn):
            skipped_spikes += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        opt.step()
        sched.step()
        ema_loss_track = loss_val if ema_loss_track is None else (0.98 * ema_loss_track + 0.02 * loss_val)

        d_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            torch._foreach_lerp_(ema_p, cur_p, 1.0 - d_ema)
        last_loss = loss_val
        if step == 1 or step % 2000 == 0 or step == steps:
            print(
                f"  [LatentMeanFlow step {step}/{steps}] loss={last_loss:.4f} "
                f"mse={float(l_mse.item()):.4f} cos={float(l_cos.item()):.4f}",
                flush=True,
            )

    wall = time.perf_counter() - t0
    peak_gb = float(torch.cuda.max_memory_allocated() / 1e9) if dev.type == "cuda" else 0.0
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ema_student.save_pretrained(out / "ema_checkpoint")
    meta = {
        "n_params": sum(p.numel() for p in ema_student.parameters()),
        "vision_params_on_gpu": 0,
        "train_wall_seconds": round(wall, 2),
        "peak_train_mem_gb": round(peak_gb, 4),
        "final_loss": round(last_loss, 6),
        "dir_align_weight": dir_align_weight,
        "fd_eps": fd_eps,
        "skipped_spikes": skipped_spikes,
        "stage": "stage2_latent_meanflow_dir_aligned",
    }
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ema_student, meta


def train_joint_coflow_zip(
    comp_cfg: CPUCompressorConfig,
    model_cfg: LatentCoFlowConfig,
    output_dir: str | Path,
    *,
    repo_id: str,
    image_key: str = "observation.image",
    resize_hw: tuple[int, int] | None = None,
    init_cpu_encoder: DeployedCPUEncoder | None = None,
    init_policy: LatentCoFlowPolicy | None = None,
    seed: int = 42,
    steps: int = 12_000,
    batch_size: int = 64,
    lr_encoder: float = 1.5e-4,
    lr_policy: float = 3e-4,
    weight_decay: float = 1e-4,
    ema_decay: float = 0.996,
    drop_n_last_frames: int = 7,
    use_bf16: bool = True,
    aug: CompressorAugConfig | None = None,
    qat_ste: bool = True,
    reflow_steps: int = 0,
    reflow_anchor_weight: float = 0.25,
    device: str = "cuda",
    log_freq: int = 2000,
) -> tuple[DeployedCPUEncoder, LatentCoFlowPolicy, dict[str, Any]]:
    """Stage-AB end-to-end joint alignment of CPU encoder (DWConv or RepDW v2) + LatentCoFlowPolicy.

    Co-adapts the lightweight CPU visual compressor jointly with the GPU rectified-flow policy
    under DrQ-v2 temporally-consistent replicate-padded random shift, photometric/sensor jitter,
    and Quantization-Aware Straight-Through Estimation (QAT-STE) for exact wire fidelity, then
    fuses RepDW branches into single-branch CPU convolutions (`0 MB` GPU vision VRAM at runtime)
    and optionally runs Stage-2 Real-Anchored Latent 2-Rectification (`reflow_steps > 0`).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    ds = load_image_dataset(repo_id, image_key, resize_hw=resize_hw)

    init_is_fused = bool(
        init_cpu_encoder is not None
        and getattr(init_cpu_encoder.encoder, "deploy", False)
    )
    if comp_cfg.arch == "coflow_zip_v3":
        encoder: nn.Module = PRISMRepDWCPUEncoder(comp_cfg, deploy=init_is_fused).to(dev)
    elif comp_cfg.arch == "coflow_zip_v2":
        encoder = RepDWCPUEncoder(comp_cfg, deploy=init_is_fused).to(dev)
    else:
        encoder = DWConvCPUEncoder(comp_cfg).to(dev)
    if init_cpu_encoder is not None and type(init_cpu_encoder.encoder) is type(encoder):
        encoder.load_state_dict(init_cpu_encoder.encoder.state_dict(), strict=True)
    for p in encoder.parameters():
        p.requires_grad_(True)

    policy = (
        copy.deepcopy(init_policy).to(dev)
        if init_policy is not None
        else LatentCoFlowPolicy(model_cfg).to(dev)
    )
    for p in policy.parameters():
        p.requires_grad_(True)

    if init_policy is None:
        # Compute normalization statistics from dataset & initial encoder pass on 512 frames
        sample_idx = np.linspace(0, len(ds.states) - 1, num=min(512, len(ds.states)), dtype=np.int64)
        with torch.no_grad():
            imgs_s = ds.get_images(sample_idx).to(dev, dtype=torch.float32) / 255.0
            pkt_s = encoder(imgs_s)
            tok_s = pkt_s.feat_tokens.reshape(-1, comp_cfg.token_dim).cpu()
            glob_s = pkt_s.global_vec.cpu()
        policy.set_norm_stats(
            state_min=ds.states.min(dim=0).values,
            state_max=ds.states.max(dim=0).values,
            action_min=ds.actions.min(dim=0).values,
            action_max=ds.actions.max(dim=0).values,
            tok_mean=tok_s.mean(dim=0),
            tok_std=tok_s.std(dim=0),
            glob_mean=glob_s.mean(dim=0),
            glob_std=glob_s.std(dim=0),
        )

    ema_encoder = copy.deepcopy(encoder).eval()
    ema_policy = copy.deepcopy(policy).eval()
    for p in list(ema_encoder.parameters()) + list(ema_policy.parameters()):
        p.requires_grad_(False)

    drop_k = max(0, int(drop_n_last_frames))
    valid_anchors = np.array(
        [
            idx
            for ep, st in ds.ep_starts.items()
            for idx in range(st, max(st + 1, ds.ep_ends[ep] - drop_k))
        ],
        dtype=np.int64,
    )
    obs_off = np.arange(-(model_cfg.n_obs_steps - 1), 1, dtype=np.int64)[None, :]
    act_off = np.arange(0, model_cfg.horizon, dtype=np.int64)[None, :]

    opt = torch.optim.AdamW(
        [
            {"params": encoder.parameters(), "lr": lr_encoder},
            {"params": policy.parameters(), "lr": lr_policy},
        ],
        weight_decay=weight_decay,
        betas=(0.9, 0.95),
    )
    warm = min(300, max(1, steps // 10))

    def _lr_mult(s: int) -> float:
        if s < warm:
            return float(s + 1) / float(warm)
        prog = float(s - warm) / float(max(1, steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    aug_cfg = aug or CompressorAugConfig()

    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    rng = np.random.default_rng(seed)
    ema_enc_p = list(ema_encoder.parameters())
    cur_enc_p = list(encoder.parameters())
    ema_pol_p = list(ema_policy.parameters())
    cur_pol_p = list(policy.parameters())
    t0 = time.perf_counter()
    last_stats: dict[str, float] = {}

    encoder.train()
    policy.train()
    for step in range(1, steps + 1):
        ch = rng.choice(valid_anchors, size=batch_size, replace=True)
        ep_ids = ds.episode_indices[ch].numpy()
        starts = np.array([ds.ep_starts[int(e)] for e in ep_ids], dtype=np.int64)[:, None]
        ends = np.array([ds.ep_ends[int(e)] for e in ep_ids], dtype=np.int64)[:, None]
        oi = np.clip(ch[:, None] + obs_off, starts, ends - 1)
        ai = np.clip(ch[:, None] + act_off, starts, ends - 1)

        b_sz, t_obs = oi.shape
        imgs_flat = ds.get_images(oi.reshape(-1)).to(dev, dtype=torch.float32, non_blocking=True) / 255.0
        if aug_cfg.enabled:
            imgs_seq = imgs_flat.reshape(b_sz, t_obs, *imgs_flat.shape[1:])
            imgs_seq = apply_temporal_drq_augmentation(imgs_seq, aug_cfg)
            imgs_flat = imgs_seq.reshape(b_sz * t_obs, *imgs_flat.shape[1:])
        st_b = ds.states[torch.from_numpy(oi)].to(dev, non_blocking=True)
        act_b = ds.actions[torch.from_numpy(ai)].to(dev, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
            pkt = encoder(imgs_flat)
            lat_raw = pkt.to_flat()
            if qat_ste:
                lat_raw = ste_quantize_wire(lat_raw, comp_cfg.latent_dtype)
            lat_flat = lat_raw.reshape(b_sz, t_obs, -1)
            loss, stats = policy.compute_loss(lat_flat, st_b, act_b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cur_enc_p + cur_pol_p, 1.0)
        opt.step()
        sched.step()

        d_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            torch._foreach_lerp_(ema_enc_p, cur_enc_p, 1.0 - d_ema)
            torch._foreach_lerp_(ema_pol_p, cur_pol_p, 1.0 - d_ema)

        last_stats = stats
        if step == 1 or step % log_freq == 0 or step == steps:
            dt_s = time.perf_counter() - t0
            print(
                f"  [JointCoFlowZip step {step}/{steps} ({step/max(dt_s,1e-3):.0f} st/s)] "
                f"loss={stats['loss']:.4f} flow={stats['flow_loss']:.4f} vel={stats['vel_loss']:.4f}",
                flush=True,
            )

    wall = time.perf_counter() - t0
    peak_gb = float(torch.cuda.max_memory_allocated() / 1e9) if dev.type == "cuda" else 0.0

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    enc_cpu = copy.deepcopy(ema_encoder).to("cpu").eval()
    export_cfg = copy.deepcopy(comp_cfg)
    if isinstance(enc_cpu, (RepDWCPUEncoder, PRISMRepDWCPUEncoder)):
        enc_cpu.fuse_reparam()
        export_cfg.reparam_fused = True
    enc_cpu = enc_cpu.to(memory_format=torch.channels_last)
    deployed = DeployedCPUEncoder(enc_cpu, export_cfg, precision=export_cfg.cpu_precision)
    deployed.save_pretrained(out / "cpu_encoder")
    ema_policy.save_pretrained(out / "ema_checkpoint")

    reflow_meta: dict[str, Any] | None = None
    if reflow_steps > 0:
        lds = encode_dataset_with_cpu_compressor(
            deployed,
            repo_id=repo_id,
            image_key=image_key,
            resize_hw=resize_hw,
            batch_size=max(64, batch_size),
            encode_on_gpu_if_avail=True,
        )
        _, reflow_meta = train_latent_coflow_reflow(
            ema_policy,
            lds,
            out / "reflow_2r",
            seed=seed,
            steps=reflow_steps,
            batch_size=128,
            lr=1.5e-4,
            teacher_ode_steps=4,
            real_anchor_weight=reflow_anchor_weight,
            drop_n_last_frames=drop_n_last_frames,
            device=device,
        )

    meta = {
        "stage": "stage_ab_joint_coflow_zip_v2" if comp_cfg.arch == "coflow_zip_v2" else "stage_ab_joint_coflow_zip",
        "arch": comp_cfg.arch,
        "reparam_fused": bool(export_cfg.reparam_fused),
        "qat_ste": bool(qat_ste),
        "cpu_encoder_params": sum(p.numel() for p in deployed.encoder.parameters()),
        "gpu_policy_params": sum(p.numel() for p in ema_policy.parameters()),
        "vision_params_on_gpu_at_inference": 0,
        "train_wall_seconds": round(wall, 2),
        "peak_train_mem_gb": round(peak_gb, 4),
        "final_loss": round(last_stats.get("loss", 0.0), 6),
        "steps": steps,
        "reflow_meta": reflow_meta,
    }
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return deployed, ema_policy, meta
