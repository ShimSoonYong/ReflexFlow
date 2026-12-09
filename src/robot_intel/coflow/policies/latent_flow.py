"""Zero-vision-VRAM latent rectified-flow action-chunking policy."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_intel.coflow.model import SinusoidalTimeEmbed
from robot_intel.coflow.policies.blocks import FastAdaLNZeroFlowBlock


@dataclass
class LatentCoFlowConfig:
    """Architecture, observation schema, flow-matching, and normalization parameters."""

    num_kp: int = 48
    num_tokens: int = 8
    token_dim: int = 64
    global_dim: int = 64
    state_dim: int = 2
    action_dim: int = 2
    n_obs_steps: int = 2
    n_cameras: int = 1
    horizon: int = 16
    n_action_steps: int = 8
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    ffn_mult: int = 4
    dropout: float = 0.0
    use_motion_tokens: bool = True
    kp_noise_std: float = 0.003
    kp_shift_std: float = 0.0
    tok_noise_std: float = 0.01
    state_noise_std: float = 0.003
    use_logit_normal: bool = True
    logit_normal_mean: float = 0.0
    logit_normal_std: float = 1.0
    logit_normal_uniform_mix: float = 0.2
    vel_consistency_weight: float = 0.25
    num_ode_steps: int = 4
    ode_solver: str = "midpoint"
    use_meanflow: bool = False
    kp_groups: int = 1
    use_accel_tokens: bool = False
    action_horizon_decay: float = 1.0
    use_identity_latent_norm: bool = False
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
    def from_dict(cls, data: dict[str, Any]) -> LatentCoFlowConfig:
        valid = {k: v for k, v in dict(data).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class LatentCoFlowPolicy(nn.Module):
    """Latent rectified-flow action-chunking policy implementing ActionFlowPolicy."""

    def __init__(self, config: LatentCoFlowConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        kp_dim = config.num_kp * 2

        self.kp_proj = nn.Sequential(nn.Linear(kp_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.kp_groups = max(1, int(config.kp_groups))
        if self.kp_groups > 1:
            if config.num_kp % self.kp_groups != 0:
                raise ValueError(f"num_kp={config.num_kp} must be divisible by kp_groups={self.kp_groups}")
            g_dim = (config.num_kp // self.kp_groups) * 2
            self.kp_group_proj: nn.Module | None = nn.Sequential(
                nn.Linear(g_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d)
            )
            self.kp_group_embed: nn.Parameter | None = nn.Parameter(torch.randn(1, 1, self.kp_groups, d) * 0.02)
        else:
            self.kp_group_proj = None
            self.kp_group_embed = None

        self.tok_proj = nn.Sequential(nn.Linear(config.token_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.tok_slot_embed = nn.Parameter(torch.randn(1, 1, config.num_tokens, d) * 0.02)
        self.glob_proj = nn.Sequential(nn.Linear(config.global_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.state_proj = nn.Sequential(nn.Linear(config.state_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))

        self.kp_vel_proj = nn.Sequential(nn.Linear(kp_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.tok_vel_proj = nn.Sequential(nn.Linear(config.token_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.state_vel_proj = nn.Sequential(nn.Linear(config.state_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))

        self.obs_time_embed = nn.Parameter(torch.randn(1, config.n_obs_steps * config.n_cameras, 1, d) * 0.02)
        n_mod_slots = 3 + config.num_tokens + (self.kp_groups if self.kp_groups > 1 else 0)
        self.modality_embed = nn.Parameter(torch.randn(1, 1, n_mod_slots, d) * 0.02)
        self.motion_embed = nn.Parameter(torch.randn(1, 3, d) * 0.02)
        if config.use_accel_tokens:
            self.kp_acc_proj: nn.Module | None = nn.Sequential(
                nn.Linear(kp_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d)
            )
            self.state_acc_proj: nn.Module | None = nn.Sequential(
                nn.Linear(config.state_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d)
            )
            self.accel_embed: nn.Parameter | None = nn.Parameter(torch.randn(1, 2, d) * 0.02)
        else:
            self.kp_acc_proj = None
            self.state_acc_proj = None
            self.accel_embed = None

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
            [FastAdaLNZeroFlowBlock(d, config.n_heads, config.ffn_mult, config.dropout) for _ in range(config.n_layers)]
        )
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.final_mod[-1].weight)
        nn.init.zeros_(self.final_mod[-1].bias)
        self.action_out = nn.Linear(d, config.action_dim)
        nn.init.zeros_(self.action_out.weight)
        nn.init.zeros_(self.action_out.bias)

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

    def unpack_flat_latents(self, flat_latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        b, t_slots, _ = flat_latents.shape
        t_obs = states.shape[1]
        kp, tok, glob = self.unpack_flat_latents(flat_latents)
        tok_n = (tok - self.tok_mean) / self.tok_std
        glob_n = (glob - self.glob_mean) / self.glob_std
        s_n = self.normalize_state(states)
        s_n_slots = s_n.repeat_interleave(t_slots // t_obs, dim=1) if (t_slots != t_obs and t_slots % t_obs == 0) else s_n

        if training:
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
        kp_emb = self.kp_proj(kp_flat).unsqueeze(2)
        tok_emb = self.tok_proj(tok_n) + self.tok_slot_embed
        glob_emb = self.glob_proj(glob_n).unsqueeze(2)
        s_emb = self.state_proj(s_n_slots).unsqueeze(2)

        if self.kp_group_proj is not None and self.kp_group_embed is not None:
            kp_g_emb = self.kp_group_proj(kp.reshape(b, t_slots, self.kp_groups, -1)) + self.kp_group_embed
            per_t = torch.cat([kp_emb, kp_g_emb, tok_emb, glob_emb, s_emb], dim=2)
        else:
            per_t = torch.cat([kp_emb, tok_emb, glob_emb, s_emb], dim=2)
        per_t = per_t + self.obs_time_embed[:, :t_slots] + self.modality_embed
        cond = per_t.reshape(b, t_slots * per_t.shape[2], -1)

        if self.config.use_motion_tokens and t_obs >= 2:
            stride = max(1, t_slots // t_obs)
            dkp = self.kp_vel_proj(kp_flat[:, -1] - kp_flat[:, -1 - stride]).unsqueeze(1)
            dtok = self.tok_vel_proj((tok_n[:, -1] - tok_n[:, -1 - stride]).mean(dim=1)).unsqueeze(1)
            ds = self.state_vel_proj(s_n[:, -1] - s_n[:, -2]).unsqueeze(1)
            cond = torch.cat([cond, torch.cat([dkp, dtok, ds], dim=1) + self.motion_embed], dim=1)
            if (
                self.kp_acc_proj is not None
                and self.state_acc_proj is not None
                and self.accel_embed is not None
                and t_obs >= 3
            ):
                akp = self.kp_acc_proj(
                    kp_flat[:, -1] - 2.0 * kp_flat[:, -1 - stride] + kp_flat[:, -1 - 2 * stride]
                ).unsqueeze(1)
                ast = self.state_acc_proj(s_n[:, -1] - 2.0 * s_n[:, -2] + s_n[:, -3]).unsqueeze(1)
                cond = torch.cat([cond, torch.cat([akp, ast], dim=1) + self.accel_embed], dim=1)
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
        return self.action_out(self.final_norm(h) * (1.0 + sc) + sh)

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
        device = flat_latents.device
        steps = num_steps or self.config.num_ode_steps
        ode_solver = solver or self.config.ode_solver

        cond = self.encode_observations(flat_latents, states, training=False).expand(num_candidates, -1, -1)
        x = torch.randn(
            (num_candidates, self.config.horizon, self.config.action_dim),
            device=device,
            dtype=cond.dtype,
            generator=generator,
        )
        dt = 1.0 / float(steps)
        dt_vec = torch.full((num_candidates,), dt, device=device, dtype=cond.dtype) if self.config.use_meanflow else None
        dt_zero = torch.zeros((num_candidates,), device=device, dtype=cond.dtype) if self.config.use_meanflow else None
        for i in range(steps):
            t_cur = torch.full((num_candidates,), i * dt, device=device, dtype=cond.dtype)
            if ode_solver == "midpoint":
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
