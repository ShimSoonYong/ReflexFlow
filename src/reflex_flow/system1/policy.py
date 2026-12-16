"""System-1 ReflexFlow: off-GPU CPU reactive residual rectified-flow policy."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from reflex_flow.coflow.policies.blocks import ActionChunkModule, FastAdaLNZeroFlowBlock, SinusoidalTimeEmbed


@dataclass
class ReflexFlowConfig:
    """Architecture, observation/action schema, and anchored flow-matching parameters."""

    num_kp: int = 48
    num_tokens: int = 8
    token_dim: int = 64
    global_dim: int = 64
    state_dim: int = 8
    action_dim: int = 7
    n_obs_steps: int = 2
    n_cameras: int = 2
    horizon: int = 8
    n_action_steps: int = 4
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    ffn_mult: int = 3
    dropout: float = 0.0
    max_delay_steps: int = 16
    residual_bound: float = 0.18
    use_motion_tokens: bool = True
    p_uncond_drop: float = 0.10
    kp_noise_std: float = 0.001
    tok_noise_std: float = 0.003
    state_noise_std: float = 0.001
    use_logit_normal: bool = True
    logit_normal_mean: float = 0.0
    logit_normal_std: float = 1.0
    logit_normal_uniform_mix: float = 0.3
    one_step_anchor_weight: float = 2.0
    vel_consistency_weight: float = 0.30
    action_horizon_decay: float = 0.96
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
    def from_dict(cls, data: dict[str, Any]) -> ReflexFlowConfig:
        valid = {k: v for k, v in dict(data).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class ReflexFlowPolicy(ActionChunkModule):
    """Off-GPU CPU reactive residual policy correcting delayed System-2 VLA action chunks.

    Conditions on:
      - Off-GPU OmniRepDW stereo visual latent packets (keypoints, spatial features, global summary) + motion deltas;
      - Proprioceptive history and first-order state velocity;
      - Time-aligned System-2 reference slice `s2_plan`, gated by `plan_mask` and normalized `delay_age`.

    Predicts a 1-NFE anchored rectified-flow action chunk in FP32 OpenVINO IR (+0.0 MB dGPU VRAM).
    """

    def __init__(self, config: ReflexFlowConfig) -> None:
        super().__init__(
            config.state_dim,
            config.action_dim,
            config.state_min or None,
            config.state_max or None,
            config.action_min or None,
            config.action_max or None,
        )
        self.config = config
        d = config.d_model
        kp_dim = config.num_kp * 2

        self.kp_proj = nn.Sequential(nn.Linear(kp_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.tok_proj = nn.Sequential(nn.Linear(config.token_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.tok_slot_embed = nn.Parameter(torch.randn(1, 1, config.num_tokens, d) * 0.02)
        self.glob_proj = nn.Sequential(nn.Linear(config.global_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.state_proj = nn.Sequential(nn.Linear(config.state_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))

        self.kp_vel_proj = nn.Sequential(nn.Linear(kp_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.tok_vel_proj = nn.Sequential(nn.Linear(config.token_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.state_vel_proj = nn.Sequential(nn.Linear(config.state_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))

        self.obs_time_embed = nn.Parameter(torch.randn(1, config.n_obs_steps * config.n_cameras, 1, d) * 0.02)
        n_mod_slots = 3 + config.num_tokens
        self.modality_embed = nn.Parameter(torch.randn(1, 1, n_mod_slots, d) * 0.02)
        self.motion_embed = nn.Parameter(torch.randn(1, 3, d) * 0.02)

        # System-2 plan context + staleness/mask embeddings
        self.s2_plan_proj = nn.Sequential(
            nn.Linear(config.action_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.s2_plan_pos = nn.Parameter(torch.randn(1, config.horizon, d) * 0.02)
        self.delay_proj = nn.Sequential(nn.Linear(2, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))

        self.action_in = nn.Linear(config.action_dim, d)
        self.action_pos = nn.Parameter(torch.randn(1, config.horizon, d) * 0.02)
        self.time_embed = SinusoidalTimeEmbed(d)

        self.blocks = nn.ModuleList(
            [FastAdaLNZeroFlowBlock(d, config.n_heads, config.ffn_mult, config.dropout) for _ in range(config.n_layers)]
        )
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        mod_out = cast(nn.Linear, self.final_mod[-1])
        nn.init.zeros_(mod_out.weight)
        nn.init.zeros_(mod_out.bias)
        self.action_out = nn.Linear(d, config.action_dim)
        # Zero init ensures ReflexFlow initially reproduces the System-2 anchor cleanly.
        nn.init.zeros_(self.action_out.weight)
        nn.init.zeros_(self.action_out.bias)
        # Dedicated unconditional head prevents plan_mask=0 gradients from polluting anchored residuals.
        self.uncond_out = nn.Linear(d, config.action_dim)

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
        self.set_bounds(state_min, state_max, action_min, action_max, self.config)
        for attr, val, cfg_key in [
            ("tok_mean", tok_mean, "tok_mean"),
            ("tok_std", tok_std.clamp(min=1e-4), "tok_std"),
            ("glob_mean", glob_mean, "glob_mean"),
            ("glob_std", glob_std.clamp(min=1e-4), "glob_std"),
        ]:
            buf = getattr(self, attr)
            buf.copy_(val.to(buf.device, dtype=torch.float32))
            setattr(self.config, cfg_key, [float(x) for x in val.cpu().tolist()])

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
        s2_plan_norm: torch.Tensor,
        plan_mask: torch.Tensor,
        delay_age: torch.Tensor,
        *,
        training: bool = False,
    ) -> torch.Tensor:
        """Build conditioning token sequence from compressed vision, proprio, and System-2 plan."""
        b = flat_latents.shape[0]
        t_obs = self.config.n_obs_steps
        n_cams = self.config.n_cameras
        t_slots = t_obs * n_cams

        kp, tok, glob = self.unpack_flat_latents(flat_latents)
        tok_mean = cast(torch.Tensor, self.tok_mean)
        tok_std = cast(torch.Tensor, self.tok_std)
        glob_mean = cast(torch.Tensor, self.glob_mean)
        glob_std = cast(torch.Tensor, self.glob_std)
        tok_n = (tok - tok_mean) / tok_std
        glob_n = (glob - glob_mean) / glob_std
        s_n = self.normalize_state(states)
        s_n_slots = s_n.repeat_interleave(n_cams, dim=1) if n_cams > 1 else s_n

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
        tok_emb = self.tok_proj(tok_n) + self.tok_slot_embed
        glob_emb = self.glob_proj(glob_n).unsqueeze(2)
        s_emb = self.state_proj(s_n_slots).unsqueeze(2)

        per_t = torch.cat([kp_emb, tok_emb, glob_emb, s_emb], dim=2)
        per_t = per_t + self.obs_time_embed[:, :t_slots] + self.modality_embed
        cond = per_t.reshape(b, t_slots * per_t.shape[2], -1)

        if self.config.use_motion_tokens and t_obs >= 2:
            # For stacked [t-1 cam0..C-1, t cam0..C-1], index diff across obs step stride n_cams
            kp_last = kp_flat[:, -1]
            kp_prev = kp_flat[:, -1 - n_cams]
            tok_last = tok_n[:, -1]
            tok_prev = tok_n[:, -1 - n_cams]
            dkp = self.kp_vel_proj(kp_last - kp_prev).unsqueeze(1)
            dtok = self.tok_vel_proj((tok_last - tok_prev).mean(dim=1)).unsqueeze(1)
            ds = self.state_vel_proj(s_n[:, -1] - s_n[:, -2]).unsqueeze(1)
            cond = torch.cat([cond, torch.cat([dkp, dtok, ds], dim=1) + self.motion_embed], dim=1)

        mask_3d = plan_mask.view(b, 1, 1)
        s2_ctx = (self.s2_plan_proj(s2_plan_norm * mask_3d) + self.s2_plan_pos) * mask_3d
        delay_vec = torch.cat(
            [
                delay_age.view(b, 1).clamp(0.0, 1.0),
                plan_mask.view(b, 1).clamp(0.0, 1.0),
            ],
            dim=-1,
        )
        delay_tok = self.delay_proj(delay_vec).unsqueeze(1)
        return torch.cat([cond, s2_ctx, delay_tok], dim=1)

    def _backbone_features(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t)
        h = self.action_in(x_t) + self.action_pos
        for blk in self.blocks:
            h = blk(h, cond, t_emb)
        sh, sc = self.final_mod(t_emb).unsqueeze(1).chunk(2, dim=-1)
        return self.final_norm(h) * (1.0 + sc) + sh

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        plan_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feat = self._backbone_features(x_t, t, cond)
        v_res = self.action_out(feat)
        if plan_mask is None:
            return v_res
        mask_3d = plan_mask.view(x_t.shape[0], 1, 1)
        return mask_3d * v_res + (1.0 - mask_3d) * self.uncond_out(feat)

    def _anchored_1nfe_step(
        self,
        flat_latents: torch.Tensor,
        states: torch.Tensor,
        s2_plan_norm: torch.Tensor,
        plan_mask: torch.Tensor,
        delay_age: torch.Tensor,
        *,
        training: bool = False,
    ) -> torch.Tensor:
        """Compute bounded 1-NFE action chunk around the masked System-2 reference plan."""
        b = flat_latents.shape[0]
        cond = self.encode_observations(
            flat_latents, states, s2_plan_norm, plan_mask, delay_age, training=training
        )
        mask_3d = plan_mask.view(b, 1, 1)
        x0 = s2_plan_norm * mask_3d
        t0 = torch.zeros(b, device=flat_latents.device, dtype=flat_latents.dtype)
        feat = self._backbone_features(x0, t0, cond)
        v_res = self.action_out(feat)
        v_unc = self.uncond_out(feat)
        # Staleness-gated bounded residual preserves System-2 semantics at d=0 and scales reflex authority under lag.
        res_bound = float(self.config.residual_bound)
        staleness_gate = 0.10 + 0.90 * delay_age.view(b, 1, 1).clamp(0.0, 1.0)
        v_bounded = mask_3d * staleness_gate * (res_bound * torch.tanh(v_res / max(1e-4, res_bound))) + (1.0 - mask_3d) * v_unc
        return (x0 + v_bounded).clamp(-1.05, 1.05)

    def forward(
        self,
        flat_latents: torch.Tensor,
        states: torch.Tensor,
        s2_plan: torch.Tensor,
        plan_mask: torch.Tensor,
        delay_age: torch.Tensor,
    ) -> torch.Tensor:
        """Static 1-NFE OpenVINO-exportable forward pass returning unnormalized action chunks (B, H, A)."""
        s2_norm = self.normalize_action(s2_plan)
        act_norm = self._anchored_1nfe_step(
            flat_latents, states, s2_norm, plan_mask, delay_age, training=False
        )
        return self.unnormalize_action(act_norm)

    def compute_loss(
        self,
        flat_latents: torch.Tensor,
        states: torch.Tensor,
        actions_gt: torch.Tensor,
        s2_plan: torch.Tensor,
        plan_mask: torch.Tensor,
        delay_age: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Anchored residual flow matching + explicit 1-NFE endpoint and jerk losses."""
        b = actions_gt.shape[0]
        device = actions_gt.device
        a1 = self.normalize_action(actions_gt)
        s2_norm = self.normalize_action(s2_plan)
        mask_3d = plan_mask.view(b, 1, 1)

        # Flow source is clean System-2 anchor when masked, or Gaussian prior when unmasked (ReflexFlow-Alone).
        eps = torch.randn_like(a1)
        x0 = mask_3d * s2_norm + (1.0 - mask_3d) * eps

        if self.config.use_logit_normal:
            u = torch.randn(b, device=device) * self.config.logit_normal_std + self.config.logit_normal_mean
            t_ln = torch.sigmoid(u)
            t_uni = torch.rand(b, device=device)
            t = torch.where(
                torch.rand(b, device=device) < self.config.logit_normal_uniform_mix,
                t_uni,
                t_ln,
            ).clamp(1e-4, 1.0 - 1e-4)
        else:
            t = torch.rand(b, device=device).clamp(1e-4, 1.0 - 1e-4)

        t_view = t.view(b, 1, 1)
        x_t = (1.0 - t_view) * x0 + t_view * a1
        target_v = a1 - x0

        cond = self.encode_observations(
            flat_latents, states, s2_norm, plan_mask, delay_age, training=True
        )
        pred_v = self.predict_velocity(x_t, t, cond, plan_mask=plan_mask)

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

        # Direct 1-NFE endpoint anchor loss at t=0 + anchored residual regularization
        a_1nfe = self._anchored_1nfe_step(
            flat_latents, states, s2_norm, plan_mask, delay_age, training=True
        )
        one_step_loss = F.smooth_l1_loss(a_1nfe, a1, beta=0.05)
        res_reg = ((a_1nfe - s2_norm).pow(2) * mask_3d).mean()

        if self.config.vel_consistency_weight > 0.0 and self.config.horizon > 1:
            vel_flow = F.mse_loss(pred_v[:, 1:] - pred_v[:, :-1], target_v[:, 1:] - target_v[:, :-1])
            vel_1nfe = F.mse_loss(a_1nfe[:, 1:] - a_1nfe[:, :-1], a1[:, 1:] - a1[:, :-1])
            vel_loss = 0.5 * (vel_flow + vel_1nfe)
        else:
            vel_loss = torch.tensor(0.0, device=device, dtype=pred_v.dtype)

        total = (
            0.15 * flow_loss
            + self.config.one_step_anchor_weight * one_step_loss
            + self.config.vel_consistency_weight * vel_loss
            + 0.05 * res_reg
        )
        return total, {
            "loss": float(total.item()),
            "flow_loss": float(flow_loss.item()),
            "one_step_loss": float(one_step_loss.item()),
            "vel_loss": float(vel_loss.item()),
        }

    @torch.inference_mode()
    def sample_candidates(
        self,
        flat_latents: torch.Tensor,
        states: torch.Tensor,
        s2_plan: torch.Tensor | None = None,
        plan_mask: torch.Tensor | None = None,
        delay_age: torch.Tensor | None = None,
        *,
        num_candidates: int = 1,
        num_steps: int = 1,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample N action chunks using 1-NFE anchored inference or k-step Euler refinement."""
        b = flat_latents.shape[0]
        device = flat_latents.device
        dtype = flat_latents.dtype

        if s2_plan is None:
            s2_plan = torch.zeros((b, self.config.horizon, self.config.action_dim), device=device, dtype=dtype)
            plan_mask_t = torch.zeros((b, 1), device=device, dtype=dtype)
        else:
            plan_mask_t = (
                plan_mask.to(device=device, dtype=dtype)
                if plan_mask is not None
                else torch.ones((b, 1), device=device, dtype=dtype)
            )
        delay_t = (
            delay_age.to(device=device, dtype=dtype)
            if delay_age is not None
            else torch.zeros((b, 1), device=device, dtype=dtype)
        )

        if num_steps <= 1 and num_candidates == 1:
            return self.forward(flat_latents, states, s2_plan, plan_mask_t, delay_t)

        s2_norm = self.normalize_action(s2_plan)
        cond = self.encode_observations(
            flat_latents, states, s2_norm, plan_mask_t, delay_t, training=False
        ).expand(num_candidates, -1, -1)
        m3 = plan_mask_t.view(b, 1, 1).expand(num_candidates, -1, -1)
        anchor = s2_norm.expand(num_candidates, -1, -1)
        noise = torch.randn(
            (num_candidates, self.config.horizon, self.config.action_dim),
            device=device,
            dtype=dtype,
            generator=generator,
        )
        x = m3 * anchor + (1.0 - m3) * noise
        if num_candidates > 1:
            x = x + m3 * (0.02 * noise)

        dt = 1.0 / float(max(1, num_steps))
        for i in range(max(1, num_steps)):
            t_vec = torch.full((num_candidates,), i * dt, device=device, dtype=dtype)
            v = self.predict_velocity(x, t_vec, cond, plan_mask=plan_mask_t.expand(num_candidates, -1))
            if i == 0 and num_steps == 1:
                rb = float(self.config.residual_bound)
                v = m3 * (rb * torch.tanh(v / max(1e-4, rb))) + (1.0 - m3) * v
            x = x + dt * v
        return self.unnormalize_action(x.clamp(-1.05, 1.05))

    def save_pretrained(self, save_dir: str | Path) -> None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(self.config.to_dict(), indent=2), encoding="utf-8")
        torch.save(self.state_dict(), out / "model.pt")

    @classmethod
    def from_pretrained(cls, save_dir: str | Path, device: str = "cpu") -> ReflexFlowPolicy:
        p = Path(save_dir)
        cfg = ReflexFlowConfig.from_dict(json.loads((p / "config.json").read_text(encoding="utf-8")))
        model = cls(cfg).to(device)
        sd = torch.load(p / "model.pt", map_location=device, weights_only=True)
        model.load_state_dict(sd, strict=True)
        return model.eval()
