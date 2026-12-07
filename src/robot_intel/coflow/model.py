"""CoFlowPolicy: Compact Coordinate-Aware AdaLN-Zero Rectified-Flow Action-Chunking Policy.

Architecture & Training Innovations:
1. Pretrained ImageNet ResNet-18 visual backbone with SpatialSoftmax 2D keypoint
   extraction + global pooled context token (compact, geometry-preserving).
2. Lightweight AdaLN-Zero 1D Flow-Matching Transformer (DiT-1D, ~16M params)
   predicting continuous optimal-transport velocity fields over action chunks.
3. Logit-normal flow-timestep sampling + First-Order Action-Velocity Consistency
   loss for smooth, kinematically coherent multimodal trajectories.
4. Native batched N-candidate ODE generation (Euler / Heun midpoint) over shared
   visual conditioning for zero-overhead CoFlow-Infer test-time coherence.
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
import torchvision.models as tv_models


@dataclass
class CoFlowConfig:
    state_dim: int = 2
    action_dim: int = 2
    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8
    image_size: tuple[int, int] = (96, 96)
    crop_size: tuple[int, int] | None = (84, 84)
    pretrained_vision: bool = True
    spatial_softmax_kp: int = 64
    use_spatial_softmax: bool = True
    use_motion_tokens: bool = True
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    ffn_mult: int = 4
    dropout: float = 0.0
    # Training objective hyperparameters
    use_logit_normal: bool = True
    logit_normal_mean: float = 0.0
    logit_normal_std: float = 1.0
    logit_normal_uniform_mix: float = 0.2
    mask_padding: bool = False
    vel_consistency_weight: float = 0.25
    # Default ODE integration settings
    num_ode_steps: int = 8
    ode_solver: str = "euler"  # "euler" or "midpoint"
    # Normalization statistics (stored inside checkpoint)
    state_min: list[float] = field(default_factory=list)
    state_max: list[float] = field(default_factory=list)
    action_min: list[float] = field(default_factory=list)
    action_max: list[float] = field(default_factory=list)
    image_mean: list[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    image_std: list[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["image_size"] = list(self.image_size)
        d["crop_size"] = list(self.crop_size) if self.crop_size is not None else None
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CoFlowConfig:
        d = dict(data)
        d["image_size"] = tuple(d["image_size"])
        if d.get("crop_size") is not None:
            d["crop_size"] = tuple(d["crop_size"])
        return cls(**d)


class SpatialSoftmax2D(nn.Module):
    """Differentiable 2D Spatial Softmax extracting expected (x, y) keypoint coordinates."""

    def __init__(self, in_channels: int, num_kp: int = 64) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, num_kp, kernel_size=1)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: (B, C, H, W) -> returns (B, num_kp * 2) in [-1, 1]
        logits = self.proj(feat)
        b, k, h, w = logits.shape
        temp = self.temperature.clamp(min=0.1, max=10.0)
        attn = F.softmax(logits.reshape(b, k, h * w) / temp, dim=-1).reshape(b, k, h, w)

        ys = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        exp_x = (attn * grid_x[None, None, :, :]).sum(dim=(-2, -1))
        exp_y = (attn * grid_y[None, None, :, :]).sum(dim=(-2, -1))
        return torch.stack([exp_x, exp_y], dim=-1).reshape(b, k * 2)


class CoordinateVisionEncoder(nn.Module):
    """GroupNorm ResNet-18 encoder with multi-scale (layer2 11x11 + layer3 6x6) SpatialSoftmax.

    Replaces all BatchNorm2d layers with GroupNorm (preventing EMA/closed-loop BN stat drift)
    while keeping standard maxpool for <1 GB VRAM efficiency and extracting high-resolution
    11x11 (layer2) + 6x6 (layer3) sub-pixel 2D keypoints plus layer4 global context.
    """

    def __init__(
        self,
        pretrained: bool = True,
        num_kp: int = 64,
        d_model: int = 256,
        use_spatial_softmax: bool = True,
    ) -> None:
        super().__init__()
        self.use_spatial_softmax = use_spatial_softmax
        self.kp_dim = num_kp * 2 + (num_kp // 2) * 2
        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tv_models.resnet18(weights=weights)
        self.stem_l2 = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
        )
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        # Replace BatchNorm with GroupNorm so EMA weights and B=1 closed-loop
        # rollouts never suffer from running-stat drift (Chi et al., RSS 2023).
        self._replace_bn_with_gn(self.stem_l2)
        self._replace_bn_with_gn(self.layer3)
        self._replace_bn_with_gn(self.layer4)

        self.spatial_softmax_l2 = SpatialSoftmax2D(128, num_kp=num_kp)
        self.spatial_softmax_l3 = SpatialSoftmax2D(256, num_kp=num_kp // 2)
        self.pool_fallback = nn.Linear(128 + 256, self.kp_dim)
        self.kp_proj = nn.Sequential(
            nn.Linear(self.kp_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(512, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    @staticmethod
    def _replace_bn_with_gn(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                num_ch = child.num_features
                groups = 16 if num_ch % 16 == 0 else (8 if num_ch % 8 == 0 else 4)
                gn = nn.GroupNorm(groups, num_ch)
                with torch.no_grad():
                    if child.weight is not None:
                        gn.weight.copy_(child.weight)
                    if child.bias is not None:
                        gn.bias.copy_(child.bias)
                setattr(module, name, gn)
            else:
                CoordinateVisionEncoder._replace_bn_with_gn(child)

    def forward(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f2 = self.stem_l2(img)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        if self.use_spatial_softmax:
            kp2 = self.spatial_softmax_l2(f2)
            kp3 = self.spatial_softmax_l3(f3)
            kp_raw = torch.cat([kp2, kp3], dim=-1)
        else:
            kp_raw = self.pool_fallback(torch.cat([f2.mean(dim=(-2, -1)), f3.mean(dim=(-2, -1))], dim=-1))
        kp_tok = self.kp_proj(kp_raw)
        glob = f4.mean(dim=(-2, -1))
        glob_tok = self.global_proj(glob)
        return kp_tok, glob_tok, kp_raw

    @torch.inference_mode()
    def extract_keypoints(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (kp_l2 [B, num_kp, 2], kp_l3 [B, num_kp//2, 2]) in [-1, 1]."""
        f2 = self.stem_l2(img)
        f3 = self.layer3(f2)
        kp2 = self.spatial_softmax_l2(f2).reshape(img.shape[0], -1, 2)
        kp3 = self.spatial_softmax_l3(f3).reshape(img.shape[0], -1, 2)
        return kp2, kp3


class SinusoidalTimeEmbed(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) in [0, 1]
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(1, half - 1)
        )
        args = (t[:, None] * 1000.0) * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class AdaLNZeroFlowBlock(nn.Module):
    """DiT-style Transformer block with AdaLN-Zero flow-time modulation and cross-attention."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_cond = nn.LayerNorm(d_model, eps=1e-6)
        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
        )
        # 9 modulation params: (shift, scale, gate) x {self_attn, cross_attn, ffn}
        self.ada_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 9 * d_model),
        )
        nn.init.zeros_(self.ada_mod[-1].weight)
        nn.init.zeros_(self.ada_mod[-1].bias)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor, t_emb: torch.Tensor
    ) -> torch.Tensor:
        mods = self.ada_mod(t_emb).unsqueeze(1).chunk(9, dim=-1)
        sh1, sc1, g1, sh2, sc2, g2, sh3, sc3, g3 = mods

        h = self.norm1(x) * (1.0 + sc1) + sh1
        sa_out, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + g1 * sa_out

        h = self.norm2(x) * (1.0 + sc2) + sh2
        c = self.norm_cond(cond)
        ca_out, _ = self.cross_attn(h, c, c, need_weights=False)
        x = x + g2 * ca_out

        h = self.norm3(x) * (1.0 + sc3) + sh3
        x = x + g3 * self.ffn(h)
        return x


class CoFlowPolicy(nn.Module):
    """Compact Coordinate-Aware AdaLN-Zero Rectified-Flow Action-Chunking Policy."""

    def __init__(self, config: CoFlowConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model

        self.vision_encoder = CoordinateVisionEncoder(
            pretrained=config.pretrained_vision,
            num_kp=config.spatial_softmax_kp,
            d_model=d,
            use_spatial_softmax=config.use_spatial_softmax,
        )
        self.state_proj = nn.Sequential(
            nn.Linear(config.state_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.kp_vel_proj = nn.Sequential(
            nn.Linear(self.vision_encoder.kp_dim, d),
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
        self.obs_time_embed = nn.Parameter(torch.randn(1, config.n_obs_steps, 1, d) * 0.02)
        self.modality_embed = nn.Parameter(torch.randn(1, 1, 3, d) * 0.02)
        self.motion_embed = nn.Parameter(torch.randn(1, 2, d) * 0.02)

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

        # Register normalization buffers
        self.register_buffer("img_mean", torch.tensor(config.image_mean).view(1, 1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor(config.image_std).view(1, 1, 3, 1, 1))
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

    def _preprocess_images(self, images: torch.Tensor, training: bool) -> torch.Tensor:
        # images: (B, T_obs, 3, H, W) in [0, 1]
        if self.config.crop_size is not None:
            ch, cw = self.config.crop_size
            b, t_obs, c, h, w = images.shape
            if h > ch or w > cw:
                if training:
                    # Independent per-sample spatial random crop (consistent across T_obs)
                    tops = torch.randint(0, h - ch + 1, (b,), device=images.device)
                    lefts = torch.randint(0, w - cw + 1, (b,), device=images.device)
                    rows = tops[:, None] + torch.arange(ch, device=images.device)[None, :]
                    cols = lefts[:, None] + torch.arange(cw, device=images.device)[None, :]
                    batch_idx = torch.arange(b, device=images.device)[:, None, None, None, None]
                    t_idx = torch.arange(t_obs, device=images.device)[None, :, None, None, None]
                    c_idx = torch.arange(c, device=images.device)[None, None, :, None, None]
                    images = images[
                        batch_idx,
                        t_idx,
                        c_idx,
                        rows[:, None, None, :, None],
                        cols[:, None, None, None, :],
                    ]
                else:
                    top = (h - ch) // 2
                    left = (w - cw) // 2
                    images = images[:, :, :, top : top + ch, left : left + cw]
        return (images - self.img_mean) / self.img_std

    def encode_observations(
        self, images: torch.Tensor, states: torch.Tensor, *, training: bool = False
    ) -> torch.Tensor:
        """Encode observation history + 1st-order keypoint/state velocity tokens."""
        b, t_obs, c, h, w = images.shape
        imgs_norm = self._preprocess_images(images, training=training)
        kp_tok, glob_tok, kp_raw = self.vision_encoder(
            imgs_norm.reshape(b * t_obs, c, imgs_norm.shape[-2], imgs_norm.shape[-1])
        )
        kp_tok = kp_tok.reshape(b, t_obs, -1)
        glob_tok = glob_tok.reshape(b, t_obs, -1)
        kp_raw = kp_raw.reshape(b, t_obs, -1)

        s_norm = self.normalize_state(states)
        s_tok = self.state_proj(s_norm)

        # Stack 3 modality tokens per obs timestep: [kp, global_vis, state]
        tokens = torch.stack([kp_tok, glob_tok, s_tok], dim=2)  # (B, T_obs, 3, D)
        tokens = tokens + self.obs_time_embed[:, :t_obs] + self.modality_embed
        cond = tokens.reshape(b, t_obs * 3, -1)

        if self.config.use_motion_tokens and t_obs >= 2:
            dkp = self.kp_vel_proj(kp_raw[:, -1] - kp_raw[:, -2]).unsqueeze(1)
            ds = self.state_vel_proj(s_norm[:, -1] - s_norm[:, -2]).unsqueeze(1)
            motion = torch.cat([dkp, ds], dim=1) + self.motion_embed
            cond = torch.cat([cond, motion], dim=1)
        return cond

    def predict_velocity(
        self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        """Predict rectified-flow velocity field v_theta(x_t, t | cond)."""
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
        """Compute OT-CFM velocity matching loss + 1st-order action-velocity consistency loss."""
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
            flow_loss = ((pred_v - target_v).pow(2) * valid).sum() / (valid.sum() * self.config.action_dim).clamp_min(1.0)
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

        total_loss = flow_loss + self.config.vel_consistency_weight * vel_loss
        return total_loss, {
            "loss": float(total_loss.item()),
            "flow_loss": float(flow_loss.item()),
            "vel_loss": float(vel_loss.item()),
        }

    @torch.inference_mode()
    def sample_candidates(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        *,
        num_candidates: int = 1,
        num_steps: int | None = None,
        solver: str | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Generate N candidate action chunks (N, H, A) in ONE shared-conditioning GPU pass.

        Expects single-env inputs images: (1, T_obs, 3, H, W), states: (1, T_obs, S).
        """
        device = images.device
        steps = num_steps or self.config.num_ode_steps
        ode_solver = solver or self.config.ode_solver

        # Encode vision & state ONCE, then broadcast across N candidate flows
        cond_single = self.encode_observations(images, states, training=False)
        cond = cond_single.expand(num_candidates, -1, -1)

        x = torch.randn(
            (num_candidates, self.config.horizon, self.config.action_dim),
            device=device,
            dtype=cond.dtype,
            generator=generator,
        )
        dt = 1.0 / float(steps)

        for i in range(steps):
            t_cur = torch.full((num_candidates,), i * dt, device=device, dtype=cond.dtype)
            v1 = self.predict_velocity(x, t_cur, cond)
            if ode_solver == "midpoint":
                t_mid = torch.full((num_candidates,), (i + 0.5) * dt, device=device, dtype=cond.dtype)
                x_mid = x + 0.5 * dt * v1
                v2 = self.predict_velocity(x_mid, t_mid, cond)
                x = x + dt * v2
            else:
                x = x + dt * v1

        return self.unnormalize_action(x.to(torch.float32))

    def save_pretrained(self, save_dir: str | Path) -> Path:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(
            json.dumps(self.config.to_dict(), indent=2), encoding="utf-8"
        )
        torch.save(self.state_dict(), out / "model.pt")
        return out

    @classmethod
    def from_pretrained(cls, load_dir: str | Path, device: str = "cuda") -> CoFlowPolicy:
        src = Path(load_dir)
        cfg = CoFlowConfig.from_dict(json.loads((src / "config.json").read_text(encoding="utf-8")))
        cfg_no_dl = CoFlowConfig.from_dict(cfg.to_dict())
        cfg_no_dl.pretrained_vision = False
        policy = cls(cfg_no_dl)
        policy.config = cfg
        state_dict = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
        policy.load_state_dict(state_dict)
        policy.to(device)
        policy.eval()
        return policy
