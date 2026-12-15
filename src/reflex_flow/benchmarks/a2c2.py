"""A2C2-style GPU Residual Action Chunk Corrector comparator for dual-system VLA evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from reflex_flow.coflow.policies.blocks import ActionChunkModule, FastAdaLNZeroFlowBlock, SinusoidalTimeEmbed


@dataclass
class A2C2Config:
    """Configuration for the GPU-resident ResNet visual residual corrector."""

    state_dim: int = 8
    action_dim: int = 7
    n_obs_steps: int = 2
    n_cameras: int = 2
    horizon: int = 8
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 3
    ffn_mult: int = 3
    residual_bound: float = 0.30
    pretrained_vision: bool = False
    state_min: list[float] | None = None
    state_max: list[float] | None = None
    action_min: list[float] | None = None
    action_max: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> A2C2Config:
        valid = {k: v for k, v in dict(data).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class A2C2ResidualPolicy(ActionChunkModule):
    """GPU vision + residual chunk corrector head (competing on dGPU VRAM with System-2 VLA)."""

    def __init__(self, config: A2C2Config) -> None:
        super().__init__(
            config.state_dim,
            config.action_dim,
            config.state_min,
            config.state_max,
            config.action_min,
            config.action_max,
        )
        self.config = config
        d = config.d_model

        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if config.pretrained_vision else None
        backbone = tv_models.resnet18(weights=weights)
        # Keep ResNet-18 feature extractor on GPU to represent GPU-resident S1 vision cost
        self.vis_stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
            backbone.avgpool,
        )
        self.vis_proj = nn.Sequential(nn.Linear(512, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.state_proj = nn.Sequential(
            nn.Linear(config.state_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d)
        )
        self.s2_proj = nn.Sequential(
            nn.Linear(config.action_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d)
        )
        self.s2_pos = nn.Parameter(torch.randn(1, config.horizon, d) * 0.02)
        self.obs_embed = nn.Parameter(torch.randn(1, config.n_obs_steps * (config.n_cameras + 1), d) * 0.02)
        self.delay_proj = nn.Sequential(nn.Linear(2, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))

        self.action_in = nn.Linear(config.action_dim, d)
        self.action_pos = nn.Parameter(torch.randn(1, config.horizon, d) * 0.02)
        self.time_embed = SinusoidalTimeEmbed(d)
        self.blocks = nn.ModuleList(
            [FastAdaLNZeroFlowBlock(d, config.n_heads, config.ffn_mult, 0.0) for _ in range(config.n_layers)]
        )
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        mod_out = cast(nn.Linear, self.final_mod[-1])
        nn.init.zeros_(mod_out.weight)
        nn.init.zeros_(mod_out.bias)
        self.action_out = nn.Linear(d, config.action_dim)
        nn.init.zeros_(self.action_out.weight)
        nn.init.zeros_(self.action_out.bias)

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def set_norm_stats(
        self,
        state_min: torch.Tensor,
        state_max: torch.Tensor,
        action_min: torch.Tensor,
        action_max: torch.Tensor,
    ) -> None:
        self.set_bounds(state_min, state_max, action_min, action_max, self.config)

    def forward(
        self,
        imgs: torch.Tensor,  # (B, T_obs * C_cam, 3, H, W) on GPU
        states: torch.Tensor,  # (B, T_obs, S)
        s2_plan: torch.Tensor,  # (B, H, A)
        plan_mask: torch.Tensor,  # (B, 1)
        delay_age: torch.Tensor,  # (B, 1)
    ) -> torch.Tensor:
        b, n_slots, c, h, w = imgs.shape
        img_mean = cast(torch.Tensor, self.img_mean)
        img_std = cast(torch.Tensor, self.img_std)
        norm_imgs = (imgs.reshape(b * n_slots, c, h, w) - img_mean) / img_std
        vis = self.vis_stem(norm_imgs).flatten(1)
        vis_tok = self.vis_proj(vis).reshape(b, n_slots, -1)
        st_tok = self.state_proj(self.normalize_state(states))
        obs_tok = torch.cat([vis_tok, st_tok], dim=1) + self.obs_embed[:, : n_slots + states.shape[1]]

        s2_norm = self.normalize_action(s2_plan)
        mask_3d = plan_mask.view(b, 1, 1)
        s2_tok = (self.s2_proj(s2_norm * mask_3d) + self.s2_pos) * mask_3d
        delay_tok = self.delay_proj(
            torch.cat([delay_age.view(b, 1).clamp(0.0, 1.0), plan_mask.view(b, 1).clamp(0.0, 1.0)], dim=-1)
        ).unsqueeze(1)
        cond = torch.cat([obs_tok, s2_tok, delay_tok], dim=1)

        t0 = torch.zeros(b, device=imgs.device, dtype=imgs.dtype)
        t_emb = self.time_embed(t0)
        x = self.action_in(s2_norm * mask_3d) + self.action_pos
        for blk in self.blocks:
            x = blk(x, cond, t_emb)
        sh, sc = self.final_mod(t_emb).unsqueeze(1).chunk(2, dim=-1)
        v = self.action_out(self.final_norm(x) * (1.0 + sc) + sh)
        rb = float(self.config.residual_bound)
        staleness_gate = 0.15 + 0.85 * delay_age.view(b, 1, 1).clamp(0.0, 1.0)
        delta = mask_3d * staleness_gate * (rb * torch.tanh(v / max(1e-4, rb))) + (1.0 - mask_3d) * v
        return self.unnormalize_action((s2_norm * mask_3d + delta).clamp(-1.05, 1.05))

    def compute_loss(
        self,
        imgs: torch.Tensor,
        states: torch.Tensor,
        actions_gt: torch.Tensor,
        s2_plan: torch.Tensor,
        plan_mask: torch.Tensor,
        delay_age: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pred = self.normalize_action(self.forward(imgs, states, s2_plan, plan_mask, delay_age))
        gt = self.normalize_action(actions_gt)
        s2_norm = self.normalize_action(s2_plan)
        mask_3d = plan_mask.view(imgs.shape[0], 1, 1)
        l1 = F.smooth_l1_loss(pred, gt, beta=0.05)
        vel = F.mse_loss(pred[:, 1:] - pred[:, :-1], gt[:, 1:] - gt[:, :-1])
        res_reg = ((pred - s2_norm).pow(2) * mask_3d).mean()
        total = l1 + 0.25 * vel + 0.02 * res_reg
        return total, {"loss": float(total.item()), "l1": float(l1.item()), "vel": float(vel.item())}

    def save_pretrained(self, save_dir: str | Path) -> None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(self.config.to_dict(), indent=2), encoding="utf-8")
        torch.save(self.state_dict(), out / "model.pt")

    @classmethod
    def from_pretrained(cls, save_dir: str | Path, device: str = "cpu") -> A2C2ResidualPolicy:
        p = Path(save_dir)
        cfg = A2C2Config.from_dict(json.loads((p / "config.json").read_text(encoding="utf-8")))
        model = cls(cfg).to(device)
        sd = torch.load(p / "model.pt", map_location=device, weights_only=True)
        model.load_state_dict(sd, strict=True)
        return model.eval()
