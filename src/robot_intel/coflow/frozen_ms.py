"""CoFlow-FS: Frozen Multi-Scale Visual Priors + Coordinate-Aware Rectified-Flow Transformer.

Key architectural idea:
  1. Extract multi-scale spatial feature maps from a frozen ImageNet-pretrained
     ResNet-18 (`layer2`: 128x12x12 fine geometry + `layer3`: 256x6x6 semantics),
     eliminating 95% of backpropagation FLOPs and preventing visual overfitting in
     low-data regimes while preserving 2x higher spatial resolution than layer4.
  2. Train a lightweight Coordinate-Aware Spatial-Keypoint Adapter (multi-scale
     linear SpatialSoftmax + learned 2D spatial attention tokens) coupled to a
     compact 4-layer AdaLN-Zero DiT-1D Rectified-Flow action generator (~4.3M
     trainable params) using Logit-Normal OT-CFM + First-Order Velocity Consistency
     + EMA weights.
  3. Deploy with CoFlow-Infer (batched N-candidate overlap-coherent + consensus
     sampling) for real-time closed-loop control on either consumer GPUs OR CPUs.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from robot_intel.coflow.inference import CoFlowInferConfig, select_coherent_chunk
from robot_intel.coflow.model import AdaLNZeroFlowBlock, SinusoidalTimeEmbed
from robot_intel.coflow.train import load_ram_dataset
from robot_intel.data_subsets import select_episode_indices
from robot_intel.env_paths import project_root
from robot_intel.metrics import EpisodeResult, InferenceProfiler, SeedEvalMetrics


@dataclass
class CoFlowFSConfig:
    state_dim: int = 2
    action_dim: int = 2
    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8
    image_size: tuple[int, int] = (96, 96)
    f2_channels: int = 128
    f3_channels: int = 256
    kp_l2: int = 64
    kp_l3: int = 64
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    ffn_mult: int = 4
    dropout: float = 0.0
    use_logit_normal: bool = True
    logit_normal_mean: float = 0.0
    logit_normal_std: float = 1.0
    vel_consistency_weight: float = 0.25
    feature_noise_std: float = 0.02
    state_noise_std: float = 0.005
    num_ode_steps: int = 4
    ode_solver: str = "midpoint"
    state_min: list[float] = field(default_factory=list)
    state_max: list[float] = field(default_factory=list)
    action_min: list[float] = field(default_factory=list)
    action_max: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["image_size"] = list(self.image_size)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CoFlowFSConfig:
        d = dict(data)
        d["image_size"] = tuple(d["image_size"])
        return cls(**d)


class FrozenMultiScaleResNet18(nn.Module):
    """Frozen ImageNet ResNet-18 feature extractor returning (layer2, layer3) spatial maps."""

    def __init__(self) -> None:
        super().__init__()
        backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        self.stem_l2 = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
        )
        self.layer3 = backbone.layer3
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.inference_mode()
    def forward(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # img: (B, 3, H, W) in [0, 1]
        x = (img - self.img_mean) / self.img_std
        f2 = self.stem_l2(x)
        f3 = self.layer3(f2)
        return f2, f3


class LinearSpatialSoftmax(nn.Module):
    """Ultra-fast linear 2D Spatial Softmax extracting (x, y) keypoints AND attention-pooled features."""

    def __init__(self, in_channels: int, num_kp: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_channels, num_kp)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # feat: (B, C, H, W)
        b, c, h, w = feat.shape
        flat = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)  # (B, HW, C)
        logits = self.proj(flat)  # (B, HW, K)
        temp = self.temperature.clamp(min=0.1, max=10.0)
        attn = F.softmax(logits / temp, dim=1)  # (B, HW, K)

        ys = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)  # (HW, 2)

        # Expected 2D keypoints: (B, K, 2) -> (B, K*2)
        kps = torch.einsum("bnk,nd->bkd", attn, coords).reshape(b, -1)
        # Global mean feature: (B, C)
        glob = flat.mean(dim=1)
        return kps, glob


class CoFlowFSHead(nn.Module):
    """Trainable Coordinate-Aware Spatial-Keypoint Adapter + AdaLN-Zero Rectified-Flow Transformer."""

    def __init__(self, config: CoFlowFSConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model

        self.ss_l2 = LinearSpatialSoftmax(config.f2_channels, config.kp_l2)
        self.ss_l3 = LinearSpatialSoftmax(config.f3_channels, config.kp_l3)

        self.kp_l2_proj = nn.Sequential(
            nn.Linear(config.kp_l2 * 2, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d)
        )
        self.kp_l3_proj = nn.Sequential(
            nn.Linear(config.kp_l3 * 2, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d)
        )
        self.glob_proj = nn.Sequential(
            nn.Linear(config.f2_channels + config.f3_channels, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.state_proj = nn.Sequential(
            nn.Linear(config.state_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d)
        )

        # 4 conditioning tokens per obs timestep: [kp_l2, kp_l3, global_vis, state]
        self.obs_time_embed = nn.Parameter(torch.randn(1, config.n_obs_steps, 1, d) * 0.02)
        self.modality_embed = nn.Parameter(torch.randn(1, 1, 4, d) * 0.02)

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

    def encode_features(
        self, f2: torch.Tensor, f3: torch.Tensor, states: torch.Tensor, *, training: bool = False
    ) -> torch.Tensor:
        # f2: (B, T_obs, C2, H2, W2), f3: (B, T_obs, C3, H3, W3), states: (B, T_obs, S)
        b, t_obs = f2.shape[:2]
        if training and self.config.feature_noise_std > 0:
            f2 = f2 + torch.randn_like(f2) * self.config.feature_noise_std
            f3 = f3 + torch.randn_like(f3) * self.config.feature_noise_std

        kp2, g2 = self.ss_l2(f2.reshape(b * t_obs, *f2.shape[2:]))
        kp3, g3 = self.ss_l3(f3.reshape(b * t_obs, *f3.shape[2:]))

        t_kp2 = self.kp_l2_proj(kp2).reshape(b, t_obs, -1)
        t_kp3 = self.kp_l3_proj(kp3).reshape(b, t_obs, -1)
        t_glob = self.glob_proj(torch.cat([g2, g3], dim=-1)).reshape(b, t_obs, -1)

        s_norm = self.normalize_state(states)
        if training and self.config.state_noise_std > 0:
            s_norm = s_norm + torch.randn_like(s_norm) * self.config.state_noise_std
        t_state = self.state_proj(s_norm)

        tokens = torch.stack([t_kp2, t_kp3, t_glob, t_state], dim=2)  # (B, T_obs, 4, D)
        tokens = tokens + self.obs_time_embed[:, :t_obs] + self.modality_embed
        return tokens.reshape(b, t_obs * 4, -1)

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
        f2: torch.Tensor,
        f3: torch.Tensor,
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
            t = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)
        else:
            t = torch.rand(b, device=device).clamp(1e-4, 1.0 - 1e-4)

        t_view = t.view(b, 1, 1)
        x_t = (1.0 - t_view) * x0 + t_view * a1
        target_v = a1 - x0

        cond = self.encode_features(f2, f3, states, training=True)
        pred_v = self.predict_velocity(x_t, t, cond)

        if action_is_pad is not None:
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
            if action_is_pad is not None:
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
        f2: torch.Tensor,
        f3: torch.Tensor,
        states: torch.Tensor,
        *,
        num_candidates: int = 1,
        num_steps: int | None = None,
        solver: str | None = None,
    ) -> torch.Tensor:
        """Generate N normalized candidate action chunks (N, H, A) from shared features."""
        device = states.device
        steps = num_steps or self.config.num_ode_steps
        ode_solver = solver or self.config.ode_solver

        cond_single = self.encode_features(f2, f3, states, training=False)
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
    def from_pretrained(cls, load_dir: str | Path, device: str = "cpu") -> CoFlowFSHead:
        src = Path(load_dir)
        cfg = CoFlowFSConfig.from_dict(json.loads((src / "config.json").read_text(encoding="utf-8")))
        head = cls(cfg)
        head.load_state_dict(torch.load(src / "model.pt", map_location="cpu", weights_only=True))
        head.to(device).eval()
        return head


def load_or_extract_frozen_features(
    repo_id: str,
    image_key: str,
    resize_hw: tuple[int, int] | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Extract and cache frozen ImageNet ResNet-18 (layer2, layer3) maps once in ./.cache/coflow_ram/."""
    slug = repo_id.replace("/", "__")
    size_tag = f"{resize_hw[0]}x{resize_hw[1]}" if resize_hw else "native"
    cache_path = project_root() / ".cache" / "coflow_ram" / f"{slug}_{size_tag}_r18ms.pt"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    ds = load_ram_dataset(repo_id, image_key, resize_hw=resize_hw)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    extractor = FrozenMultiScaleResNet18().to(dev)
    n = ds.images.shape[0]
    f2_list, f3_list = [], []
    bs = 256
    t0 = time.perf_counter()
    print(f"Extracting frozen ResNet-18 multi-scale features for {repo_id} ({n} frames on {dev})...", flush=True)
    with torch.inference_mode():
        for i in range(0, n, bs):
            batch = ds.images[i : i + bs].to(dev, dtype=torch.float32) / 255.0
            f2, f3 = extractor(batch)
            f2_list.append(f2.to("cpu", dtype=torch.float16))
            f3_list.append(f3.to("cpu", dtype=torch.float16))
    f2_all = torch.cat(f2_list, dim=0).contiguous()
    f3_all = torch.cat(f3_list, dim=0).contiguous()
    print(
        f"Extracted {repo_id} features in {time.perf_counter()-t0:.1f}s: "
        f"f2={tuple(f2_all.shape)}, f3={tuple(f3_all.shape)}",
        flush=True,
    )
    blob = {
        "f2": f2_all,
        "f3": f3_all,
        "states": ds.states,
        "actions": ds.actions,
        "episode_indices": ds.episode_indices,
        "ep_starts": ds.ep_starts,
        "ep_ends": ds.ep_ends,
    }
    torch.save(blob, cache_path)
    return blob


def train_coflow_fs(
    model_cfg: CoFlowFSConfig,
    *,
    repo_id: str,
    image_key: str,
    output_dir: str | Path,
    resize_hw: tuple[int, int] | None = None,
    data_fraction: float = 1.0,
    subset_seed: int = 42,
    seed: int = 42,
    steps: int = 12_000,
    batch_size: int = 64,
    lr: float = 4e-4,
    weight_decay: float = 1e-4,
    warmup_steps: int = 400,
    ema_decay: float = 0.995,
    log_freq: int = 1000,
    num_threads: int = 8,
    device: str = "auto",
) -> tuple[CoFlowFSHead, dict[str, Any]]:
    """Train CoFlow-FS head cleanly on GPU or multi-core CPU with EMA and cosine LR."""
    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    if dev.type == "cpu":
        torch.set_num_threads(num_threads)

    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    blob = load_or_extract_frozen_features(repo_id, image_key, resize_hw=resize_hw, device=str(dev))
    f2_all: torch.Tensor = blob["f2"]
    f3_all: torch.Tensor = blob["f3"]
    states_all: torch.Tensor = blob["states"]
    actions_all: torch.Tensor = blob["actions"]
    ep_idx_all: torch.Tensor = blob["episode_indices"]
    ep_starts: dict[int, int] = blob["ep_starts"]
    ep_ends: dict[int, int] = blob["ep_ends"]

    selected_eps = select_episode_indices(len(ep_starts), data_fraction, seed=subset_seed)
    valid_anchors = np.array(
        [idx for ep in selected_eps for idx in range(ep_starts[ep], ep_ends[ep])], dtype=np.int64
    )

    head = CoFlowFSHead(model_cfg).to(dev)
    head.set_norm_stats(
        state_min=states_all[valid_anchors].min(dim=0).values,
        state_max=states_all[valid_anchors].max(dim=0).values,
        action_min=actions_all[valid_anchors].min(dim=0).values,
        action_max=actions_all[valid_anchors].max(dim=0).values,
    )

    ema_head = copy.deepcopy(head).eval()
    for p in ema_head.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))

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
    head.train()
    use_amp = dev.type == "cuda"

    for step in range(1, steps + 1):
        chosen = rng.choice(valid_anchors, size=batch_size, replace=True)
        eids = ep_idx_all[chosen].numpy()
        starts = np.array([ep_starts[int(e)] for e in eids], dtype=np.int64)[:, None]
        ends = np.array([ep_ends[int(e)] for e in eids], dtype=np.int64)[:, None]

        obs_idx = torch.from_numpy(np.clip(chosen[:, None] + obs_offsets, starts, ends - 1))
        raw_act = chosen[:, None] + act_offsets
        act_pad = torch.from_numpy(raw_act >= ends).to(dev)
        act_idx = torch.from_numpy(np.clip(raw_act, starts, ends - 1))

        f2_b = f2_all[obs_idx].to(dev, dtype=torch.float32)
        f3_b = f3_all[obs_idx].to(dev, dtype=torch.float32)
        s_b = states_all[obs_idx].to(dev)
        a_b = actions_all[act_idx].to(dev)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, ld = head.compute_loss(f2_b, f3_b, s_b, a_b, action_is_pad=act_pad)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        decay = min(ema_decay, (1.0 + step) / (10.0 + step)) if step < 200 else ema_decay
        with torch.no_grad():
            for p_e, p_c in zip(ema_head.parameters(), head.parameters(), strict=True):
                p_e.lerp_(p_c, 1.0 - decay)
            for b_e, b_c in zip(ema_head.buffers(), head.buffers(), strict=True):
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
                f"  [CoFlow-FS step {step:5d}/{steps}] loss={rec['loss']:.4f} "
                f"(flow={rec['flow_loss']:.4f}, vel={rec['vel_loss']:.4f}) "
                f"{rec['steps_per_s']:.1f} step/s on {dev.type}",
                flush=True,
            )

    wall_s = time.perf_counter() - t_start
    out_dir = Path(output_dir)
    ckpt = ema_head.save_pretrained(out_dir / "ema_checkpoint")
    meta = {
        "trainable_params": sum(p.numel() for p in ema_head.parameters()),
        "device_used": str(dev),
        "selected_episodes_count": len(selected_eps),
        "train_wall_seconds": round(wall_s, 2),
        "final_loss": loss_curve[-1]["loss"] if loss_curve else None,
        "loss_curve": loss_curve,
        "checkpoint_dir": str(ckpt),
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ema_head, meta


@torch.inference_mode()
def evaluate_coflow_fs_env(
    head: CoFlowFSHead,
    infer_cfg: CoFlowInferConfig,
    *,
    env_type: str,
    env_task: str,
    experiment_name: str,
    seeds: list[int],
    n_episodes: int,
    data_fraction: float = 1.0,
    policy_source: str = "coflow_fs_local",
    resize_hw: tuple[int, int] | None = None,
    output_dir: Path | None = None,
    max_failure_videos: int = 3,
    save_success_videos: int = 1,
    num_threads: int = 8,
) -> list[SeedEvalMetrics]:
    """Closed-loop multi-seed evaluation of CoFlow-FS + CoFlow-Infer on GPU or CPU."""
    from collections import deque

    from lerobot.envs import close_envs, make_env, make_env_config
    from lerobot.utils.io_utils import write_video
    from lerobot.utils.random_utils import set_seed

    dev = next(head.parameters()).device
    if dev.type == "cpu":
        torch.set_num_threads(num_threads)
    device_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "Intel Core Ultra 9 386H (CPU)"

    extractor = FrozenMultiScaleResNet18().to(dev).eval()
    head.eval()

    env_cfg = make_env_config(env_type, task=env_task)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    tg, group = next(iter(envs.items()))
    _, env = next(iter(group.items()))
    fps = int(env.unwrapped.metadata.get("render_fps", env_cfg.fps or 10))
    max_steps = int(env.call("_max_episode_steps")[0])

    seed_runs: list[SeedEvalMetrics] = []
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M%S")
    n_obs = head.config.n_obs_steps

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
                f2_q: deque[torch.Tensor] = deque()
                f3_q: deque[torch.Tensor] = deque()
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
                        # Only extract CNN features when needed for queue history / replanning
                        if len(act_q) <= n_obs:
                            f2_step, f3_step = extractor(img_t)
                            if len(f2_q) == 0:
                                for _ in range(n_obs):
                                    f2_q.append(f2_step)
                                    f3_q.append(f3_step)
                                    st_q.append(state_t)
                            else:
                                f2_q.popleft()
                                f2_q.append(f2_step)
                                f3_q.popleft()
                                f3_q.append(f3_step)
                                st_q.popleft()
                                st_q.append(state_t)

                        if len(act_q) == 0:
                            f2_seq = torch.stack(list(f2_q), dim=1)
                            f3_seq = torch.stack(list(f3_q), dim=1)
                            st_seq = torch.stack(list(st_q), dim=1)
                            cands_norm = head.sample_candidates_norm(
                                f2_seq,
                                f3_seq,
                                st_seq,
                                num_candidates=infer_cfg.num_candidates,
                                num_steps=infer_cfg.num_steps,
                                solver=infer_cfg.solver,
                            )
                            chosen_norm, exec_h, diag = select_coherent_chunk(cands_norm, prev_ov, infer_cfg)
                            diag_hist.append(diag)
                            chosen = head.unnormalize_action(chosen_norm)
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
                {f"mean_{k}": float(np.mean([d[k] for d in diag_hist])) for k in ("overlap_rms", "jerk_rms", "dispersion", "exec_horizon")}
                if diag_hist
                else {}
            )
            sm = SeedEvalMetrics(
                run_id=f"{experiment_name}_s{seed}_{stamp}",
                experiment_name=experiment_name,
                tier="tier1",
                policy_family="coflow_fs",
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
