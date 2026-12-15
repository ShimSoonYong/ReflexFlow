"""Stage-B latent rectified-flow policy trainer and GPU-resident latent sampler."""

from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from reflex_flow.coflow.core.interfaces import PolicyTrainer
from reflex_flow.coflow.core.types import CompressedLatentDataset
from reflex_flow.coflow.policies.latent_flow import LatentCoFlowConfig, LatentCoFlowPolicy
from reflex_flow.data_subsets import select_episode_indices


@dataclass
class TrainLatentCoFlowConfig:
    """Hyperparameters for Stage-B latent policy training on compressed observations."""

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
    drop_n_last_frames: int = 0
    use_bf16: bool = True
    log_freq: int = 4000
    device: str = "cuda"
    checkpoint_every: int = 0
    resume: bool = False


class GPULatentSampler:
    """Vectorized window sampler keeping compressed latent datasets resident on the training device."""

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


class LatentFlowTrainer(PolicyTrainer):
    """Trains a LatentCoFlowPolicy directly on pre-encoded latent trajectories."""

    def __init__(
        self,
        model_cfg: LatentCoFlowConfig,
        train_cfg: TrainLatentCoFlowConfig,
        lds: CompressedLatentDataset,
        output_dir: str | Path,
    ) -> None:
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.lds = lds
        self.output_dir = Path(output_dir)

    def fit(self) -> tuple[LatentCoFlowPolicy, dict[str, Any]]:
        torch.manual_seed(self.train_cfg.seed)
        np.random.seed(self.train_cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.train_cfg.seed)

        device = torch.device(self.train_cfg.device if torch.cuda.is_available() else "cpu")
        selected_eps = select_episode_indices(
            total_episodes=len(self.lds.ep_starts),
            fraction=self.train_cfg.data_fraction,
            seed=self.train_cfg.subset_seed,
        )
        drop_k = max(0, int(self.train_cfg.drop_n_last_frames))
        valid_anchors = np.array(
            [
                idx
                for ep in selected_eps
                for idx in range(
                    self.lds.ep_starts[ep], max(self.lds.ep_starts[ep] + 1, self.lds.ep_ends[ep] - drop_k)
                )
            ],
            dtype=np.int64,
        )
        all_sel = np.array(
            [idx for ep in selected_eps for idx in range(self.lds.ep_starts[ep], self.lds.ep_ends[ep])],
            dtype=np.int64,
        )

        sel_states = self.lds.states[all_sel]
        sel_actions = self.lds.actions[all_sel]
        sel_lat = self.lds.fetch_latents(torch.from_numpy(all_sel), device=torch.device("cpu"))
        k2 = self.model_cfg.num_kp * 2
        md = self.model_cfg.num_tokens * self.model_cfg.token_dim
        sel_tok = sel_lat[:, k2 : k2 + md].reshape(-1, self.model_cfg.token_dim)
        sel_glob = sel_lat[:, k2 + md : k2 + md + self.model_cfg.global_dim]

        policy = LatentCoFlowPolicy(self.model_cfg).to(device)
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
            lr=self.train_cfg.lr,
            weight_decay=self.train_cfg.weight_decay,
            betas=(0.9, 0.95),
            fused=(device.type == "cuda"),
        )

        def lr_lambda(step: int) -> float:
            if step < self.train_cfg.warmup_steps:
                return float(step + 1) / float(max(1, self.train_cfg.warmup_steps))
            prog = float(step - self.train_cfg.warmup_steps) / float(
                max(1, self.train_cfg.steps - self.train_cfg.warmup_steps)
            )
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        sampler = GPULatentSampler(
            self.lds, valid_anchors, self.model_cfg.n_obs_steps, self.model_cfg.horizon, device
        )
        ema_params = list(ema_policy.parameters())
        cur_params = list(policy.parameters())
        out = self.output_dir
        out.mkdir(parents=True, exist_ok=True)
        state_ckpt = out / "latent_train_state.pt"
        start_step = 1
        if self.train_cfg.resume and state_ckpt.exists():
            blob = torch.load(state_ckpt, map_location=device, weights_only=False)
            policy.load_state_dict(blob["policy"])
            ema_policy.load_state_dict(blob["ema_policy"])
            optimizer.load_state_dict(blob["optimizer"])
            scheduler.load_state_dict(blob["scheduler"])
            start_step = int(blob["step"]) + 1

        t0 = time.perf_counter()
        last_stats: dict[str, float] = {}
        ema_loss_track: float | None = None
        skipped_spikes = 0

        policy.train()
        for step in range(start_step, self.train_cfg.steps + 1):
            lat_b, st_b, act_b = sampler.sample(self.train_cfg.batch_size)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(self.train_cfg.use_bf16 and device.type == "cuda"),
            ):
                loss, stats = policy.compute_loss(lat_b, st_b, act_b)
            loss_val = float(loss.detach())
            if not math.isfinite(loss_val) or (
                step > 1500 and ema_loss_track is not None and loss_val > max(0.35, 12.0 * ema_loss_track)
            ):
                skipped_spikes += 1
                optimizer.zero_grad(set_to_none=True)
                if skipped_spikes % 3 == 0:
                    with torch.no_grad():
                        for cp, ep in zip(cur_params, ema_params, strict=True):
                            cp.copy_(ep)
                scheduler.step()
                continue
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(cur_params, self.train_cfg.grad_clip))
            if not math.isfinite(grad_norm):
                skipped_spikes += 1
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                continue
            optimizer.step()
            scheduler.step()
            ema_loss_track = loss_val if ema_loss_track is None else (0.98 * ema_loss_track + 0.02 * loss_val)

            d_ema = min(self.train_cfg.ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, cur_params, 1.0 - d_ema)

            last_stats = stats
            if self.train_cfg.checkpoint_every > 0 and step % self.train_cfg.checkpoint_every == 0 and step < self.train_cfg.steps:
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
            if step == 1 or step % self.train_cfg.log_freq == 0 or step == self.train_cfg.steps:
                dt_s = time.perf_counter() - t0
                print(
                    f"  [LatentCoFlow step {step}/{self.train_cfg.steps} ({step/max(dt_s,1e-3):.0f} st/s)] "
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
            "steps_per_second": round(self.train_cfg.steps / max(1e-6, wall), 1),
            "peak_train_mem_gb": round(peak_gb, 4),
            "final_loss": round(last_stats.get("loss", 0.0), 6),
            "compressed_dataset_ram_mb": self.lds.compressed_ram_mb,
            "stage": "stage1_latent_coflow",
        }
        (out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ema_policy, meta


def train_latent_coflow(
    model_cfg: LatentCoFlowConfig,
    train_cfg: TrainLatentCoFlowConfig,
    lds: CompressedLatentDataset,
    output_dir: str | Path,
) -> tuple[LatentCoFlowPolicy, dict[str, Any]]:
    """Functional entry point delegating to `LatentFlowTrainer`."""
    return LatentFlowTrainer(model_cfg, train_cfg, lds, output_dir).fit()
