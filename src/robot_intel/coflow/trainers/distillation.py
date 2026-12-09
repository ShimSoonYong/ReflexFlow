"""Stage-2 flow straightening distillers: real-anchored 2-rectification and exact-interval MeanFlow."""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from robot_intel.coflow.core.interfaces import PolicyTrainer
from robot_intel.coflow.core.types import CompressedLatentDataset
from robot_intel.coflow.policies.latent_flow import LatentCoFlowPolicy
from robot_intel.coflow.trainers.latent_flow import GPULatentSampler


class ReflowDistiller(PolicyTrainer):
    """Real-anchored Stage-2 latent 2-rectification distiller."""

    def __init__(
        self,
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
        drop_n_last_frames: int = 0,
        device: str = "cuda",
    ) -> None:
        self.teacher_policy = teacher_policy
        self.lds = lds
        self.output_dir = Path(output_dir)
        self.seed = seed
        self.steps = steps
        self.batch_size = batch_size
        self.lr = lr
        self.teacher_ode_steps = teacher_ode_steps
        self.real_anchor_weight = real_anchor_weight
        self.t0_prob = t0_prob
        self.drop_n_last_frames = drop_n_last_frames
        self.device = device

    def fit(self) -> tuple[LatentCoFlowPolicy, dict[str, Any]]:
        torch.manual_seed(self.seed + 1000)
        np.random.seed(self.seed + 1000)
        dev = torch.device(self.device if torch.cuda.is_available() else "cpu")

        teacher = copy.deepcopy(self.teacher_policy).to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        student = copy.deepcopy(self.teacher_policy).to(dev).train()
        for p in student.parameters():
            p.requires_grad_(True)
        ema_student = copy.deepcopy(student).eval()
        for p in ema_student.parameters():
            p.requires_grad_(False)

        cfg = student.config
        drop_k = max(0, int(self.drop_n_last_frames))
        valid_anchors = np.array(
            [idx for ep, st in self.lds.ep_starts.items() for idx in range(st, max(st + 1, self.lds.ep_ends[ep] - drop_k))],
            dtype=np.int64,
        )
        opt = torch.optim.AdamW(
            student.parameters(), lr=self.lr, weight_decay=1e-4, betas=(0.9, 0.95), fused=(dev.type == "cuda")
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.steps, eta_min=self.lr * 0.05)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        sampler = GPULatentSampler(self.lds, valid_anchors, cfg.n_obs_steps, cfg.horizon, dev)
        ema_params = list(ema_student.parameters())
        stu_params = list(student.parameters())
        t0 = time.perf_counter()
        dt = 1.0 / float(self.teacher_ode_steps)
        last_loss = 0.0

        for step in range(1, self.steps + 1):
            lat_b, st_b, act_b = sampler.sample(self.batch_size)
            b = lat_b.shape[0]
            x0 = torch.randn((b, cfg.horizon, cfg.action_dim), device=dev, dtype=torch.float32)

            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                cond_t = teacher.encode_observations(lat_b, st_b, training=False)
                x = x0.to(cond_t.dtype)
                for i in range(self.teacher_ode_steps):
                    tc = torch.full((b,), i * dt, device=dev, dtype=cond_t.dtype)
                    v1 = teacher.predict_velocity(x, tc, cond_t)
                    tm = torch.full((b,), (i + 0.5) * dt, device=dev, dtype=cond_t.dtype)
                    v2 = teacher.predict_velocity(x + 0.5 * dt * v1, tm, cond_t)
                    x = x + dt * v2
                a1_hat = x.to(torch.float32)

            t = torch.rand(b, device=dev)
            t = torch.where(torch.rand(b, device=dev) < self.t0_prob, torch.zeros_like(t), t).clamp(0.0, 1.0 - 1e-4)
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
                if self.real_anchor_weight > 0.0:
                    a1_real = student.normalize_action(act_b)
                    x0_r = torch.randn_like(a1_real)
                    t_r = torch.rand(b, device=dev)
                    t_r = torch.where(torch.rand(b, device=dev) < 0.25, torch.zeros_like(t_r), t_r).clamp(0.0, 1.0 - 1e-4)
                    tv_r = t_r.view(b, 1, 1)
                    pred_vr = student.predict_velocity((1.0 - tv_r) * x0_r + tv_r * a1_real, t_r, cond_s)
                    targ_vr = a1_real - x0_r
                    l_anc = F.mse_loss(pred_vr, targ_vr)
                    if cfg.vel_consistency_weight > 0.0 and cfg.horizon > 1:
                        l_anc = l_anc + cfg.vel_consistency_weight * F.mse_loss(
                            pred_vr[:, 1:] - pred_vr[:, :-1], targ_vr[:, 1:] - targ_vr[:, :-1]
                        )
                    loss = loss + self.real_anchor_weight * l_anc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()

            d_ema = min(0.996, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, stu_params, 1.0 - d_ema)
            last_loss = float(loss.item())
            if step == 1 or step % 2000 == 0 or step == self.steps:
                print(f"  [LatentReflow-2R step {step}/{self.steps}] loss={last_loss:.4f}", flush=True)

        wall = time.perf_counter() - t0
        peak_gb = float(torch.cuda.max_memory_allocated() / 1e9) if dev.type == "cuda" else 0.0
        self.output_dir.mkdir(parents=True, exist_ok=True)
        ema_student.save_pretrained(self.output_dir / "ema_checkpoint")
        meta = {
            "n_params": sum(p.numel() for p in ema_student.parameters()),
            "vision_params_on_gpu": 0,
            "train_wall_seconds": round(wall, 2),
            "peak_train_mem_gb": round(peak_gb, 4),
            "final_loss": round(last_loss, 6),
            "real_anchor_weight": self.real_anchor_weight,
            "stage": "stage2_latent_2r_reflow_anchored",
        }
        (self.output_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ema_student, meta


class MeanFlowDistiller(PolicyTrainer):
    """Exact-interval directionally-aligned MeanFlow distiller (MeanFlow-EX)."""

    def __init__(
        self,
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
        ema_decay: float = 0.996,
        drop_n_last_frames: int = 0,
        use_bf16: bool = False,
        device: str = "cuda",
    ) -> None:
        self.teacher_policy = teacher_policy
        self.lds = lds
        self.output_dir = Path(output_dir)
        self.seed = seed
        self.steps = steps
        self.batch_size = batch_size
        self.lr = lr
        self.teacher_ode_steps = teacher_ode_steps
        self.dir_align_weight = dir_align_weight
        self.vel_weight = vel_weight
        self.ema_decay = ema_decay
        self.drop_n_last_frames = drop_n_last_frames
        self.use_bf16 = use_bf16
        self.device = device

    @staticmethod
    @torch.inference_mode()
    def _integrate_interval(
        teacher: LatentCoFlowPolicy,
        x_start: torch.Tensor,
        t_start: torch.Tensor,
        dt_span: torch.Tensor,
        cond_t: torch.Tensor,
        n_sub: int,
    ) -> torch.Tensor:
        x_c = x_start.clone()
        h_step = dt_span / float(n_sub)
        h_view = h_step.view(-1, 1, 1)
        for k in range(n_sub):
            tc = t_start + float(k) * h_step
            tm = tc + 0.5 * h_step
            v1 = teacher.predict_velocity(x_c, tc, cond_t)
            v2 = teacher.predict_velocity(x_c + 0.5 * h_view * v1, tm, cond_t)
            x_c = x_c + h_view * v2
        return x_c.clamp(-1.05, 1.05)

    def fit(self) -> tuple[LatentCoFlowPolicy, dict[str, Any]]:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        dev = torch.device(self.device if torch.cuda.is_available() else "cpu")
        teacher = copy.deepcopy(self.teacher_policy).to(dev).eval()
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

        drop_k = max(0, int(self.drop_n_last_frames))
        valid_anchors = np.array(
            [
                idx
                for ep in range(len(self.lds.ep_starts))
                for idx in range(
                    self.lds.ep_starts[ep], max(self.lds.ep_starts[ep] + 1, self.lds.ep_ends[ep] - drop_k)
                )
            ],
            dtype=np.int64,
        )
        sampler = GPULatentSampler(self.lds, valid_anchors, mf_cfg.n_obs_steps, mf_cfg.horizon, dev)

        opt = torch.optim.AdamW(
            student.parameters(), lr=self.lr, weight_decay=1e-4, betas=(0.9, 0.95), fused=(dev.type == "cuda")
        )
        warm = min(300, max(1, self.steps // 10))

        def _lr_mult(s: int) -> float:
            if s < warm:
                return float(s + 1) / float(warm)
            prog = float(s - warm) / float(max(1, self.steps - warm))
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

        decay = float(mf_cfg.action_horizon_decay)
        w_h: torch.Tensor | None = None
        if 0.0 < decay < 1.0 and mf_cfg.horizon > 1:
            wh_raw = torch.pow(
                torch.tensor(decay, device=dev, dtype=torch.float32),
                torch.arange(mf_cfg.horizon, device=dev, dtype=torch.float32),
            )
            w_h = (wh_raw / wh_raw.mean().clamp_min(1e-6)).view(1, mf_cfg.horizon, 1)

        student.train()
        for step in range(1, self.steps + 1):
            lat_b, st_b, act_b = sampler.sample(self.batch_size)
            a1_real = student.normalize_action(act_b)
            x0 = torch.randn_like(a1_real)
            b_sz = x0.shape[0]
            b_inst = int(round(0.30 * b_sz))
            b_sub = int(round(0.25 * b_sz))
            b_end = b_sz - b_inst - b_sub

            with torch.inference_mode():
                cond_t_all = teacher.encode_observations(lat_b[b_inst:], st_b[b_inst:], training=False)
                cond_sub = cond_t_all[:b_sub]
                cond_end = cond_t_all[b_sub:]

                dt_choices = torch.tensor([0.25, 0.5], device=dev)
                dt_sub = dt_choices[torch.randint(0, 2, (b_sub,), device=dev)]
                t_sub = torch.rand(b_sub, device=dev) * (1.0 - dt_sub)
                x_sub_0 = (1.0 - t_sub.view(-1, 1, 1)) * x0[b_inst : b_inst + b_sub] + t_sub.view(-1, 1, 1) * a1_real[b_inst : b_inst + b_sub]
                x_sub_1 = self._integrate_interval(teacher, x_sub_0, t_sub, dt_sub, cond_sub, n_sub=2)
                tgt_sub = (x_sub_1 - x_sub_0) / dt_sub.view(-1, 1, 1)

                t_end = torch.zeros(b_end, device=dev)
                dt_end = torch.ones(b_end, device=dev)
                x_end_0 = x0[b_inst + b_sub :]
                x_end_1 = self._integrate_interval(
                    teacher, x_end_0, t_end, dt_end, cond_end, n_sub=self.teacher_ode_steps
                )
                tgt_end = x_end_1 - x_end_0

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(self.use_bf16 and dev.type == "cuda")):
                cond_s = student.encode_observations(lat_b, st_b, training=True)
                t_a = torch.rand(b_inst, device=dev).clamp(1e-4, 1.0 - 1e-4)
                dt_a = torch.zeros_like(t_a)
                x_a = (1.0 - t_a.view(-1, 1, 1)) * x0[:b_inst] + t_a.view(-1, 1, 1) * a1_real[:b_inst]
                tgt_a = a1_real[:b_inst] - x0[:b_inst]

                x_all = torch.cat([x_a, x_sub_0, x_end_0], dim=0)
                t_all = torch.cat([t_a, t_sub, t_end], dim=0)
                dt_all = torch.cat([dt_a, dt_sub, dt_end], dim=0)
                tgt_all = torch.cat([tgt_a, tgt_sub, tgt_end], dim=0)

                pred = student.predict_velocity(x_all, t_all, cond_s, dt=dt_all)
                if w_h is not None:
                    l_mse = ((pred - tgt_all).pow(2) * w_h.to(pred.dtype)).mean()
                else:
                    l_mse = F.mse_loss(pred, tgt_all)
                l_vel = (
                    F.mse_loss(pred[:, 1:] - pred[:, :-1], tgt_all[:, 1:] - tgt_all[:, :-1])
                    if mf_cfg.horizon > 1
                    else torch.tensor(0.0, device=dev)
                )
                pred_flat = pred.reshape(b_sz, -1).to(torch.float32)
                tgt_flat = tgt_all.reshape(b_sz, -1).to(torch.float32)
                l_cos = (1.0 - F.cosine_similarity(pred_flat, tgt_flat, dim=-1, eps=1e-6)).mean()
                loss = l_mse + self.vel_weight * l_vel + self.dir_align_weight * l_cos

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

            d_ema = min(self.ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                torch._foreach_lerp_(ema_p, cur_p, 1.0 - d_ema)
            last_loss = loss_val
            if step == 1 or step % 2000 == 0 or step == self.steps:
                print(
                    f"  [LatentMeanFlow-EX step {step}/{self.steps}] "
                    f"loss={last_loss:.4f} mse={float(l_mse.item()):.4f} cos={float(l_cos.item()):.4f}",
                    flush=True,
                )

        wall = time.perf_counter() - t0
        peak_gb = float(torch.cuda.max_memory_allocated() / 1e9) if dev.type == "cuda" else 0.0
        self.output_dir.mkdir(parents=True, exist_ok=True)
        ema_student.save_pretrained(self.output_dir / "ema_checkpoint")
        meta = {
            "n_params": sum(p.numel() for p in ema_student.parameters()),
            "vision_params_on_gpu": 0,
            "train_wall_seconds": round(wall, 2),
            "peak_train_mem_gb": round(peak_gb, 4),
            "final_loss": round(last_loss, 6),
            "dir_align_weight": self.dir_align_weight,
            "skipped_spikes": skipped_spikes,
            "stage": "stage2_latent_meanflow_ex_dir_aligned",
        }
        (self.output_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ema_student, meta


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
    drop_n_last_frames: int = 0,
    device: str = "cuda",
) -> tuple[LatentCoFlowPolicy, dict[str, Any]]:
    """Functional entry point delegating to `ReflowDistiller`."""
    return ReflowDistiller(
        teacher_policy,
        lds,
        output_dir,
        seed=seed,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        teacher_ode_steps=teacher_ode_steps,
        real_anchor_weight=real_anchor_weight,
        t0_prob=t0_prob,
        drop_n_last_frames=drop_n_last_frames,
        device=device,
    ).fit()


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
    fd_eps: float = 0.0,
    ema_decay: float = 0.996,
    drop_n_last_frames: int = 0,
    use_bf16: bool = False,
    device: str = "cuda",
) -> tuple[LatentCoFlowPolicy, dict[str, Any]]:
    """Functional entry point delegating to `MeanFlowDistiller`."""
    del fd_eps
    return MeanFlowDistiller(
        teacher_policy,
        lds,
        output_dir,
        seed=seed,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        teacher_ode_steps=teacher_ode_steps,
        dir_align_weight=dir_align_weight,
        vel_weight=vel_weight,
        ema_decay=ema_decay,
        drop_n_last_frames=drop_n_last_frames,
        use_bf16=use_bf16,
        device=device,
    ).fit()
