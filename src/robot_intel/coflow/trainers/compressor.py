"""Stage-A asymmetric compressor pretraining and policy-guided distillation trainers."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_intel.coflow.compressors.augmentation import apply_stage_a_augmentation
from robot_intel.coflow.compressors.data import load_image_dataset
from robot_intel.coflow.compressors.deployed import (
    DeployedCPUEncoder,
    build_raw_cpu_encoder,
    is_training_free_arch,
)
from robot_intel.coflow.compressors.learned import AsymmetricCompressorModel
from robot_intel.coflow.compressors.training_free import TrainingFreeFrozenR18Encoder
from robot_intel.coflow.core.interfaces import PolicyTrainer
from robot_intel.coflow.core.types import CompressorAugConfig, CPUCompressorConfig


@dataclass
class TrainCompressorConfig:
    """Hyperparameters for Stage-A asymmetric visual compressor pretraining."""

    repo_id: str = "lerobot/pusht"
    image_key: str = "observation.image"
    resize_hw: tuple[int, int] | None = None
    seed: int = 42
    steps: int = 4_000
    batch_size: int = 64
    lr: float = 5e-4
    weight_decay: float = 1e-4
    use_bf16: bool = True
    device: str = "cuda"
    log_freq: int = 1000
    aug: CompressorAugConfig = field(default_factory=CompressorAugConfig)
    checkpoint_every: int = 0
    resume: bool = False


class CompressorTrainer(PolicyTrainer):
    """Builds a training-free compressor or runs Stage-A asymmetric pretraining."""

    def __init__(
        self,
        comp_cfg: CPUCompressorConfig,
        train_cfg: TrainCompressorConfig,
        output_dir: str | Path,
    ) -> None:
        self.comp_cfg = comp_cfg
        self.train_cfg = train_cfg
        self.output_dir = Path(output_dir)

    def fit(self) -> tuple[DeployedCPUEncoder, dict[str, Any]]:
        out = self.output_dir
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        torch.manual_seed(self.train_cfg.seed)
        np.random.seed(self.train_cfg.seed)

        ds = load_image_dataset(
            self.train_cfg.repo_id, self.train_cfg.image_key, resize_hw=self.train_cfg.resize_hw
        )
        n_frames = len(ds.states)

        if is_training_free_arch(self.comp_cfg.arch):
            enc = build_raw_cpu_encoder(self.comp_cfg, pretrained_r18=True)
            if isinstance(enc, TrainingFreeFrozenR18Encoder):
                sample_idx = np.linspace(0, n_frames - 1, num=min(384, n_frames), dtype=np.int64)
                fit_dev = "cuda" if (self.train_cfg.device == "cuda" and torch.cuda.is_available()) else "cpu"
                enc = enc.to(fit_dev)
                enc.fit_pca_subspace(ds.get_images(sample_idx))
                enc = enc.to("cpu")
            deployed = DeployedCPUEncoder(enc, self.comp_cfg, precision=self.comp_cfg.cpu_precision)
            deployed.save_pretrained(out / "cpu_encoder")
            meta = {
                "arch": self.comp_cfg.arch,
                "training_free": True,
                "stage_a_wall_seconds": round(time.perf_counter() - t0, 2),
                "stage_a_peak_vram_gb": 0.0,
                "cpu_encoder_params": sum(p.numel() for p in deployed.encoder.parameters()),
                "raw_frame_bytes": self.comp_cfg.raw_frame_bytes(),
                "packet_bytes": self.comp_cfg.packet_bytes(),
                "compression_ratio": round(self.comp_cfg.compression_ratio(), 2),
                "latent_dtype": self.comp_cfg.latent_dtype,
            }
            (out / "compressor_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return deployed, meta

        device = torch.device(self.train_cfg.device if torch.cuda.is_available() else "cpu")
        model = AsymmetricCompressorModel(self.comp_cfg).to(device)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable, lr=self.train_cfg.lr, weight_decay=self.train_cfg.weight_decay
        )

        def lr_fn(s: int) -> float:
            warm = min(300, max(1, self.train_cfg.steps // 10))
            if s < warm:
                return float(s + 1) / float(warm)
            prog = float(s - warm) / float(max(1, self.train_cfg.steps - warm))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)

        h_id = self.comp_cfg.inv_dyn_horizon
        anchors = np.array(
            [idx for ep, st in ds.ep_starts.items() for idx in range(st, max(st + 1, ds.ep_ends[ep] - h_id))],
            dtype=np.int64,
        )
        s_min, s_max = ds.states.min(dim=0).values, ds.states.max(dim=0).values
        a_min, a_max = ds.actions.min(dim=0).values, ds.actions.max(dim=0).values
        s_den = (s_max - s_min).clamp(min=1e-6)
        a_den = (a_max - a_min).clamp(min=1e-6)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        rng = np.random.default_rng(self.train_cfg.seed)
        act_offsets = np.arange(0, h_id, dtype=np.int64)[None, :]
        last_stats: dict[str, float] = {}
        start_step = 1
        state_ckpt = out / "stage_a_train_state.pt"
        if self.train_cfg.resume and state_ckpt.exists():
            st_blob = torch.load(state_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(st_blob["model"])
            optimizer.load_state_dict(st_blob["optimizer"])
            scheduler.load_state_dict(st_blob["scheduler"])
            start_step = int(st_blob["step"]) + 1

        model.train()
        for step in range(start_step, self.train_cfg.steps + 1):
            chosen = rng.choice(anchors, size=self.train_cfg.batch_size, replace=True)
            img_t = ds.get_images(chosen).to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
            img_n = ds.get_images(chosen + h_id).to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
            st_t = (2.0 * (ds.states[chosen] - s_min) / s_den - 1.0).to(device=device, non_blocking=True)
            ac_s = (2.0 * (ds.actions[chosen[:, None] + act_offsets] - a_min) / a_den - 1.0).to(
                device=device, non_blocking=True
            )

            img_t, img_n = apply_stage_a_augmentation(img_t, img_n, self.train_cfg.aug)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(self.train_cfg.use_bf16 and device.type == "cuda"),
            ):
                loss, stats = model.compute_stage_a_loss(img_t, img_n, st_t, ac_s)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            last_stats = stats

            if self.train_cfg.checkpoint_every > 0 and step % self.train_cfg.checkpoint_every == 0 and step < self.train_cfg.steps:
                tmp_ckpt = state_ckpt.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                    },
                    tmp_ckpt,
                )
                os.replace(tmp_ckpt, state_ckpt)

            if step == 1 or step % self.train_cfg.log_freq == 0 or step == self.train_cfg.steps:
                print(
                    f"  [StageA {self.comp_cfg.arch} step {step}/{self.train_cfg.steps}] "
                    + " ".join(f"{k}={v:.4f}" for k, v in stats.items()),
                    flush=True,
                )

        peak_vram_gb = float(torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
        total_params = sum(p.numel() for p in model.parameters())
        deployed = model.export_cpu_encoder(precision=self.comp_cfg.cpu_precision)
        deployed.save_pretrained(out / "cpu_encoder")

        meta = {
            "arch": self.comp_cfg.arch,
            "training_free": False,
            "stage_a_steps": self.train_cfg.steps,
            "stage_a_wall_seconds": round(time.perf_counter() - t0, 2),
            "stage_a_peak_vram_gb": round(peak_vram_gb, 4),
            "stage_a_total_params": total_params,
            "cpu_encoder_params": sum(p.numel() for p in deployed.encoder.parameters()),
            "discarded_params": total_params - sum(p.numel() for p in deployed.encoder.parameters()),
            "final_stats": last_stats,
            "raw_frame_bytes": self.comp_cfg.raw_frame_bytes(),
            "packet_bytes": self.comp_cfg.packet_bytes(),
            "compression_ratio": round(self.comp_cfg.compression_ratio(), 2),
            "latent_dtype": self.comp_cfg.latent_dtype,
        }
        (out / "compressor_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return deployed, meta


def build_or_train_cpu_compressor(
    comp_cfg: CPUCompressorConfig,
    train_cfg: TrainCompressorConfig,
    output_dir: str | Path,
) -> tuple[DeployedCPUEncoder, dict[str, Any]]:
    """Functional entry point delegating to `CompressorTrainer`."""
    return CompressorTrainer(comp_cfg, train_cfg, output_dir).fit()


def train_policy_guided_cpu_compressor(
    comp_cfg: CPUCompressorConfig,
    teacher_ckpt_dir: str | Path,
    train_cfg: TrainCompressorConfig,
    output_dir: str | Path,
) -> tuple[DeployedCPUEncoder, dict[str, Any]]:
    """Distill a CPU encoder from a pretrained end-to-end CoFlow teacher's visual representation."""
    from robot_intel.coflow.model import CoFlowPolicy

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    device = torch.device(train_cfg.device if torch.cuda.is_available() else "cpu")

    teacher = CoFlowPolicy.from_pretrained(teacher_ckpt_dir, device=str(device)).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    ds = load_image_dataset(train_cfg.repo_id, train_cfg.image_key, resize_hw=train_cfg.resize_hw)
    model = AsymmetricCompressorModel(comp_cfg).to(device)
    kp_t_dim = teacher.vision_encoder.kp_dim
    d_t = teacher.config.d_model
    bridge_kp = nn.Linear(comp_cfg.flat_dim, kp_t_dim).to(device)
    bridge_kptok = nn.Linear(comp_cfg.flat_dim, d_t).to(device)
    bridge_glob = nn.Linear(comp_cfg.flat_dim, d_t).to(device)

    trainable = (
        [p for p in model.parameters() if p.requires_grad]
        + list(bridge_kp.parameters())
        + list(bridge_kptok.parameters())
        + list(bridge_glob.parameters())
    )
    opt = torch.optim.AdamW(trainable, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_cfg.steps, eta_min=train_cfg.lr * 0.05)

    h_id = comp_cfg.inv_dyn_horizon
    anchors = np.array(
        [idx for ep, st in ds.ep_starts.items() for idx in range(st, max(st + 1, ds.ep_ends[ep] - h_id))],
        dtype=np.int64,
    )
    s_min, s_max = ds.states.min(dim=0).values, ds.states.max(dim=0).values
    a_min, a_max = ds.actions.min(dim=0).values, ds.actions.max(dim=0).values
    s_den = (s_max - s_min).clamp(min=1e-6)
    a_den = (a_max - a_min).clamp(min=1e-6)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    rng = np.random.default_rng(train_cfg.seed)
    act_off = np.arange(0, h_id, dtype=np.int64)[None, :]
    last_stats: dict[str, float] = {}
    model.train()

    for step in range(1, train_cfg.steps + 1):
        ch = rng.choice(anchors, size=train_cfg.batch_size, replace=True)
        img_t = ds.get_images(ch).to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
        img_n = ds.get_images(ch + h_id).to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
        st_t = (2.0 * (ds.states[ch] - s_min) / s_den - 1.0).to(device=device, non_blocking=True)
        ac_s = (2.0 * (ds.actions[ch[:, None] + act_off] - a_min) / a_den - 1.0).to(device=device, non_blocking=True)

        with torch.no_grad():
            t_in = teacher._preprocess_images(img_t.unsqueeze(1), training=False).squeeze(1)
            t_kptok, t_glob, t_kpraw = teacher.vision_encoder(t_in)
            t_in_next = teacher._preprocess_images(img_n.unsqueeze(1), training=False).squeeze(1)

        s_in = t_in if t_in.shape[-2:] == img_t.shape[-2:] else F.interpolate(t_in, size=img_t.shape[-2:], mode="bilinear", align_corners=False)
        s_next = t_in_next if t_in_next.shape[-2:] == img_n.shape[-2:] else F.interpolate(t_in_next, size=img_n.shape[-2:], mode="bilinear", align_corners=False)
        s_in, s_next = apply_stage_a_augmentation(s_in, s_next, train_cfg.aug)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(train_cfg.use_bf16 and device.type == "cuda")
        ):
            base_loss, stats, z_t = model.compute_stage_a_loss(s_in, s_next, st_t, ac_s, return_latent=True)
            l_tkp = F.mse_loss(bridge_kp(z_t), t_kpraw)
            l_tkptok = F.mse_loss(bridge_kptok(z_t), t_kptok)
            l_tglob = F.mse_loss(bridge_glob(z_t), t_glob)
            loss = base_loss + 4.0 * l_tkp + 2.0 * l_tkptok + 2.0 * l_tglob
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        stats["tkp"] = float(l_tkp.item())
        stats["tglob"] = float(l_tglob.item())
        last_stats = stats
        if step == 1 or step % train_cfg.log_freq == 0 or step == train_cfg.steps:
            print(
                f"  [StageA policy_kd step {step}/{train_cfg.steps}] "
                f"loss={loss.item():.4f} tkp={l_tkp.item():.5f} tglob={l_tglob.item():.5f}",
                flush=True,
            )

    peak_gb = float(torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    deployed = model.export_cpu_encoder(precision=comp_cfg.cpu_precision)
    deployed.save_pretrained(out / "cpu_encoder")
    meta = {
        "arch": "coflow_zip_policy_kd",
        "training_free": False,
        "policy_guided_kd": True,
        "stage_a_steps": train_cfg.steps,
        "stage_a_wall_seconds": round(time.perf_counter() - t0, 2),
        "stage_a_peak_vram_gb": round(peak_gb, 4),
        "cpu_encoder_params": sum(p.numel() for p in deployed.encoder.parameters()),
        "raw_frame_bytes": comp_cfg.raw_frame_bytes(),
        "packet_bytes": comp_cfg.packet_bytes(),
        "compression_ratio": round(comp_cfg.compression_ratio(), 2),
        "latent_dtype": comp_cfg.latent_dtype,
        "final_stats": last_stats,
    }
    (out / "compressor_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return deployed, meta
