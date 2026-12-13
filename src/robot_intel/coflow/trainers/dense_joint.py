"""Joint trainer for DenseRepViT visual compressor and scaled CoFlow-Dense-XL flow policies.

Key properties:
  - Coordinate-equivariant spatial shift for 2D planar tasks (PushT): shifts both image and
    state/action coordinates consistently so translation regularization introduces zero epistemic blur.
  - Offline DINOv2 dense spatial grid distillation (zero runtime overhead).
  - Hybrid precision QAT-STE (exact fp16 keypoints + int8 dense spatial grid).
  - CPU-resident EMA shadow weights so 140M-185M XL policies train cleanly inside 8 GB GPU VRAM.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_intel.coflow.compressors.data import load_image_dataset
from robot_intel.coflow.compressors.dense_repvit import (
    DenseRepViTCPUEncoder,
    DenseResNet18CPUEncoder,
    ste_quantize_hybrid_wire,
)
from robot_intel.coflow.compressors.deployed import DeployedCPUEncoder
from robot_intel.coflow.compressors.dinov2_teacher import extract_and_cache_dense_teacher
from robot_intel.coflow.core.types import CPUCompressorConfig
from robot_intel.coflow.policies.dense_flow_dit import (
    CoFlowDenseConfig,
    CoFlowDensePolicy,
    build_scale_preset,
)
from robot_intel.env_paths import configure_local_env, project_root


def apply_equivariant_pusht_shift(
    imgs: torch.Tensor,
    states: torch.Tensor,
    actions: torch.Tensor,
    *,
    max_shift_px: int = 3,
    prob: float = 0.5,
    workspace_scale: float = 512.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply shared replicate-padded shift to (B, T, C, H, W) and equivalent delta to PushT [0,512] coords.

    Positive dy shifts image content downward (+y in PushT workspace); positive dx shifts rightward (+x).
    """
    if max_shift_px <= 0:
        return imgs, states, actions
    b, t_o, c, h, w = imgs.shape
    device = imgs.device
    active = torch.rand(b, device=device) < prob
    if not bool(active.any()):
        return imgs, states, actions

    dy = torch.randint(-max_shift_px, max_shift_px + 1, (b,), device=device) * active.long()
    dx = torch.randint(-max_shift_px, max_shift_px + 1, (b,), device=device) * active.long()
    pad = max_shift_px
    padded = F.pad(imgs.reshape(b * t_o, c, h, w), (pad, pad, pad, pad), mode="replicate").reshape(
        b, t_o, c, h + 2 * pad, w + 2 * pad
    )
    # 100% vectorized GPU gather (zero CPU-GPU .item() syncs)
    hp, wp = h + 2 * pad, w + 2 * pad
    y_base = torch.arange(h, device=device).view(1, h, 1) + (pad - dy).view(b, 1, 1)  # (B, H, 1)
    x_base = torch.arange(w, device=device).view(1, 1, w) + (pad - dx).view(b, 1, 1)  # (B, 1, W)
    lin_idx = (y_base * wp + x_base).reshape(b, 1, 1, h * w).expand(b, t_o, c, h * w)
    out_imgs = padded.reshape(b, t_o, c, hp * wp).gather(3, lin_idx).reshape(b, t_o, c, h, w)

    # Exact workspace coordinate shift matching pixel displacement
    scale_x = workspace_scale / float(w)
    scale_y = workspace_scale / float(h)
    delta_xy = torch.stack([dx.float() * scale_x, dy.float() * scale_y], dim=-1)  # (B, 2)
    out_states = (states + delta_xy.unsqueeze(1)).clamp(0.0, workspace_scale)
    out_actions = (actions + delta_xy.unsqueeze(1)).clamp(0.0, workspace_scale)
    return out_imgs, out_states, out_actions


def apply_photometric_sensor_aug(
    imgs: torch.Tensor,
    *,
    prob: float = 0.55,
    gain_range: tuple[float, float] = (0.88, 1.12),
    bias_std: float = 0.025,
    noise_std: float = 0.02,
) -> torch.Tensor:
    """Temporally shared photometric brightness/contrast and RGB sensor noise (zero spatial blur)."""
    b = imgs.shape[0]
    device = imgs.device
    m = (torch.rand(b, device=device) < prob).view(b, 1, 1, 1, 1)
    gain = torch.empty((b, 1, 1, 1, 1), device=device, dtype=imgs.dtype).uniform_(*gain_range)
    bias = torch.randn((b, 1, 1, 1, 1), device=device, dtype=imgs.dtype) * bias_std
    out = torch.where(m, imgs * gain + bias, imgs)
    if noise_std > 0.0:
        m_n = (torch.rand(b, device=device) < prob).view(b, 1, 1, 1, 1)
        out = torch.where(m_n, out + torch.randn_like(out) * noise_std, out)
    return out.clamp(0.0, 1.0)


class _FastGPUEMA:
    """FP32-exact CPU-offloaded EMA (zero GPU VRAM, zero bf16 underflow, exact buffer sync)."""

    def __init__(self, module: nn.Module, decay: float = 0.992) -> None:
        self.decay = decay
        self._param_names = {n for n, _ in module.named_parameters()}
        self._float_param_keys: list[str] = []
        self._buf_keys: list[str] = []
        self.shadow: dict[str, torch.Tensor] = {}
        for k, v in module.state_dict().items():
            if k in self._param_names and v.dtype.is_floating_point:
                self._float_param_keys.append(k)
                self.shadow[k] = v.detach().float().cpu().clone()
            else:
                self._buf_keys.append(k)
                self.shadow[k] = v.detach().cpu().clone()

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        sd = module.state_dict()
        if self._float_param_keys:
            sh = [self.shadow[k] for k in self._float_param_keys]
            src = [sd[k].detach().float().cpu() for k in self._float_param_keys]
            torch._foreach_lerp_(sh, src, 1.0 - self.decay)
        for k in self._buf_keys:
            self.shadow[k].copy_(sd[k].detach().cpu())

    def load_into(self, module: nn.Module) -> None:
        state = {k: v.clone() for k, v in self.shadow.items()}
        module.load_state_dict(state, strict=True)


def _compute_dataset_stats(
    states_t: torch.Tensor,
    actions_t: torch.Tensor,
    ep_ids: np.ndarray,
    horizon: int,
    action_mode: str,
    abs_action_dims: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s_min = states_t.min(dim=0).values
    s_max = states_t.max(dim=0).values
    if action_mode != "delta" or states_t.shape[-1] != actions_t.shape[-1]:
        return s_min, s_max, actions_t.min(dim=0).values, actions_t.max(dim=0).values

    # Compute tight delta bounds over actual horizon windows
    delta_mask = torch.ones(actions_t.shape[-1], dtype=torch.float32)
    for idx in abs_action_dims:
        if 0 <= idx < actions_t.shape[-1]:
            delta_mask[idx] = 0.0
    n = len(ep_ids)
    # Build per-episode end indices
    ep_end = np.empty(n, dtype=np.int64)
    cur_end = n - 1
    for i in range(n - 1, -1, -1):
        if i == n - 1 or ep_ids[i] != ep_ids[i + 1]:
            cur_end = i
        ep_end[i] = cur_end
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(n, size=min(n, 8192), replace=False)
    offsets = np.arange(horizon, dtype=np.int64)[None, :]
    a_idx = np.minimum(sample_idx[:, None] + offsets, ep_end[sample_idx][:, None])
    a_win = actions_t[torch.from_numpy(a_idx)]
    s_anc = states_t[torch.from_numpy(sample_idx)].unsqueeze(1) * delta_mask.view(1, 1, -1)
    d_win = (a_win - s_anc).reshape(-1, actions_t.shape[-1])
    # Use small margin around observed min/max for safe clamping
    d_min = d_win.min(dim=0).values
    d_max = d_win.max(dim=0).values
    pad = (d_max - d_min).clamp(min=1e-3) * 0.02
    return s_min, s_max, d_min - pad, d_max + pad


def train_dense_coflow(
    comp_cfg: CPUCompressorConfig,
    pol_cfg: CoFlowDenseConfig,
    imgs_u8: torch.Tensor,
    states_t: torch.Tensor,
    actions_t: torch.Tensor,
    ep_ids: np.ndarray,
    out_dir: Path,
    *,
    teacher_feats: torch.Tensor | None = None,
    seed: int = 42,
    steps: int = 40_000,
    batch_size: int = 64,
    grad_accum: int = 1,
    lr_encoder: float = 2.0e-4,
    lr_policy: float = 3.0e-4,
    weight_decay: float = 1e-4,
    dino_weight: float = 0.15,
    anneal_dino: bool = True,
    equivariant_pusht_shift_px: int = 0,
    obs_repeat_prob: float = 0.08,
    photometric_noise_std: float = 0.02,
    stage1b_steps: int = 0,
    meanflow_steps: int = 0,
    device: str = "cuda",
) -> tuple[DeployedCPUEncoder, CoFlowDensePolicy, dict[str, Any]]:
    """Train DenseRepViT + CoFlowDensePolicy end-to-end inside an 8 GB GPU VRAM budget."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    out_dir.mkdir(parents=True, exist_ok=True)

    n_total = len(ep_ids)
    ep_start = np.empty(n_total, dtype=np.int64)
    ep_end = np.empty(n_total, dtype=np.int64)
    for i in range(n_total):
        ep_start[i] = i if (i == 0 or ep_ids[i] != ep_ids[i - 1]) else ep_start[i - 1]
    for i in range(n_total - 1, -1, -1):
        ep_end[i] = i if (i == n_total - 1 or ep_ids[i] != ep_ids[i + 1]) else ep_end[i + 1]

    s_min, s_max, a_min, a_max = _compute_dataset_stats(
        states_t, actions_t, ep_ids, pol_cfg.horizon, pol_cfg.action_mode, pol_cfg.abs_action_dims
    )

    encoder: nn.Module = (
        DenseResNet18CPUEncoder(comp_cfg, pretrained=True).to(dev)
        if comp_cfg.arch == "resnet18_dense"
        else DenseRepViTCPUEncoder(comp_cfg, deploy=False).to(dev)
    )
    policy = CoFlowDensePolicy(pol_cfg).to(dev)
    policy.set_norm_stats(
        s_min,
        s_max,
        a_min,
        a_max,
        torch.zeros(pol_cfg.token_dim),
        torch.ones(pol_cfg.token_dim),
        torch.zeros(pol_cfg.global_dim),
        torch.ones(pol_cfg.global_dim),
    )

    n_enc_params = sum(p.numel() for p in encoder.parameters())
    n_pol_params = sum(p.numel() for p in policy.parameters())
    print(
        f"[DenseTrain s={seed}] DenseRepViT={n_enc_params/1e6:.2f}M (unfused), "
        f"CoFlowDense={n_pol_params/1e6:.2f}M, mode={pol_cfg.action_mode}, "
        f"dino={teacher_feats is not None}, steps={steps}, bs={batch_size}x{grad_accum}",
        flush=True,
    )

    # Cache compact uint8 datasets (<1.2 GB) directly on GPU for high step throughput
    n_elems = int(np.prod(imgs_u8.shape))
    if isinstance(imgs_u8, torch.Tensor) and dev.type == "cuda" and n_elems < 1_200_000_000:
        imgs_gpu: torch.Tensor | None = imgs_u8.to(dev)
    elif not isinstance(imgs_u8, torch.Tensor) and dev.type == "cuda" and n_elems < 1_200_000_000:
        imgs_gpu = torch.from_numpy(np.array(imgs_u8, copy=True)).to(dev)
    else:
        imgs_gpu = None
    states_dev = states_t.to(dev)
    actions_dev = actions_t.to(dev)
    teacher_dev = (
        teacher_feats.to(dev)
        if (teacher_feats is not None and dev.type == "cuda" and teacher_feats.numel() * 2 < 400_000_000)
        else None
    )

    opt = torch.optim.AdamW(
        [
            {"params": encoder.parameters(), "lr": lr_encoder},
            {"params": policy.parameters(), "lr": lr_policy},
        ],
        weight_decay=weight_decay,
        fused=(dev.type == "cuda"),
    )
    warmup = min(1000, max(100, steps // 20))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    ema_enc = _FastGPUEMA(encoder, decay=0.990)
    ema_pol = _FastGPUEMA(policy, decay=0.990)

    rng = np.random.default_rng(seed)
    t_obs = pol_cfg.n_obs_steps
    horizon = pol_cfg.horizon
    kp_dim = comp_cfg.num_kp * 2
    obs_offs = np.arange(-t_obs + 1, 1, dtype=np.int64)[None, :]
    act_offs = np.arange(horizon, dtype=np.int64)[None, :]

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    losses: list[float] = []
    dino_losses: list[float] = []

    encoder.train()
    policy.train()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_dino = 0.0

        for _ in range(grad_accum):
            idx = rng.integers(0, n_total, size=batch_size)
            o_idx = np.maximum(idx[:, None] + obs_offs, ep_start[idx][:, None])
            if obs_repeat_prob > 0.0 and t_obs >= 2:
                rep_mask = rng.random(batch_size) < obs_repeat_prob
                o_idx[rep_mask, -1] = o_idx[rep_mask, -2]
            a_idx = np.minimum(idx[:, None] + act_offs, ep_end[idx][:, None])

            o_t = torch.from_numpy(o_idx).to(dev)
            a_t = torch.from_numpy(a_idx).to(dev)
            if imgs_gpu is not None:
                b_imgs = imgs_gpu[o_t].float() / 255.0
            elif isinstance(imgs_u8, torch.Tensor):
                b_imgs = imgs_u8[torch.from_numpy(o_idx)].to(dev, dtype=torch.float32, non_blocking=True) / 255.0
            else:
                b_imgs = torch.from_numpy(np.array(imgs_u8[o_idx], copy=True)).to(dev, dtype=torch.float32, non_blocking=True) / 255.0
            b_states = states_dev[o_t]
            b_actions = actions_dev[a_t]

            if equivariant_pusht_shift_px > 0:
                b_imgs_pre = b_imgs
                b_imgs, b_states, b_actions = apply_equivariant_pusht_shift(
                    b_imgs, b_states, b_actions, max_shift_px=equivariant_pusht_shift_px, prob=0.5
                )
                unshifted_mask: torch.Tensor | None = (b_imgs == b_imgs_pre).flatten(1).all(dim=1)
            else:
                unshifted_mask = None
            b_imgs = apply_photometric_sensor_aug(b_imgs, noise_std=photometric_noise_std)

            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                b_flat_imgs = b_imgs.reshape(batch_size * t_obs, *b_imgs.shape[2:])
                pkt = encoder(b_flat_imgs)
                flat = pkt.to_flat().reshape(batch_size, t_obs, -1)
                flat_q = ste_quantize_hybrid_wire(flat, kp_dim, grid_dtype=comp_cfg.latent_dtype)
                pol_loss, _ = policy.compute_loss(flat_q, b_states, b_actions)

                dino_loss = torch.tensor(0.0, device=dev)
                if anneal_dino and dino_weight > 0.0:
                    decay_end = max(1, int(0.35 * steps))
                    eff_dino_w = (
                        dino_weight * 0.5 * (1.0 + math.cos(math.pi * float(step) / float(decay_end)))
                        if step <= decay_end
                        else 0.0
                    )
                else:
                    eff_dino_w = dino_weight
                if teacher_feats is not None and eff_dino_w > 0.0:
                    if teacher_dev is not None:
                        t_grid = teacher_dev[o_t].float().reshape(batch_size * t_obs, -1, pol_cfg.token_dim)
                    else:
                        t_grid = teacher_feats[torch.from_numpy(o_idx)].to(dev, dtype=torch.float32).reshape(
                            batch_size * t_obs, -1, pol_cfg.token_dim
                        )
                    s_grid = pkt.feat_tokens.float()
                    if unshifted_mask is not None and bool(unshifted_mask.any()):
                        um = unshifted_mask.repeat_interleave(t_obs)
                        s_grid = s_grid[um]
                        t_grid = t_grid[um]
                    cos_l = (1.0 - F.cosine_similarity(s_grid, t_grid, dim=-1)).mean()
                    l1_l = F.smooth_l1_loss(s_grid, t_grid)
                    dino_loss = cos_l + 0.5 * l1_l

                total_loss = (pol_loss + eff_dino_w * dino_loss) / float(grad_accum)

            total_loss.backward()
            if step % 25 == 0 or step == steps:
                step_loss += float(pol_loss.detach().item()) / float(grad_accum)
                step_dino += float(dino_loss.detach().item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(policy.parameters()), 1.0)
        opt.step()
        sched.step()
        if step % 16 == 0 or step == steps:
            ema_enc.update(encoder)
            ema_pol.update(policy)

        if step % 25 == 0 or step == steps:
            losses.append(step_loss)
            dino_losses.append(step_dino)
        if step % 250 == 0 or step == steps:
            el = time.perf_counter() - t0
            vram_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if dev.type == "cuda" else 0.0
            print(
                f"  step {step:6d}/{steps} | flow={np.mean(losses[-16:]):.5f} | "
                f"dino={np.mean(dino_losses[-16:]):.4f} | {step/max(el,1e-6):.1f} st/s | "
                f"peak_vram={vram_gb:.2f} GB",
                flush=True,
            )

    peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if dev.type == "cuda" else 0.0
    wall_s = time.perf_counter() - t0

    # Export fused EMA CPU encoder and EMA policy
    ema_enc.load_into(encoder)
    ema_pol.load_into(policy)
    encoder.eval().cpu().fuse_reparam()
    policy.eval()

    deployed_enc = DeployedCPUEncoder(encoder, copy.deepcopy(comp_cfg), precision="fp32")
    deployed_enc.save_pretrained(out_dir / "cpu_encoder")
    policy.save_pretrained(out_dir / "ema_checkpoint")

    # Release Stage-1 gradients, optimizer & dataset buffers before Stage-1B / Stage-2
    opt.zero_grad(set_to_none=True)
    del opt, sched, ema_enc, ema_pol, imgs_gpu, teacher_dev
    if dev.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    s1b_meta: dict[str, Any] | None = None
    if stage1b_steps > 0:
        s1b_meta = _train_stage1b_cached_latents(
            deployed_enc,
            policy,
            imgs_u8,
            states_t,
            actions_t,
            ep_ids,
            out_dir,
            seed=seed,
            steps=stage1b_steps,
            batch_size=64,
            obs_repeat_prob=obs_repeat_prob,
            device=device,
        )

    mf_meta: dict[str, Any] | None = None
    if meanflow_steps > 0:
        mf_meta = _distill_dense_meanflow(
            deployed_enc,
            policy,
            imgs_u8,
            states_t,
            actions_t,
            ep_ids,
            out_dir / "meanflow_ex",
            seed=seed,
            steps=meanflow_steps,
            batch_size=min(batch_size, 64),
            device=device,
        )

    meta = {
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "encoder_fused_params": sum(p.numel() for p in deployed_enc.encoder.parameters()),
        "policy_params": n_pol_params,
        "peak_train_vram_gb": round(peak_vram_gb, 3),
        "wall_seconds": round(wall_s, 1),
        "final_flow_loss": round(float(np.mean(losses[-200:])), 5),
        "final_dino_loss": round(float(np.mean(dino_losses[-200:])), 5),
        "stage1b": s1b_meta,
        "meanflow_ex": mf_meta,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    # Offload policy to CPU and release all GPU tensors so multi-seed loops never leak VRAM
    policy.zero_grad(set_to_none=True)
    policy.cpu()
    del states_dev, actions_dev
    if dev.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
    return deployed_enc, policy, meta


def _train_stage1b_cached_latents(
    deployed_enc: DeployedCPUEncoder,
    policy: CoFlowDensePolicy,
    imgs_u8: Any,
    states_t: torch.Tensor,
    actions_t: torch.Tensor,
    ep_ids: np.ndarray,
    out_dir: Path,
    *,
    seed: int = 42,
    steps: int = 20_000,
    batch_size: int = 64,
    lr: float = 6.0e-5,
    obs_repeat_prob: float = 0.08,
    device: str = "cuda",
) -> dict[str, Any]:
    """Stage-1B: freeze fused DenseRepViT and converge CoFlow-Dense-XL on cached hybrid-wire latents."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    enc_gpu = copy.deepcopy(deployed_enc.encoder).to(dev).eval()
    kp_dim = deployed_enc.cfg.num_kp * 2
    chunks: list[torch.Tensor] = []
    bs_enc = 32 if int(imgs_u8.shape[2]) > 200 else 128
    with torch.inference_mode():
        for start in range(0, int(imgs_u8.shape[0]), bs_enc):
            sl = imgs_u8[start : start + bs_enc]
            x = (sl if isinstance(sl, torch.Tensor) else torch.from_numpy(np.array(sl, copy=True))).to(
                dev, dtype=torch.float32
            ) / 255.0
            flat = enc_gpu(x).to_flat()
            flat_q = ste_quantize_hybrid_wire(flat, kp_dim, grid_dtype=deployed_enc.cfg.latent_dtype)
            chunks.append(flat_q.to(torch.bfloat16).cpu())
    del enc_gpu
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    latents_all = torch.cat(chunks, dim=0).to(dev)
    states_dev = states_t.to(dev)
    actions_dev = actions_t.to(dev)

    # Zero vision VRAM in Stage-1B -> disable policy grad checkpointing & inject latent jitter to prevent memorization
    orig_ckpt = policy.config.use_grad_checkpoint
    orig_noise = (policy.config.kp_noise_std, policy.config.tok_noise_std, policy.config.state_noise_std)
    policy.config.use_grad_checkpoint = False
    policy.config.kp_noise_std = max(orig_noise[0], 0.004)
    policy.config.tok_noise_std = max(orig_noise[1], 0.03)
    policy.config.state_noise_std = max(orig_noise[2], 0.01)
    if policy.config.horizon > 32:
        batch_size = min(batch_size, 32)
    policy.to(dev).train()

    # Keep Stage-1A checkpoint backup so Stage-1B can never regress it
    s1a_backup = out_dir / "ema_stage1a_checkpoint"
    if not s1a_backup.exists() and (out_dir / "ema_checkpoint").exists():
        policy.save_pretrained(s1a_backup)

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4, fused=(dev.type == "cuda"))
    warmup = min(1000, max(100, steps // 15))

    def _lr_l(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_l)
    ema = _FastGPUEMA(policy, decay=0.992)

    n_total = len(ep_ids)
    ep_start = np.empty(n_total, dtype=np.int64)
    ep_end = np.empty(n_total, dtype=np.int64)
    for i in range(n_total):
        ep_start[i] = i if (i == 0 or ep_ids[i] != ep_ids[i - 1]) else ep_start[i - 1]
    for i in range(n_total - 1, -1, -1):
        ep_end[i] = i if (i == n_total - 1 or ep_ids[i] != ep_ids[i + 1]) else ep_end[i + 1]

    rng = np.random.default_rng(seed + 500)
    t_obs = policy.config.n_obs_steps
    horizon = policy.config.horizon
    obs_offs = np.arange(-t_obs + 1, 1, dtype=np.int64)[None, :]
    act_offs = np.arange(horizon, dtype=np.int64)[None, :]

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    losses: list[float] = []
    print(
        f"[Stage-1B s={seed}] Cached latents={tuple(latents_all.shape)} ({latents_all.nbytes/1e6:.1f} MB), "
        f"steps={steps}, bs={batch_size}, ckpt={policy.config.use_grad_checkpoint}",
        flush=True,
    )
    for step in range(1, steps + 1):
        idx = rng.integers(0, n_total, size=batch_size)
        o_idx = np.maximum(idx[:, None] + obs_offs, ep_start[idx][:, None])
        if obs_repeat_prob > 0.0 and t_obs >= 2:
            rep_mask = rng.random(batch_size) < obs_repeat_prob
            o_idx[rep_mask, -1] = o_idx[rep_mask, -2]
        a_idx = np.minimum(idx[:, None] + act_offs, ep_end[idx][:, None])

        o_t = torch.from_numpy(o_idx).to(dev)
        a_t = torch.from_numpy(a_idx).to(dev)
        lat = latents_all[o_t].float()
        st = states_dev[o_t]
        act = actions_dev[a_t]

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            loss, _ = policy.compute_loss(lat, st, act)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        opt.step()
        sched.step()
        if step % 16 == 0 or step == steps:
            ema.update(policy)
        if step % 50 == 0 or step == steps:
            losses.append(float(loss.detach().item()))
        if step % 1000 == 0 or step == steps:
            el = time.perf_counter() - t0
            vg = (torch.cuda.max_memory_allocated() / (1024**3)) if dev.type == "cuda" else 0.0
            print(
                f"  [Stage-1B] {step:6d}/{steps} | flow={np.mean(losses[-20:]):.5f} | "
                f"{step/max(el,1e-6):.1f} st/s | peak_vram={vg:.2f} GB",
                flush=True,
            )

    policy.config.use_grad_checkpoint = orig_ckpt
    policy.config.kp_noise_std, policy.config.tok_noise_std, policy.config.state_noise_std = orig_noise
    ema.load_into(policy)
    policy.eval()
    policy.save_pretrained(out_dir / "ema_checkpoint")
    peak_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if dev.type == "cuda" else 0.0
    opt.zero_grad(set_to_none=True)
    policy.zero_grad(set_to_none=True)
    del opt, sched, ema, latents_all, states_dev, actions_dev
    if dev.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
    return {
        "steps": steps,
        "batch_size": batch_size,
        "peak_vram_gb": round(peak_gb, 3),
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "final_flow_loss": round(float(np.mean(losses[-20:])), 5),
    }


def _distill_dense_meanflow(
    deployed_enc: DeployedCPUEncoder,
    teacher_pol: CoFlowDensePolicy,
    imgs_u8: torch.Tensor,
    states_t: torch.Tensor,
    actions_t: torch.Tensor,
    ep_ids: np.ndarray,
    out_dir: Path,
    *,
    seed: int = 42,
    steps: int = 8_000,
    batch_size: int = 64,
    lr: float = 1.5e-4,
    device: str = "cuda",
) -> dict[str, Any]:
    """Exact-interval FP32 MeanFlow-EX distillation on cached fused DenseRepViT latents."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Pre-encode dataset once on GPU with fused encoder (exact hybrid wire)
    enc_gpu = copy.deepcopy(deployed_enc.encoder).to(dev).eval()
    kp_dim = deployed_enc.cfg.num_kp * 2
    chunks: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, int(imgs_u8.shape[0]), 128):
            sl = imgs_u8[start : start + 128]
            x = (sl if isinstance(sl, torch.Tensor) else torch.from_numpy(np.array(sl, copy=True))).to(
                dev, dtype=torch.float32
            ) / 255.0
            flat = enc_gpu(x).to_flat()
            flat_q = ste_quantize_hybrid_wire(flat, kp_dim, grid_dtype=deployed_enc.cfg.latent_dtype)
            chunks.append(flat_q.cpu())
    del enc_gpu
    latents_all = torch.cat(chunks, dim=0).to(dev)
    states_dev = states_t.to(dev)
    actions_dev = actions_t.to(dev)

    teacher = copy.deepcopy(teacher_pol).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = copy.deepcopy(teacher_pol).to(dev).train()
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4, fused=(dev.type == "cuda"))
    ema = _FastGPUEMA(student, decay=0.990)

    n_total = len(ep_ids)
    ep_start = np.empty(n_total, dtype=np.int64)
    ep_end = np.empty(n_total, dtype=np.int64)
    for i in range(n_total):
        ep_start[i] = i if (i == 0 or ep_ids[i] != ep_ids[i - 1]) else ep_start[i - 1]
    for i in range(n_total - 1, -1, -1):
        ep_end[i] = i if (i == n_total - 1 or ep_ids[i] != ep_ids[i + 1]) else ep_end[i + 1]

    rng = np.random.default_rng(seed + 1000)
    t_obs = student.config.n_obs_steps
    horizon = student.config.horizon
    obs_offs = np.arange(-t_obs + 1, 1, dtype=np.int64)[None, :]
    act_offs = np.arange(horizon, dtype=np.int64)[None, :]
    dt_choices = torch.tensor([0.25, 0.5, 1.0], device=dev)

    t0 = time.perf_counter()
    losses: list[float] = []
    for step in range(1, steps + 1):
        idx = rng.integers(0, n_total, size=batch_size)
        o_t = torch.from_numpy(np.maximum(idx[:, None] + obs_offs, ep_start[idx][:, None])).to(dev)
        a_t = torch.from_numpy(np.minimum(idx[:, None] + act_offs, ep_end[idx][:, None])).to(dev)
        lat = latents_all[o_t]
        st = states_dev[o_t]
        act = actions_dev[a_t]

        # 70% exact-interval MeanFlow-EX targets + 30% real-data OT-CFM anchor
        n_real = max(1, int(batch_size * 0.30))
        opt.zero_grad(set_to_none=True)
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            cond_t = teacher.encode_observations(lat[n_real:], st[n_real:], training=False)
            uncond_t = teacher.encode_observations(
                lat[n_real:],
                st[n_real:],
                training=False,
                drop_visual_mask=torch.ones(batch_size - n_real, device=dev, dtype=torch.bool),
            )
            cfg_w = 1.25 if teacher.config.cfg_drop_prob > 0.0 else 1.0
            b_mf = batch_size - n_real

            def _guided_v(
                x_in: torch.Tensor,
                t_in: torch.Tensor,
                c_t: torch.Tensor = cond_t,
                u_t: torch.Tensor = uncond_t,
                w: float = cfg_w,
            ) -> torch.Tensor:
                if w > 1.0 + 1e-4:
                    vc, vu = teacher.predict_velocity(
                        torch.cat([x_in, x_in], dim=0),
                        torch.cat([t_in, t_in], dim=0),
                        torch.cat([c_t, u_t], dim=0),
                    ).float().chunk(2, dim=0)
                    return vu + w * (vc - vu)
                return teacher.predict_velocity(x_in, t_in, c_t).float()

            dt_v = dt_choices[torch.randint(0, len(dt_choices), (b_mf,), device=dev)]
            t_start = torch.rand(b_mf, device=dev) * (1.0 - dt_v).clamp(min=0.0)
            # Zero t_start on 40% of interval samples for exact 1-NFE coverage
            t_start = torch.where(torch.rand(b_mf, device=dev) < 0.4, torch.zeros_like(t_start), t_start)
            anchor_t = teacher.predict_anchor(cond_t) if teacher.config.use_anchor_flow else None
            x0 = teacher._sample_source_x0(
                (b_mf, horizon, student.config.action_dim), st[n_real:], dev, torch.float32, anchor=anchor_t
            )
            # Advance to t_start via 1 Midpoint step, then integrate t_start -> t_start + dt via 2 Midpoint steps
            x_cur = x0
            h_s = t_start
            v1 = _guided_v(x_cur, torch.zeros_like(t_start))
            vm = _guided_v(x_cur + 0.5 * h_s.view(b_mf, 1, 1) * v1, 0.5 * h_s)
            x_start = x_cur + h_s.view(b_mf, 1, 1) * vm
            x_end = x_start
            for k in range(2):
                h_i = dt_v / 2.0
                tk = t_start + k * h_i
                v1 = _guided_v(x_end, tk)
                vm = _guided_v(x_end + 0.5 * h_i.view(b_mf, 1, 1) * v1, tk + 0.5 * h_i)
                x_end = x_end + h_i.view(b_mf, 1, 1) * vm
            u_target = (x_end - x_start) / dt_v.view(b_mf, 1, 1).clamp(min=1e-4)

        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            loss_real, _ = student.compute_loss(lat[:n_real], st[:n_real], act[:n_real])
            cond_s = student.encode_observations(lat[n_real:], st[n_real:], training=True)
            u_pred = student.predict_velocity(x_start, t_start, cond_s, dt=dt_v)
            mse_mf = F.mse_loss(u_pred.float(), u_target.float())
            cos_mf = (1.0 - F.cosine_similarity(u_pred.float().flatten(1), u_target.float().flatten(1), dim=-1)).mean()
            vel_mf = F.mse_loss(u_pred[:, 1:].float() - u_pred[:, :-1].float(), u_target[:, 1:].float() - u_target[:, :-1].float())
            loss = 0.30 * loss_real + mse_mf + 0.15 * cos_mf + 0.25 * vel_mf

        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            if step % 8 == 0 or step == steps:
                ema.update(student)
            losses.append(float(loss.item()))

        if step % 2000 == 0 or step == steps:
            print(f"  [MeanFlow-EX] {step:5d}/{steps} | loss={np.mean(losses[-200:]):.5f}", flush=True)

    ema.load_into(student)
    student.eval()
    student.save_pretrained(out_dir / "ema_checkpoint")
    return {"steps": steps, "wall_seconds": round(time.perf_counter() - t0, 1), "final_loss": round(float(np.mean(losses[-200:])), 5)}


def _unpack_memmap(ds: Any) -> tuple[Any, torch.Tensor, torch.Tensor, np.ndarray]:
    st = ds.states if isinstance(ds.states, torch.Tensor) else torch.from_numpy(np.asarray(ds.states, dtype=np.float32))
    act = ds.actions if isinstance(ds.actions, torch.Tensor) else torch.from_numpy(np.asarray(ds.actions, dtype=np.float32))
    ep = ds.episode_indices.cpu().numpy() if isinstance(ds.episode_indices, torch.Tensor) else np.asarray(ds.episode_indices, dtype=np.int64)
    return ds.images, st.float(), act.float(), ep


def run_dense_suite_training(
    *,
    suite: str,
    scale: str = "xl",
    encoder_arch: str = "dense_repvit",
    seeds: list[int] | None = None,
    steps: int = 40_000,
    batch_size: int = 64,
    distill_dinov2: bool = True,
    dino_weight: float = 0.15,
    delta_actions: bool = False,
    history_delta_flow: bool = False,
    anchor_flow: bool = False,
    stage1b_steps: int = 0,
    resume_stage1b: bool = False,
    meanflow_steps: int = 0,
    out_root: Path | None = None,
) -> dict[str, Any]:
    """High-level suite dispatcher for `scripts/train.py --arch coflow_dense`."""
    root = project_root()
    configure_local_env(root)
    seeds = seeds or [42]
    out_base = out_root or (root / "outputs" / "dense_sota" / suite / f"coflow_dense_{scale}")
    preset = build_scale_preset(scale)

    if suite == "pusht":
        imgs_u8, states_t, actions_t, ep_ids = _unpack_memmap(load_image_dataset("lerobot/pusht", "observation.image"))
        grid_side, horizon, h_exec, shift_px, abs_dims = 6, 16, 8, 3, []
        latent_dtype, grad_accum = "int8", 1
    elif suite == "aloha_insertion":
        imgs_u8, states_t, actions_t, ep_ids = _unpack_memmap(
            load_image_dataset("lerobot/aloha_sim_insertion_human", "observation.images.top")
        )
        grid_side, horizon, h_exec, shift_px, abs_dims = 8, 50, 16, 0, [6, 13]
        latent_dtype, grad_accum = "int8", max(1, 48 // max(1, min(batch_size, 12)))
        batch_size = min(batch_size, 12)
    elif suite == "aloha_transfer":
        imgs_u8, states_t, actions_t, ep_ids = _unpack_memmap(
            load_image_dataset("lerobot/aloha_sim_transfer_cube_human", "observation.images.top")
        )
        grid_side, horizon, h_exec, shift_px, abs_dims = 8, 50, 16, 0, [6, 13]
        latent_dtype, grad_accum = "int8", max(1, 48 // max(1, min(batch_size, 12)))
        batch_size = min(batch_size, 12)
    elif suite == "metaworld_mt10":
        from robot_intel.benchmarks.metaworld_suite import load_or_collect_metaworld_mt10

        imgs_u8, states_t, actions_t, ep_ids = load_or_collect_metaworld_mt10(root=root)
        grid_side, horizon, h_exec, shift_px, abs_dims = 6, 16, 4, 0, [3]
        latent_dtype, grad_accum = "int8", 1
    else:
        raise ValueError(f"Unsupported suite: {suite}")

    teacher_feats: torch.Tensor | None = None
    if distill_dinov2:
        cache_p = root / ".cache" / "dinov2_features" / f"{suite}_g{grid_side}_d48.pt"
        t_meta = extract_and_cache_dense_teacher(imgs_u8, cache_p, grid_side=grid_side, target_dim=48)
        teacher_feats = t_meta["features"]
        print(f"[DenseTrain] Loaded teacher={t_meta['backend']} (var={t_meta['explained_variance']})", flush=True)

    ih, iw = int(imgs_u8.shape[2]), int(imgs_u8.shape[3])
    comp_cfg = CPUCompressorConfig(
        arch=encoder_arch,
        image_size=(ih, iw),
        state_dim=int(states_t.shape[-1]),
        action_dim=int(actions_t.shape[-1]),
        num_kp=48,
        num_tokens=grid_side * grid_side,
        token_dim=48,
        global_dim=64,
        latent_dtype=latent_dtype,
    )
    pol_cfg = CoFlowDenseConfig(
        num_kp=48,
        num_tokens=grid_side * grid_side,
        token_dim=48,
        global_dim=64,
        state_dim=int(states_t.shape[-1]),
        action_dim=int(actions_t.shape[-1]),
        n_obs_steps=2,
        horizon=horizon,
        n_action_steps=h_exec,
        d_model=preset["d_model"],
        n_heads=preset["n_heads"],
        n_layers=preset["n_layers"],
        dropout=preset["dropout"],
        use_grad_checkpoint=(min(ih, iw) > 160),
        action_mode="delta" if delta_actions else "absolute",
        abs_action_dims=abs_dims,
        history_delta_flow=history_delta_flow,
        use_anchor_flow=anchor_flow,
        use_meanflow=True,
    )

    seed_metas: dict[str, Any] = {}
    for s in seeds:
        s_dir = out_base / f"seed_{s}"
        if resume_stage1b and (s_dir / "cpu_encoder").exists() and (s_dir / "ema_checkpoint").exists():
            dep = DeployedCPUEncoder.from_pretrained(s_dir / "cpu_encoder", precision="fp32")
            pol = CoFlowDensePolicy.from_pretrained(s_dir / "ema_checkpoint", device="cuda")
            s1b = _train_stage1b_cached_latents(
                dep,
                pol,
                imgs_u8,
                states_t,
                actions_t,
                ep_ids,
                s_dir,
                seed=s,
                steps=max(1, stage1b_steps),
                batch_size=64,
            )
            mf = None
            if meanflow_steps > 0:
                mf = _distill_dense_meanflow(
                    dep,
                    pol,
                    imgs_u8,
                    states_t,
                    actions_t,
                    ep_ids,
                    s_dir / "meanflow_ex",
                    seed=s,
                    steps=meanflow_steps,
                    batch_size=64,
                )
            m_path = s_dir / "train_meta.json"
            m = json.loads(m_path.read_text(encoding="utf-8")) if m_path.exists() else {"seed": s}
            m["stage1b"] = s1b
            if mf is not None:
                m["meanflow_ex"] = mf
            m_path.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
            pol.zero_grad(set_to_none=True)
            pol.cpu()
            del dep, pol
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
            seed_metas[str(s)] = m
            continue

        dep_enc, trained_pol, m = train_dense_coflow(
            comp_cfg,
            pol_cfg,
            imgs_u8,
            states_t,
            actions_t,
            ep_ids,
            s_dir,
            teacher_feats=teacher_feats,
            seed=s,
            steps=steps,
            batch_size=batch_size,
            grad_accum=grad_accum,
            dino_weight=dino_weight,
            equivariant_pusht_shift_px=shift_px,
            stage1b_steps=stage1b_steps,
            meanflow_steps=meanflow_steps,
        )
        del dep_enc, trained_pol
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
        seed_metas[str(s)] = m
    return {"suite": suite, "scale": scale, "out_root": str(out_base), "seeds": seed_metas}
