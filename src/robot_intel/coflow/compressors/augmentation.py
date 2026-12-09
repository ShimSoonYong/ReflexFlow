"""Spatial-shift and photometric data augmentations for visual compressor training."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from robot_intel.coflow.core.types import CompressorAugConfig


def apply_stage_a_augmentation(
    img_t: torch.Tensor,
    img_next: torch.Tensor,
    aug: CompressorAugConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply replicate-padded matched shift and photometric noise to an image pair."""
    if not aug.enabled or aug.prob <= 0.0:
        return img_t, img_next
    b, _, h, w = img_t.shape
    dev = img_t.device
    mask = (torch.rand((b, 1, 1, 1), device=dev) < aug.prob).to(img_t.dtype)

    pad = int(aug.max_shift_px)
    if pad > 0 and h > 2 * pad and w > 2 * pad:
        padded_t = F.pad(img_t, (pad, pad, pad, pad), mode="replicate")
        padded_n = F.pad(img_next, (pad, pad, pad, pad), mode="replicate")
        dy = int(torch.randint(0, 2 * pad + 1, (1,)).item())
        dx = int(torch.randint(0, 2 * pad + 1, (1,)).item())
        img_t = mask * padded_t[:, :, dy : dy + h, dx : dx + w] + (1.0 - mask) * img_t
        img_next = mask * padded_n[:, :, dy : dy + h, dx : dx + w] + (1.0 - mask) * img_next

    lo, hi = aug.gain_range
    gain = torch.empty((b, 1, 1, 1), device=dev, dtype=img_t.dtype).uniform_(lo, hi)
    bias = torch.randn((b, 1, 1, 1), device=dev, dtype=img_t.dtype) * aug.bias_std
    noise = torch.randn_like(img_t) * aug.noise_std
    aug_t = (img_t * gain + bias + noise).clamp(0.0, 1.0)
    img_t = mask * aug_t + (1.0 - mask) * img_t
    return img_t, img_next


def apply_temporal_drq_augmentation(
    imgs: torch.Tensor,
    aug: CompressorAugConfig,
) -> torch.Tensor:
    """Apply temporally consistent replicate-padded random shift and photometric jitter.

    Args:
        imgs: Tensor of shape (B, T_obs, 3, H, W) in [0, 1].
    """
    if not aug.enabled or aug.prob <= 0.0:
        return imgs
    b, t_obs, c, h, w = imgs.shape
    dev = imgs.device
    dt = imgs.dtype
    mask = (torch.rand((b, 1, 1, 1, 1), device=dev) < aug.prob).to(dt)

    pad = int(aug.max_shift_px)
    if pad > 0 and h > 2 * pad and w > 2 * pad:
        flat = imgs.reshape(b * t_obs, c, h, w)
        padded = F.pad(flat, (pad, pad, pad, pad), mode="replicate").reshape(
            b, t_obs, c, h + 2 * pad, w + 2 * pad
        )
        shift_y = torch.randint(-pad, pad + 1, (b,), device=dev, dtype=torch.float32)
        shift_x = torch.randint(-pad, pad + 1, (b,), device=dev, dtype=torch.float32)
        ys = torch.linspace(-1.0, 1.0, h + 2 * pad, device=dev)[pad : pad + h]
        xs = torch.linspace(-1.0, 1.0, w + 2 * pad, device=dev)[pad : pad + w]
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        step_y = 2.0 / float(h + 2 * pad - 1)
        step_x = 2.0 / float(w + 2 * pad - 1)
        grid = torch.stack(
            [
                gx.unsqueeze(0) + shift_x.view(b, 1, 1) * step_x,
                gy.unsqueeze(0) + shift_y.view(b, 1, 1) * step_y,
            ],
            dim=-1,
        )
        grid_rep = grid.unsqueeze(1).expand(b, t_obs, h, w, 2).reshape(b * t_obs, h, w, 2)
        cropped = F.grid_sample(
            padded.reshape(b * t_obs, c, h + 2 * pad, w + 2 * pad).to(torch.float32),
            grid_rep,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).to(dt).reshape(b, t_obs, c, h, w)
        imgs = mask * cropped + (1.0 - mask) * imgs

    lo, hi = aug.gain_range
    gain = torch.empty((b, 1, 1, 1, 1), device=dev, dtype=dt).uniform_(lo, hi)
    bias = torch.randn((b, 1, 1, 1, 1), device=dev, dtype=dt) * aug.bias_std
    noise = torch.randn_like(imgs) * aug.noise_std
    aug_imgs = (imgs * gain + bias + noise).clamp(0.0, 1.0)
    return mask * aug_imgs + (1.0 - mask) * imgs
