"""Offline foundation-vision teacher extraction for dense spatial distillation.

Extracts dense spatial patch feature grids once per dataset (zero runtime overhead) using
DINOv2-Small (`facebook/dinov2-small`) when available, with an offline-safe torchvision
ConvNeXt-Small/ResNet-50 fallback, then compresses via deterministic SVD/PCA to target token_dim.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_intel.coflow.compressors.data import load_image_dataset
from robot_intel.env_paths import configure_local_env, project_root


class DenseVisionTeacher(nn.Module):
    """Unified wrapper emitting (B, G*G, D_teacher) spatial feature grids."""

    def __init__(self, backend: str = "dinov2", grid_side: int = 8) -> None:
        super().__init__()
        self.grid_side = grid_side
        self.backend = backend
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if backend == "dinov2":
            try:
                from transformers import AutoModel

                try:
                    self.model = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True)
                except Exception:
                    self.model = AutoModel.from_pretrained("facebook/dinov2-small")
                self.model.eval()
                self.out_dim = int(self.model.config.hidden_size)
                self.input_hw = (224, 224)
                return
            except Exception as exc:
                print(f"[Teacher] DINOv2 unavailable ({exc}); falling back to torchvision ResNet-50.", flush=True)
                self.backend = "resnet50"

        import torchvision.models as tv_models

        try:
            r50 = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V2)
        except Exception:
            r50 = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
            self.backend = "resnet18"
        self.model = nn.Sequential(r50.conv1, r50.bn1, r50.relu, r50.maxpool, r50.layer1, r50.layer2, r50.layer3)
        self.model.eval()
        self.out_dim = 1024 if self.backend == "resnet50" else 256
        self.input_hw = (224, 224)

    @torch.inference_mode()
    def forward(self, imgs_01: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(imgs_01, size=self.input_hw, mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        if self.backend == "dinov2":
            out = self.model(pixel_values=x).last_hidden_state[:, 1:, :]  # drop CLS token -> (B, 256, 384)
            side = int(round(out.shape[1] ** 0.5))
            fmap = out.transpose(1, 2).reshape(x.shape[0], self.out_dim, side, side)
        else:
            fmap = self.model(x)
        pooled = F.adaptive_avg_pool2d(fmap, (self.grid_side, self.grid_side))
        return pooled.flatten(2).transpose(1, 2)  # (B, G*G, D)


def extract_and_cache_dense_teacher(
    imgs_u8: torch.Tensor,
    cache_path: Path,
    *,
    grid_side: int = 8,
    target_dim: int = 48,
    batch_size: int = 128,
    backend: str = "dinov2",
    device: str = "cuda",
) -> dict[str, Any]:
    """Compute PCA-compressed dense teacher grids (N, G*G, target_dim) in fp16 and save to disk."""
    if cache_path.exists():
        meta = torch.load(cache_path, map_location="cpu", weights_only=False)
        if meta.get("grid_side") == grid_side and meta.get("target_dim") == target_dim and meta["features"].shape[0] == imgs_u8.shape[0]:
            return meta

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    teacher = DenseVisionTeacher(backend=backend, grid_side=grid_side).to(dev).eval()
    n = int(imgs_u8.shape[0])
    raw_chunks: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            sl = imgs_u8[start : start + batch_size]
            batch = (sl if isinstance(sl, torch.Tensor) else torch.from_numpy(np.array(sl, copy=True))).to(
                dev, dtype=torch.float32
            ) / 255.0
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                feats = teacher(batch)
            raw_chunks.append(feats.float().cpu())
    all_raw = torch.cat(raw_chunks, dim=0)  # (N, M, D_t)
    flat = all_raw.reshape(-1, all_raw.shape[-1])
    mean = flat.mean(dim=0, keepdim=True)
    centered = flat - mean
    # Subsample rows for fast deterministic SVD on CPU
    step = max(1, centered.shape[0] // 32_768)
    sub = centered[::step]
    _, s_vals, vh = torch.linalg.svd(sub, full_matrices=False)
    k = min(target_dim, vh.shape[0])
    basis = vh[:k].T  # (D_t, k)
    explained = float((s_vals[:k].pow(2).sum() / s_vals.pow(2).sum().clamp_min(1e-8)).item())
    proj = (centered @ basis).reshape(n, grid_side * grid_side, k)
    if k < target_dim:
        proj = F.pad(proj, (0, target_dim - k))
    # Standardize per channel to unit variance for stable distillation loss
    p_std = proj.std(dim=(0, 1), keepdim=True).clamp(min=1e-4)
    proj_n = (proj / p_std).to(torch.float16)

    payload = {
        "backend": teacher.backend,
        "grid_side": grid_side,
        "target_dim": target_dim,
        "explained_variance": round(explained, 4),
        "features": proj_n,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


SUITE_DATASET_SPEC: dict[str, dict[str, Any]] = {
    "pusht": {
        "repo_id": "lerobot/pusht",
        "image_key": "observation.image",
        "resize_hw": None,
        "grid_side": 6,
        "target_dim": 48,
    },
    "aloha_insertion": {
        "repo_id": "lerobot/aloha_sim_insertion_human",
        "image_key": "observation.images.top",
        "resize_hw": None,
        "grid_side": 8,
        "target_dim": 48,
    },
    "aloha_transfer": {
        "repo_id": "lerobot/aloha_sim_transfer_cube_human",
        "image_key": "observation.images.top",
        "resize_hw": None,
        "grid_side": 8,
        "target_dim": 48,
    },
}


def cache_dinov2_features_for_suite(suite: str, *, root: Path | None = None, backend: str = "dinov2") -> dict[str, Any]:
    """Extract and persist offline dense teacher features for a registered suite."""
    base = (root or project_root()).resolve()
    configure_local_env(base)
    spec = SUITE_DATASET_SPEC[suite]
    ds = load_image_dataset(spec["repo_id"], spec["image_key"], resize_hw=spec["resize_hw"])
    cache_path = base / ".cache" / "dinov2_features" / f"{suite}_g{spec['grid_side']}_d{spec['target_dim']}.pt"
    meta = extract_and_cache_dense_teacher(
        ds.images,
        cache_path,
        grid_side=spec["grid_side"],
        target_dim=spec["target_dim"],
        backend=backend,
    )
    return {
        "suite": suite,
        "cache_path": str(cache_path),
        "backend": meta["backend"],
        "shape": list(meta["features"].shape),
        "explained_variance": meta["explained_variance"],
    }
