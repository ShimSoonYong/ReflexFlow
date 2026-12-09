"""Training-free analytical and frozen-backbone CPU visual compressors."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from robot_intel.coflow.core.types import CPUCompressorConfig, LatentPacket


def _dct_matrix(n: int) -> torch.Tensor:
    k = torch.arange(n, dtype=torch.float32)[:, None]
    i = torch.arange(n, dtype=torch.float32)[None, :]
    mat = torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    mat[0] *= math.sqrt(1.0 / n)
    mat[1:] *= math.sqrt(2.0 / n)
    return mat


def _spatial_moments_xy(maps: torch.Tensor) -> torch.Tensor:
    """Compute quadratic-weighted spatial centers of mass in [-1, 1] for (B, C, H, W) maps."""
    _, _, h, w = maps.shape
    weights = maps.clamp(min=0.0).pow(2)
    prob = weights / weights.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    ys = torch.linspace(-1.0, 1.0, h, device=maps.device, dtype=maps.dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=maps.device, dtype=maps.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ex = (prob * gx[None, None]).sum(dim=(-2, -1))
    ey = (prob * gy[None, None]).sum(dim=(-2, -1))
    return torch.stack([ex, ey], dim=-1)


class TrainingFreeDCTEncoder(nn.Module):
    """Analytical 2D DCT-II and chromatic/edge spatial-moment compressor."""

    def __init__(self, cfg: CPUCompressorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.grid = 32
        self.register_buffer("dct_mat", _dct_matrix(self.grid))
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", kx.repeat(3, 1, 1, 1))
        self.register_buffer("sobel_y", ky.repeat(3, 1, 1, 1))

        gen = torch.Generator().manual_seed(12345)
        raw_dct_dim = 3 * 12 * 12
        self.register_buffer("proj_tok", self._ortho(raw_dct_dim, cfg.num_tokens * cfg.token_dim, gen))
        self.register_buffer("proj_glob", self._ortho(raw_dct_dim, cfg.global_dim, gen))

    @staticmethod
    def _ortho(in_d: int, out_d: int, gen: torch.Generator) -> torch.Tensor:
        w = torch.randn(in_d, out_d, generator=gen)
        if in_d >= out_d:
            q, _ = torch.linalg.qr(w)
            return q[:, :out_d].contiguous()
        q, _ = torch.linalg.qr(w.T)
        return q.T.contiguous() * math.sqrt(out_d / float(in_d))

    @torch.inference_mode()
    def forward(self, img: torch.Tensor) -> LatentPacket:
        b = img.shape[0]
        x = F.interpolate(img, size=(self.grid, self.grid), mode="area")
        d = self.dct_mat[:12]
        dct_flat = torch.einsum("ih,bchw,jw->bcij", d, x, d).reshape(b, -1)
        dct_flat = (dct_flat - dct_flat.mean(dim=-1, keepdim=True)) / dct_flat.std(dim=-1, keepdim=True).clamp(min=1e-5)

        feat_tokens = (dct_flat @ self.proj_tok).reshape(b, self.cfg.num_tokens, self.cfg.token_dim)
        global_vec = dct_flat @ self.proj_glob

        gx = F.conv2d(x, self.sobel_x, padding=1, groups=3).abs()
        gy = F.conv2d(x, self.sobel_y, padding=1, groups=3).abs()
        grad_mag = gx + gy
        r, g, bl = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        maps = torch.cat(
            [
                x,
                (r - g).abs(),
                (g - bl).abs(),
                (bl - r).abs(),
                (r - 0.5 * (g + bl)).clamp(min=0),
                (g - 0.5 * (r + bl)).clamp(min=0),
                (bl - 0.5 * (r + g)).clamp(min=0),
                grad_mag,
                gx,
                gy,
                (x - x.mean(dim=(-2, -1), keepdim=True)).abs(),
                (1.0 - x).clamp(min=0),
            ],
            dim=1,
        )
        half = self.grid // 2
        q_maps = torch.cat(
            [
                grad_mag[:, :, :half, :half],
                grad_mag[:, :, :half, half:],
                grad_mag[:, :, half:, :half],
                grad_mag[:, :, half:, half:],
                maps[:, :12, :half, :half],
                maps[:, :12, half:, half:],
            ],
            dim=1,
        )
        kp_all = torch.cat([_spatial_moments_xy(maps), _spatial_moments_xy(q_maps)], dim=1)
        if kp_all.shape[1] >= self.cfg.num_kp:
            kp_xy = kp_all[:, : self.cfg.num_kp]
        else:
            reps = (self.cfg.num_kp + kp_all.shape[1] - 1) // kp_all.shape[1]
            kp_xy = kp_all.repeat(1, reps, 1)[:, : self.cfg.num_kp]
        return LatentPacket(kp_xy=kp_xy, feat_tokens=feat_tokens, global_vec=global_vec)


class TrainingFreeHaarEncoder(nn.Module):
    """Three-level 2D Haar wavelet spatial-moment and subband compressor."""

    def __init__(self, cfg: CPUCompressorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.grid = 64
        gen = torch.Generator().manual_seed(54321)
        raw_dim = 3 * 8 * 8 * 4
        self.register_buffer("proj_tok", TrainingFreeDCTEncoder._ortho(raw_dim, cfg.num_tokens * cfg.token_dim, gen))
        self.register_buffer("proj_glob", TrainingFreeDCTEncoder._ortho(raw_dim, cfg.global_dim, gen))

    @staticmethod
    def _haar_step(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        ll = 0.5 * (x00 + x01 + x10 + x11)
        lh = 0.5 * (x00 - x01 + x10 - x11)
        hl = 0.5 * (x00 + x01 - x10 - x11)
        hh = 0.5 * (x00 - x01 - x10 + x11)
        return ll, lh, hl, hh

    @torch.inference_mode()
    def forward(self, img: torch.Tensor) -> LatentPacket:
        b = img.shape[0]
        x = F.interpolate(img, size=(self.grid, self.grid), mode="area")
        ll1, lh1, hl1, hh1 = self._haar_step(x)
        ll2, lh2, hl2, hh2 = self._haar_step(ll1)
        ll3, lh3, hl3, hh3 = self._haar_step(ll2)

        feat = torch.cat([ll3, lh3.abs(), hl3.abs(), hh3.abs()], dim=1).reshape(b, -1)
        feat = (feat - feat.mean(dim=-1, keepdim=True)) / feat.std(dim=-1, keepdim=True).clamp(min=1e-5)
        feat_tokens = (feat @ self.proj_tok).reshape(b, self.cfg.num_tokens, self.cfg.token_dim)
        global_vec = feat @ self.proj_glob

        kp1 = _spatial_moments_xy(
            torch.cat([lh1.abs(), hl1.abs(), hh1.abs(), lh1.clamp(min=0), hl1.clamp(min=0), (-lh1).clamp(min=0)], dim=1)
        )
        kp2 = _spatial_moments_xy(
            torch.cat(
                [lh2.abs(), hl2.abs(), hh2.abs(), ll2, (ll2 - ll2.mean((-2, -1), keepdim=True)).abs(), (-hl2).clamp(min=0)],
                dim=1,
            )
        )
        kp3 = _spatial_moments_xy(
            torch.cat([lh3.abs(), hl3.abs(), hh3.abs(), ll3, (1.0 - ll3).clamp(min=0)], dim=1)
        )
        kp_all = torch.cat([kp1, kp2, kp3], dim=1)
        if kp_all.shape[1] >= self.cfg.num_kp:
            kp_xy = kp_all[:, : self.cfg.num_kp]
        else:
            reps = (self.cfg.num_kp + kp_all.shape[1] - 1) // kp_all.shape[1]
            kp_xy = kp_all.repeat(1, reps, 1)[:, : self.cfg.num_kp]
        return LatentPacket(kp_xy=kp_xy, feat_tokens=feat_tokens, global_vec=global_vec)


class TrainingFreeFrozenR18Encoder(nn.Module):
    """Frozen ImageNet ResNet-18 paired with variance-selected keypoints and SVD/PCA projections."""

    def __init__(self, cfg: CPUCompressorConfig, pretrained: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tv_models.resnet18(weights=weights)
        self.stem_l2 = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool, backbone.layer1, backbone.layer2
        )
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("kp_ch_l2", torch.linspace(0, 127, steps=max(1, (cfg.num_kp * 2) // 3)).long())
        k_c = max(0, cfg.num_kp - len(self.kp_ch_l2))
        self.register_buffer("kp_ch_l3", torch.linspace(0, 255, steps=max(1, k_c)).long()[:k_c])

        gen = torch.Generator().manual_seed(98765)
        self.register_buffer("tok_mean", torch.zeros(128))
        self.register_buffer("tok_proj", TrainingFreeDCTEncoder._ortho(128, cfg.token_dim, gen))
        self.register_buffer("glob_mean", torch.zeros(512))
        self.register_buffer("glob_proj", TrainingFreeDCTEncoder._ortho(512, cfg.global_dim, gen))

    @torch.inference_mode()
    def fit_pca_subspace(self, sample_images: torch.Tensor) -> None:
        """Fit linear PCA projections and high-variance channel selection without backpropagation."""
        device = next(self.parameters()).device
        f2_list, f3_list, f4_list = [], [], []
        for i in range(0, min(len(sample_images), 512), 32):
            x = sample_images[i : i + 32].to(device=device, dtype=torch.float32)
            if x.max() > 1.5:
                x = x / 255.0
            xn = (x - self.img_mean) / self.img_std
            f2 = self.stem_l2(xn)
            f3 = self.layer3(f2)
            f4 = self.layer4(f3)
            f2_list.append(f2.cpu())
            f3_list.append(f3.cpu())
            f4_list.append(f4.mean(dim=(-2, -1)).cpu())

        f2_all = torch.cat(f2_list, dim=0)
        f3_all = torch.cat(f3_list, dim=0)
        f4_all = torch.cat(f4_list, dim=0)

        var2 = _spatial_moments_xy(F.relu(f2_all)).var(dim=0).sum(dim=-1)
        self.kp_ch_l2.copy_(torch.topk(var2, k=len(self.kp_ch_l2)).indices.to(self.kp_ch_l2.device))
        if len(self.kp_ch_l3) > 0:
            var3 = _spatial_moments_xy(F.relu(f3_all)).var(dim=0).sum(dim=-1)
            self.kp_ch_l3.copy_(torch.topk(var3, k=len(self.kp_ch_l3)).indices.to(self.kp_ch_l3.device))

        tok_samples = F.adaptive_avg_pool2d(f2_all, (2, 4)).flatten(2).transpose(1, 2).reshape(-1, 128)
        tm = tok_samples.mean(dim=0)
        _, _, vh_t = torch.linalg.svd(tok_samples - tm, full_matrices=False)
        self.tok_mean.copy_(tm.to(self.tok_mean.device))
        self.tok_proj.copy_(vh_t[: self.cfg.token_dim].T.contiguous().to(self.tok_proj.device))

        gm = f4_all.mean(dim=0)
        _, _, vh_g = torch.linalg.svd(f4_all - gm, full_matrices=False)
        self.glob_mean.copy_(gm.to(self.glob_mean.device))
        self.glob_proj.copy_(vh_g[: self.cfg.global_dim].T.contiguous().to(self.glob_proj.device))

    @torch.inference_mode()
    def forward(self, img: torch.Tensor) -> LatentPacket:
        xn = (img - self.img_mean) / self.img_std
        f2 = self.stem_l2(xn)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        kp_f = _spatial_moments_xy(F.relu(f2[:, self.kp_ch_l2]))
        if len(self.kp_ch_l3) > 0:
            kp_xy = torch.cat([kp_f, _spatial_moments_xy(F.relu(f3[:, self.kp_ch_l3]))], dim=1)
        else:
            kp_xy = kp_f

        m = self.cfg.num_tokens
        gh = int(math.floor(math.sqrt(m)))
        while m % gh != 0 and gh > 1:
            gh -= 1
        gw = m // gh
        grid_tok = F.adaptive_avg_pool2d(f2, (gh, gw)).flatten(2).transpose(1, 2)
        feat_tokens = (grid_tok - self.tok_mean) @ self.tok_proj
        global_vec = (f4.mean(dim=(-2, -1)) - self.glob_mean) @ self.glob_proj
        return LatentPacket(kp_xy=kp_xy, feat_tokens=feat_tokens, global_vec=global_vec)
