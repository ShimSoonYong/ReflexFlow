"""Convolutional blocks, structural reparameterization, and spatial keypoint bottlenecks."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from reflex_flow.coflow.core.types import LatentPacket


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


class SobelEdgeLoss(nn.Module):
    """First-order Sobel gradient L1 loss for preserving sharp object boundaries."""

    def __init__(self) -> None:
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("kx", kx.repeat(3, 1, 1, 1))
        self.register_buffer("ky", ky.repeat(3, 1, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        px = F.conv2d(pred, self.kx, padding=1, groups=3)
        py = F.conv2d(pred, self.ky, padding=1, groups=3)
        tx = F.conv2d(target, self.kx, padding=1, groups=3)
        ty = F.conv2d(target, self.ky, padding=1, groups=3)
        return F.l1_loss(px, tx) + F.l1_loss(py, ty)


class DWConvBlock(nn.Module):
    """Depthwise-separable residual block with GroupNorm and SiLU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.use_res = stride == 1 and in_ch == out_ch
        g = 16 if out_ch % 16 == 0 else (8 if out_ch % 8 == 0 else 4)
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(g, out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm(self.pw(self.dw(x))))
        return x + out if self.use_res else out


class RepDWBlock(nn.Module):
    """Structurally reparameterized depthwise-separable block with GroupNorm.

    Trains parallel 3x3, 1x1, and identity depthwise branches plus dual 1x1 pointwise
    branches; `fuse_reparam()` algebraically collapses all branches into one depthwise
    and one pointwise convolution for inference.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, *, deploy: bool = False) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stride = stride
        self.deploy = deploy
        self.use_id = stride == 1
        self.use_res = stride == 1 and in_ch == out_ch

        if deploy:
            self.dw_fused: nn.Conv2d | None = nn.Conv2d(
                in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=True
            )
            self.pw_fused: nn.Conv2d | None = nn.Conv2d(in_ch, out_ch, 1, bias=True)
            self.dw_3x3: nn.Conv2d | None = None
            self.dw_1x1: nn.Conv2d | None = None
            self.pw_a: nn.Conv2d | None = None
            self.pw_b: nn.Conv2d | None = None
        else:
            self.dw_fused = None
            self.pw_fused = None
            self.dw_3x3 = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=True)
            self.dw_1x1 = nn.Conv2d(in_ch, in_ch, 1, stride=stride, padding=0, groups=in_ch, bias=True)
            self.pw_a = nn.Conv2d(in_ch, out_ch, 1, bias=True)
            self.pw_b = nn.Conv2d(in_ch, out_ch, 1, bias=True)
            nn.init.normal_(self.dw_1x1.weight, std=0.02)
            nn.init.zeros_(self.dw_1x1.bias)
            nn.init.normal_(self.pw_b.weight, std=0.02)
            nn.init.zeros_(self.pw_b.bias)

        self.gn1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            assert self.dw_fused is not None and self.pw_fused is not None
            h = self.act(self.gn1(self.dw_fused(x)))
            out = self.act(self.gn2(self.pw_fused(h)))
        else:
            assert self.dw_3x3 is not None and self.dw_1x1 is not None
            assert self.pw_a is not None and self.pw_b is not None
            dw = self.dw_3x3(x) + self.dw_1x1(x)
            if self.use_id:
                dw = dw + x
            h = self.act(self.gn1(dw))
            out = self.act(self.gn2(self.pw_a(h) + self.pw_b(h)))
        return x + out if self.use_res else out

    @torch.no_grad()
    def fuse_reparam(self) -> RepDWBlock:
        """Merge parallel training branches into single-branch deployment convolutions."""
        if self.deploy:
            return self
        assert self.dw_3x3 is not None and self.dw_1x1 is not None
        assert self.pw_a is not None and self.pw_b is not None

        w_dw = self.dw_3x3.weight.detach().clone()
        w_dw[:, :, 1:2, 1:2] += self.dw_1x1.weight.detach()
        if self.use_id:
            w_dw[:, :, 1, 1] += 1.0
        b_dw = self.dw_3x3.bias.detach().clone() + self.dw_1x1.bias.detach()

        w_pw = self.pw_a.weight.detach().clone() + self.pw_b.weight.detach()
        b_pw = self.pw_a.bias.detach().clone() + self.pw_b.bias.detach()

        dev, dt = w_dw.device, w_dw.dtype
        self.dw_fused = nn.Conv2d(
            self.in_ch, self.in_ch, 3, stride=self.stride, padding=1, groups=self.in_ch, bias=True
        ).to(device=dev, dtype=dt)
        self.dw_fused.weight.copy_(w_dw)
        self.dw_fused.bias.copy_(b_dw)

        self.pw_fused = nn.Conv2d(self.in_ch, self.out_ch, 1, bias=True).to(device=dev, dtype=dt)
        self.pw_fused.weight.copy_(w_pw)
        self.pw_fused.bias.copy_(b_pw)

        self.dw_3x3 = None
        self.dw_1x1 = None
        self.pw_a = None
        self.pw_b = None
        self.deploy = True
        return self


class SpatialSoftmax2DWithSpread(nn.Module):
    """Differentiable 2D Spatial Softmax emitting keypoint centroids and 2nd-order spread."""

    def __init__(self, in_channels: int, num_kp: int, init_temp: float = 1.0) -> None:
        super().__init__()
        self.num_kp = num_kp
        self.conv = nn.Conv2d(in_channels, num_kp, kernel_size=1)
        self.log_temp = nn.Parameter(torch.full((1, num_kp, 1), math.log(init_temp)))

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = feat.shape
        logits = self.conv(feat).reshape(b, self.num_kp, h * w)
        temp = self.log_temp.exp().clamp(0.1, 10.0)
        prob = F.softmax(logits / temp, dim=-1)

        ys = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        gx_flat = gx.reshape(1, 1, h * w)
        gy_flat = gy.reshape(1, 1, h * w)

        mu_x = (prob * gx_flat).sum(dim=-1)
        mu_y = (prob * gy_flat).sum(dim=-1)
        kp_xy = torch.stack([mu_x, mu_y], dim=-1)

        var_xy = (
            (prob * (gx_flat - mu_x.unsqueeze(-1)).pow(2)).sum(dim=-1)
            + (prob * (gy_flat - mu_y.unsqueeze(-1)).pow(2)).sum(dim=-1)
        )
        spread = torch.sqrt(var_xy.clamp(min=1e-6))
        return kp_xy, spread


class AttendedKeypointBottleneck(nn.Module):
    """Two-scale spatial keypoint, attention-pooled token, and global descriptor bottleneck."""

    def __init__(
        self,
        fine_ch: int,
        coarse_ch: int,
        num_kp: int,
        num_tokens: int,
        token_dim: int,
        global_dim: int,
    ) -> None:
        super().__init__()
        self.num_kp = num_kp
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.global_dim = global_dim

        self.k_fine = max(1, (num_kp * 2) // 3)
        self.k_coarse = max(0, num_kp - self.k_fine)
        self.ssm_fine = SpatialSoftmax2D(fine_ch, num_kp=self.k_fine)
        self.ssm_coarse = SpatialSoftmax2D(coarse_ch, num_kp=self.k_coarse) if self.k_coarse > 0 else None

        self.tok_attn = nn.Conv2d(fine_ch, num_tokens, kernel_size=1)
        self.tok_val = nn.Conv2d(fine_ch, token_dim, kernel_size=1)
        self.tok_norm = nn.LayerNorm(token_dim)
        self.glob_proj = nn.Sequential(nn.Linear(coarse_ch, global_dim), nn.LayerNorm(global_dim))

    def forward(self, f_fine: torch.Tensor, f_coarse: torch.Tensor) -> LatentPacket:
        b = f_fine.shape[0]
        kp_f = self.ssm_fine(f_fine).reshape(b, self.k_fine, 2)
        if self.ssm_coarse is not None:
            kp_c = self.ssm_coarse(f_coarse).reshape(b, self.k_coarse, 2)
            kp_xy = torch.cat([kp_f, kp_c], dim=1)
        else:
            kp_xy = kp_f

        attn = F.softmax(self.tok_attn(f_fine).reshape(b, self.num_tokens, -1), dim=-1)
        vals = self.tok_val(f_fine).reshape(b, self.token_dim, -1)
        feat_tokens = self.tok_norm(torch.bmm(attn, vals.transpose(1, 2)))
        glob = self.glob_proj(f_coarse.mean(dim=(-2, -1)))
        return LatentPacket(kp_xy=kp_xy, feat_tokens=feat_tokens, global_vec=glob)


class PRISMKeypointBottleneck(nn.Module):
    """Three-scale (stride-4/8/16) keypoint and spatial-spread bottleneck."""

    def __init__(
        self,
        hi_ch: int,
        fine_ch: int,
        coarse_ch: int,
        num_kp: int,
        num_tokens: int,
        token_dim: int,
        global_dim: int,
    ) -> None:
        super().__init__()
        self.num_kp = num_kp
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.global_dim = global_dim

        self.k_hi = max(1, num_kp // 3)
        self.k_fine = max(1, num_kp // 3)
        self.k_coarse = max(0, num_kp - self.k_hi - self.k_fine)

        self.ssm_hi = SpatialSoftmax2DWithSpread(hi_ch, num_kp=self.k_hi)
        self.ssm_fine = SpatialSoftmax2DWithSpread(fine_ch, num_kp=self.k_fine)
        self.ssm_coarse = (
            SpatialSoftmax2DWithSpread(coarse_ch, num_kp=self.k_coarse) if self.k_coarse > 0 else None
        )

        self.tok_attn = nn.Conv2d(fine_ch, num_tokens, kernel_size=1)
        self.tok_val = nn.Conv2d(fine_ch, token_dim, kernel_size=1)
        self.tok_norm = nn.LayerNorm(token_dim)
        self.glob_proj = nn.Sequential(
            nn.Linear(coarse_ch + num_kp, global_dim),
            nn.LayerNorm(global_dim),
        )

    def forward(self, f_hi: torch.Tensor, f_fine: torch.Tensor, f_coarse: torch.Tensor) -> LatentPacket:
        b = f_fine.shape[0]
        kp_h, sp_h = self.ssm_hi(f_hi)
        kp_f, sp_f = self.ssm_fine(f_fine)
        if self.ssm_coarse is not None:
            kp_c, sp_c = self.ssm_coarse(f_coarse)
            kp_xy = torch.cat([kp_h, kp_f, kp_c], dim=1)
            spread = torch.cat([sp_h, sp_f, sp_c], dim=1)
        else:
            kp_xy = torch.cat([kp_h, kp_f], dim=1)
            spread = torch.cat([sp_h, sp_f], dim=1)

        attn = F.softmax(self.tok_attn(f_fine).reshape(b, self.num_tokens, -1), dim=-1)
        vals = self.tok_val(f_fine).reshape(b, self.token_dim, -1)
        feat_tokens = self.tok_norm(torch.bmm(attn, vals.transpose(1, 2)))
        glob = self.glob_proj(torch.cat([f_coarse.mean(dim=(-2, -1)), spread], dim=-1))
        return LatentPacket(kp_xy=kp_xy, feat_tokens=feat_tokens, global_vec=glob)


class OmniSpreadKeypointBottleneck(nn.Module):
    """Two-scale spread-aware bottleneck operating on PANet-fused stride-8 and stride-16 maps."""

    def __init__(
        self,
        fine_ch: int,
        coarse_ch: int,
        num_kp: int,
        num_tokens: int,
        token_dim: int,
        global_dim: int,
    ) -> None:
        super().__init__()
        self.num_kp = num_kp
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.global_dim = global_dim

        self.k_fine = max(1, (2 * num_kp) // 3)
        self.k_coarse = max(0, num_kp - self.k_fine)
        self.ssm_fine = SpatialSoftmax2DWithSpread(fine_ch, num_kp=self.k_fine)
        self.ssm_coarse = (
            SpatialSoftmax2DWithSpread(coarse_ch, num_kp=self.k_coarse) if self.k_coarse > 0 else None
        )

        self.tok_attn = nn.Conv2d(fine_ch, num_tokens, kernel_size=1)
        self.tok_val = nn.Conv2d(fine_ch, token_dim, kernel_size=1)
        self.tok_norm = nn.LayerNorm(token_dim)
        self.glob_proj = nn.Sequential(
            nn.Linear(coarse_ch + num_kp, global_dim),
            nn.LayerNorm(global_dim),
        )

    def forward(self, f_fine: torch.Tensor, f_coarse: torch.Tensor) -> LatentPacket:
        b = f_fine.shape[0]
        kp_f, sp_f = self.ssm_fine(f_fine)
        if self.ssm_coarse is not None:
            kp_c, sp_c = self.ssm_coarse(f_coarse)
            kp_xy = torch.cat([kp_f, kp_c], dim=1)
            spread = torch.cat([sp_f, sp_c], dim=1)
        else:
            kp_xy = kp_f
            spread = sp_f

        attn = F.softmax(self.tok_attn(f_fine).reshape(b, self.num_tokens, -1), dim=-1)
        vals = self.tok_val(f_fine).reshape(b, self.token_dim, -1)
        feat_tokens = self.tok_norm(torch.bmm(attn, vals.transpose(1, 2)))
        glob = self.glob_proj(torch.cat([f_coarse.mean(dim=(-2, -1)), spread], dim=-1))
        return LatentPacket(kp_xy=kp_xy, feat_tokens=feat_tokens, global_vec=glob)
