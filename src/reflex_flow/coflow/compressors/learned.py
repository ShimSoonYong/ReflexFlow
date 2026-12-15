"""Learned CPU-native visual encoder architectures and Stage-A asymmetric wrapper."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from reflex_flow.coflow.compressors.blocks import (
    AttendedKeypointBottleneck,
    DWConvBlock,
    OmniSpreadKeypointBottleneck,
    PRISMKeypointBottleneck,
    RepDWBlock,
    SobelEdgeLoss,
)
from reflex_flow.coflow.core.types import CPUCompressorConfig, LatentPacket

if TYPE_CHECKING:
    from reflex_flow.coflow.compressors.deployed import DeployedCPUEncoder


class DWConvCPUEncoder(nn.Module):
    """Four-stage depthwise-separable convolutional visual encoder."""

    def __init__(self, cfg: CPUCompressorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.naive_flat = cfg.arch == "naive_mse_ae"

        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        self.stage2 = nn.Sequential(DWConvBlock(32, 64, stride=2), DWConvBlock(64, 64, stride=1))
        self.stage3_fine = nn.Sequential(DWConvBlock(64, 128, stride=2), DWConvBlock(128, 128, stride=1))
        self.stage4_coarse = nn.Sequential(DWConvBlock(128, 192, stride=2), DWConvBlock(192, 192, stride=1))

        if self.naive_flat:
            self.flat_proj: nn.Module | None = nn.Sequential(
                nn.Linear(192, cfg.flat_dim),
                nn.LayerNorm(cfg.flat_dim),
            )
            self.bottleneck: nn.Module | None = None
        else:
            self.flat_proj = None
            self.bottleneck = AttendedKeypointBottleneck(
                fine_ch=128,
                coarse_ch=192,
                num_kp=cfg.num_kp,
                num_tokens=cfg.num_tokens,
                token_dim=cfg.token_dim,
                global_dim=cfg.global_dim,
            )

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward_features(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (img - self.img_mean) / self.img_std
        h1 = self.stem(x)
        h2 = self.stage2(h1)
        f_fine = self.stage3_fine(h2)
        f_coarse = self.stage4_coarse(f_fine)
        return f_fine, f_coarse

    def forward(self, img: torch.Tensor) -> LatentPacket:
        f_fine, f_coarse = self.forward_features(img)
        if self.naive_flat:
            assert self.flat_proj is not None
            flat = self.flat_proj(f_coarse.mean(dim=(-2, -1)))
            pkt = LatentPacket.from_flat(flat, self.cfg)
            return LatentPacket(kp_xy=torch.tanh(pkt.kp_xy), feat_tokens=pkt.feat_tokens, global_vec=pkt.global_vec)
        assert self.bottleneck is not None
        return self.bottleneck(f_fine, f_coarse)


class RepDWCPUEncoder(nn.Module):
    """CoordConv encoder with structurally reparameterized depthwise blocks and 2-scale FPN."""

    def __init__(self, cfg: CPUCompressorConfig, *, deploy: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.deploy = deploy or cfg.reparam_fused
        self.naive_flat = False

        self.stem = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            RepDWBlock(32, 64, stride=2, deploy=self.deploy),
            RepDWBlock(64, 64, stride=1, deploy=self.deploy),
        )
        self.stage3_fine = nn.Sequential(
            RepDWBlock(64, 128, stride=2, deploy=self.deploy),
            RepDWBlock(128, 128, stride=1, deploy=self.deploy),
        )
        self.stage4_coarse = nn.Sequential(
            RepDWBlock(128, 192, stride=2, deploy=self.deploy),
            RepDWBlock(192, 192, stride=1, deploy=self.deploy),
        )
        self.fpn_lat = nn.Sequential(nn.Conv2d(192, 128, kernel_size=1, bias=False), nn.GroupNorm(8, 128))
        self.bottleneck = AttendedKeypointBottleneck(
            fine_ch=128,
            coarse_ch=192,
            num_kp=cfg.num_kp,
            num_tokens=cfg.num_tokens,
            token_dim=cfg.token_dim,
            global_dim=cfg.global_dim,
        )
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self._coord_cache: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}

    def _get_coords(self, b: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (h, w, str(device), dtype)
        grid = self._coord_cache.get(key)
        if grid is None:
            ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
            xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            grid = torch.stack([gx, gy], dim=0).unsqueeze(0).contiguous()
            self._coord_cache[key] = grid
        return grid.expand(b, -1, -1, -1)

    def fuse_reparam(self) -> RepDWCPUEncoder:
        for m in self.modules():
            if isinstance(m, RepDWBlock):
                m.fuse_reparam()
        self.deploy = True
        self.cfg.reparam_fused = True
        return self

    def forward_features(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (img - self.img_mean) / self.img_std
        b, _, h, w = x.shape
        x_in = torch.cat([x, self._get_coords(b, h, w, x.device, x.dtype)], dim=1)
        h1 = self.stem(x_in)
        h2 = self.stage2(h1)
        f_fine_raw = self.stage3_fine(h2)
        f_coarse = self.stage4_coarse(f_fine_raw)
        up = F.interpolate(self.fpn_lat(f_coarse), size=f_fine_raw.shape[-2:], mode="bilinear", align_corners=False)
        return f_fine_raw + up, f_coarse

    def forward(self, img: torch.Tensor) -> LatentPacket:
        f_fine, f_coarse = self.forward_features(img)
        return self.bottleneck(f_fine, f_coarse)


class PRISMRepDWCPUEncoder(nn.Module):
    """Three-scale FPN RepDW encoder with static CoordConv buffer and spread readout."""

    def __init__(self, cfg: CPUCompressorConfig, *, deploy: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.deploy = deploy or cfg.reparam_fused
        self.naive_flat = False

        self.stem = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        self.stage2_hi = nn.Sequential(
            RepDWBlock(32, 64, stride=2, deploy=self.deploy),
            RepDWBlock(64, 64, stride=1, deploy=self.deploy),
        )
        self.stage3_fine = nn.Sequential(
            RepDWBlock(64, 128, stride=2, deploy=self.deploy),
            RepDWBlock(128, 128, stride=1, deploy=self.deploy),
        )
        self.stage4_coarse = nn.Sequential(
            RepDWBlock(128, 192, stride=2, deploy=self.deploy),
            RepDWBlock(192, 192, stride=1, deploy=self.deploy),
        )
        self.fpn_c2f = nn.Sequential(nn.Conv2d(192, 128, kernel_size=1, bias=False), nn.GroupNorm(8, 128))
        self.fpn_f2h = nn.Sequential(nn.Conv2d(128, 64, kernel_size=1, bias=False), nn.GroupNorm(8, 64))
        self.bottleneck = PRISMKeypointBottleneck(
            hi_ch=64,
            fine_ch=128,
            coarse_ch=192,
            num_kp=cfg.num_kp,
            num_tokens=cfg.num_tokens,
            token_dim=cfg.token_dim,
            global_dim=cfg.global_dim,
        )
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        ih, iw = cfg.image_size
        ys = torch.linspace(-1.0, 1.0, ih, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, iw, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("static_coords", torch.stack([gx, gy], dim=0).unsqueeze(0).contiguous())

    def fuse_reparam(self) -> PRISMRepDWCPUEncoder:
        for m in self.modules():
            if isinstance(m, RepDWBlock):
                m.fuse_reparam()
        self.deploy = True
        self.cfg.reparam_fused = True
        return self

    def _coords_for(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        if self.static_coords.shape[-2:] == (h, w):
            return self.static_coords.to(dtype=x.dtype).expand(b, -1, -1, -1)
        return F.interpolate(
            self.static_coords.to(dtype=x.dtype), size=(h, w), mode="bilinear", align_corners=True
        ).expand(b, -1, -1, -1)

    def forward_pyramid(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = (img - self.img_mean) / self.img_std
        h1 = self.stem(torch.cat([x, self._coords_for(x)], dim=1))
        f_hi_raw = self.stage2_hi(h1)
        f_fine_raw = self.stage3_fine(f_hi_raw)
        f_coarse = self.stage4_coarse(f_fine_raw)
        f_fine = f_fine_raw + F.interpolate(
            self.fpn_c2f(f_coarse), size=f_fine_raw.shape[-2:], mode="bilinear", align_corners=False
        )
        f_hi = f_hi_raw + F.interpolate(
            self.fpn_f2h(f_fine), size=f_hi_raw.shape[-2:], mode="bilinear", align_corners=False
        )
        return f_hi, f_fine, f_coarse

    def forward_features(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, f_fine, f_coarse = self.forward_pyramid(img)
        return f_fine, f_coarse

    def forward(self, img: torch.Tensor) -> LatentPacket:
        f_hi, f_fine, f_coarse = self.forward_pyramid(img)
        return self.bottleneck(f_hi, f_fine, f_coarse)


class OmniRepDWCPUEncoder(nn.Module):
    """Resolution-adaptive PANet-RepDW encoder with static CoordConv and spread readout.

    Uses top-down (stride-16 -> stride-8) and bottom-up (stride-4 -> stride-8) fusion.
    Selects a 2-scale spread bottleneck on compact frames (min(H, W) <= 160) and a 3-scale
    PRISM bottleneck on high-resolution frames (min(H, W) > 160).
    """

    def __init__(self, cfg: CPUCompressorConfig, *, deploy: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.deploy = deploy or cfg.reparam_fused
        self.naive_flat = False
        self.use_hires_kp = min(cfg.image_size) > 160

        self.stem = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        self.stage2_hi = nn.Sequential(
            RepDWBlock(32, 64, stride=2, deploy=self.deploy),
            RepDWBlock(64, 64, stride=1, deploy=self.deploy),
        )
        self.stage3_fine = nn.Sequential(
            RepDWBlock(64, 128, stride=2, deploy=self.deploy),
            RepDWBlock(128, 128, stride=1, deploy=self.deploy),
        )
        self.stage4_coarse = nn.Sequential(
            RepDWBlock(128, 192, stride=2, deploy=self.deploy),
            RepDWBlock(192, 192, stride=1, deploy=self.deploy),
        )
        self.fpn_c2f = nn.Sequential(nn.Conv2d(192, 128, kernel_size=1, bias=False), nn.GroupNorm(8, 128))
        self.pan_h2f = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, groups=64, bias=False),
            nn.Conv2d(64, 128, kernel_size=1, bias=False),
            nn.GroupNorm(8, 128),
        )
        if self.use_hires_kp:
            self.fpn_f2h: nn.Module | None = nn.Sequential(
                nn.Conv2d(128, 64, kernel_size=1, bias=False), nn.GroupNorm(8, 64)
            )
            self.bottleneck: nn.Module = PRISMKeypointBottleneck(
                hi_ch=64,
                fine_ch=128,
                coarse_ch=192,
                num_kp=cfg.num_kp,
                num_tokens=cfg.num_tokens,
                token_dim=cfg.token_dim,
                global_dim=cfg.global_dim,
            )
        else:
            self.fpn_f2h = None
            self.bottleneck = OmniSpreadKeypointBottleneck(
                fine_ch=128,
                coarse_ch=192,
                num_kp=cfg.num_kp,
                num_tokens=cfg.num_tokens,
                token_dim=cfg.token_dim,
                global_dim=cfg.global_dim,
            )

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        ih, iw = cfg.image_size
        ys = torch.linspace(-1.0, 1.0, ih, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, iw, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("static_coords", torch.stack([gx, gy], dim=0).unsqueeze(0).contiguous())

    def fuse_reparam(self) -> OmniRepDWCPUEncoder:
        for m in self.modules():
            if isinstance(m, RepDWBlock):
                m.fuse_reparam()
        self.deploy = True
        self.cfg.reparam_fused = True
        return self

    def _coords_for(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        if self.static_coords.shape[-2:] == (h, w):
            return self.static_coords.to(dtype=x.dtype).expand(b, -1, -1, -1)
        return F.interpolate(
            self.static_coords.to(dtype=x.dtype), size=(h, w), mode="bilinear", align_corners=True
        ).expand(b, -1, -1, -1)

    def forward_pyramid(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = (img - self.img_mean) / self.img_std
        h1 = self.stem(torch.cat([x, self._coords_for(x)], dim=1))
        f_hi_raw = self.stage2_hi(h1)
        f_fine_raw = self.stage3_fine(f_hi_raw)
        f_coarse = self.stage4_coarse(f_fine_raw)
        f_fine = (
            f_fine_raw
            + F.interpolate(self.fpn_c2f(f_coarse), size=f_fine_raw.shape[-2:], mode="bilinear", align_corners=False)
            + self.pan_h2f(f_hi_raw)
        )
        if self.fpn_f2h is not None:
            f_hi = f_hi_raw + F.interpolate(
                self.fpn_f2h(f_fine), size=f_hi_raw.shape[-2:], mode="bilinear", align_corners=False
            )
        else:
            f_hi = f_hi_raw
        return f_hi, f_fine, f_coarse

    def forward_features(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, f_fine, f_coarse = self.forward_pyramid(img)
        return f_fine, f_coarse

    def forward(self, img: torch.Tensor) -> LatentPacket:
        f_hi, f_fine, f_coarse = self.forward_pyramid(img)
        if self.use_hires_kp:
            return self.bottleneck(f_hi, f_fine, f_coarse)
        return self.bottleneck(f_fine, f_coarse)


class AsymmetricPixelDecoder(nn.Module):
    """Training-only convolutional decoder discarded prior to deployment."""

    def __init__(self, flat_dim: int, out_hw: tuple[int, int] = (64, 64)) -> None:
        super().__init__()
        self.out_hw = out_hw
        self.seed_h, self.seed_w = 8, 8
        self.fc = nn.Sequential(
            nn.Linear(flat_dim, 256 * self.seed_h * self.seed_w),
            nn.SiLU(inplace=True),
        )
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.GroupNorm(16, 128),
            nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, flat_z: torch.Tensor) -> torch.Tensor:
        h = self.fc(flat_z).reshape(flat_z.shape[0], 256, self.seed_h, self.seed_w)
        out = self.net(h)
        if out.shape[-2:] != self.out_hw:
            out = F.interpolate(out, size=self.out_hw, mode="bilinear", align_corners=False)
        return out


class AsymmetricCompressorModel(nn.Module):
    """Stage-A asymmetric training wrapper combining encoder, auxiliary decoder, dynamics, and KD."""

    def __init__(self, cfg: CPUCompressorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.arch == "coflow_zip_v4":
            self.encoder: nn.Module = OmniRepDWCPUEncoder(cfg)
        elif cfg.arch == "coflow_zip_v3":
            self.encoder = PRISMRepDWCPUEncoder(cfg)
        elif cfg.arch == "coflow_zip_v2":
            self.encoder = RepDWCPUEncoder(cfg)
        else:
            self.encoder = DWConvCPUEncoder(cfg)

        flat_d = cfg.flat_dim
        use_dec = (cfg.w_rec_l1 > 0.0) or (cfg.w_rec_mse > 0.0) or (cfg.w_sobel_edge > 0.0)
        self.decoder = AsymmetricPixelDecoder(flat_d, out_hw=cfg.dec_hw) if use_dec else None
        self.sobel_loss = SobelEdgeLoss() if cfg.w_sobel_edge > 0.0 else None

        self.inv_dyn = (
            nn.Sequential(
                nn.Linear(flat_d * 2 + cfg.state_dim, 512),
                nn.LayerNorm(512),
                nn.SiLU(),
                nn.Linear(512, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Linear(256, cfg.inv_dyn_horizon * cfg.action_dim),
            )
            if cfg.w_inv_dyn > 0.0
            else None
        )
        self.fwd_dyn = (
            nn.Sequential(
                nn.Linear(flat_d + cfg.state_dim + cfg.action_dim, 512),
                nn.LayerNorm(512),
                nn.SiLU(),
                nn.Linear(512, flat_d),
            )
            if cfg.w_fwd_dyn > 0.0
            else None
        )

        if cfg.w_kd_r18 > 0.0:
            backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
            self.teacher_l2: nn.Module | None = nn.Sequential(
                backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool, backbone.layer1, backbone.layer2
            ).eval()
            self.teacher_l3: nn.Module | None = backbone.layer3.eval()
            for p in list(self.teacher_l2.parameters()) + list(self.teacher_l3.parameters()):
                p.requires_grad_(False)
            self.kd_proj_fine: nn.Module | None = nn.Conv2d(128, 128, 1)
            self.kd_proj_coarse: nn.Module | None = nn.Conv2d(192, 256, 1)
        else:
            self.teacher_l2 = None
            self.teacher_l3 = None
            self.kd_proj_fine = None
            self.kd_proj_coarse = None

    def compute_stage_a_loss(
        self,
        img_t: torch.Tensor,
        img_next: torch.Tensor,
        state_t: torch.Tensor,
        act_seq: torch.Tensor,
        *,
        return_latent: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]] | tuple[torch.Tensor, dict[str, float], torch.Tensor]:
        if isinstance(self.encoder, PRISMRepDWCPUEncoder):
            f_hi_t, f_fine_t, f_coarse_t = self.encoder.forward_pyramid(img_t)
            pkt_t = self.encoder.bottleneck(f_hi_t, f_fine_t, f_coarse_t)
        elif isinstance(self.encoder, OmniRepDWCPUEncoder):
            f_hi_t, f_fine_t, f_coarse_t = self.encoder.forward_pyramid(img_t)
            pkt_t = (
                self.encoder.bottleneck(f_hi_t, f_fine_t, f_coarse_t)
                if self.encoder.use_hires_kp
                else self.encoder.bottleneck(f_fine_t, f_coarse_t)
            )
        else:
            f_fine_t, f_coarse_t = self.encoder.forward_features(img_t)
            if self.encoder.naive_flat:
                assert self.encoder.flat_proj is not None
                flat_raw = self.encoder.flat_proj(f_coarse_t.mean(dim=(-2, -1)))
                pkt_t = LatentPacket.from_flat(flat_raw, self.cfg)
                pkt_t = LatentPacket(
                    kp_xy=torch.tanh(pkt_t.kp_xy), feat_tokens=pkt_t.feat_tokens, global_vec=pkt_t.global_vec
                )
            else:
                assert self.encoder.bottleneck is not None
                pkt_t = self.encoder.bottleneck(f_fine_t, f_coarse_t)

        z_t = pkt_t.to_flat()
        total = torch.tensor(0.0, device=img_t.device)
        stats: dict[str, float] = {}

        if self.decoder is not None:
            rec = self.decoder(z_t)
            targ = (
                F.interpolate(img_t, size=self.cfg.dec_hw, mode="area")
                if img_t.shape[-2:] != self.cfg.dec_hw
                else img_t
            )
            if self.cfg.w_rec_l1 > 0.0:
                l1 = F.l1_loss(rec, targ)
                total = total + self.cfg.w_rec_l1 * l1
                stats["rec_l1"] = float(l1.item())
            if self.cfg.w_rec_mse > 0.0:
                mse = F.mse_loss(rec, targ)
                total = total + self.cfg.w_rec_mse * mse
                stats["rec_mse"] = float(mse.item())
            if self.sobel_loss is not None and self.cfg.w_sobel_edge > 0.0:
                ed = self.sobel_loss(rec, targ)
                total = total + self.cfg.w_sobel_edge * ed
                stats["sobel"] = float(ed.item())

        if self.inv_dyn is not None or self.fwd_dyn is not None:
            z_n = self.encoder(img_next).to_flat()
            if self.inv_dyn is not None:
                pred_a = self.inv_dyn(torch.cat([z_t, z_n, state_t], dim=-1))
                l_id = F.mse_loss(pred_a, act_seq.reshape(img_t.shape[0], -1))
                total = total + self.cfg.w_inv_dyn * l_id
                stats["inv_dyn"] = float(l_id.item())
            if self.fwd_dyn is not None:
                pred_zn = z_t + self.fwd_dyn(torch.cat([z_t, state_t, act_seq[:, 0]], dim=-1))
                l_fd = F.mse_loss(pred_zn, z_n.detach())
                total = total + self.cfg.w_fwd_dyn * l_fd
                stats["fwd_dyn"] = float(l_fd.item())

        if self.teacher_l2 is not None and self.teacher_l3 is not None and self.cfg.w_kd_r18 > 0.0:
            with torch.no_grad():
                xn = (img_t - self.encoder.img_mean) / self.encoder.img_std
                t_f2 = self.teacher_l2(xn)
                t_f3 = self.teacher_l3(t_f2)
            assert self.kd_proj_fine is not None and self.kd_proj_coarse is not None
            s_f2 = self.kd_proj_fine(f_fine_t)
            s_f3 = self.kd_proj_coarse(f_coarse_t)
            if s_f2.shape[-2:] != t_f2.shape[-2:]:
                s_f2 = F.interpolate(s_f2, size=t_f2.shape[-2:], mode="bilinear", align_corners=False)
            if s_f3.shape[-2:] != t_f3.shape[-2:]:
                s_f3 = F.interpolate(s_f3, size=t_f3.shape[-2:], mode="bilinear", align_corners=False)
            l_kd = (1.0 - F.cosine_similarity(s_f2, t_f2, dim=1)).mean() + (
                1.0 - F.cosine_similarity(s_f3, t_f3, dim=1)
            ).mean()
            total = total + self.cfg.w_kd_r18 * l_kd
            stats["kd_r18"] = float(l_kd.item())

        stats["loss"] = float(total.item())
        if return_latent:
            return total, stats, z_t
        return total, stats

    def export_cpu_encoder(self, precision: str = "fp32") -> DeployedCPUEncoder:
        """Discard auxiliary training heads and fuse reparameterized blocks for CPU deployment."""
        from reflex_flow.coflow.compressors.deployed import DeployedCPUEncoder

        enc_copy = copy.deepcopy(self.encoder).to("cpu").eval()
        out_cfg = copy.deepcopy(self.cfg)
        if isinstance(enc_copy, (RepDWCPUEncoder, PRISMRepDWCPUEncoder, OmniRepDWCPUEncoder)):
            enc_copy.fuse_reparam()
            out_cfg.reparam_fused = True
        for p in enc_copy.parameters():
            p.requires_grad_(False)
        enc_copy = enc_copy.to(memory_format=torch.channels_last)
        return DeployedCPUEncoder(enc_copy, out_cfg, precision=precision)
