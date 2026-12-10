"""End-to-end joint Stage-AB trainer for CPU visual compressors and latent flow policies."""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_intel.coflow.codecs.wire import ste_quantize_wire
from robot_intel.coflow.compressors.augmentation import apply_temporal_drq_augmentation
from robot_intel.coflow.compressors.data import encode_dataset_with_cpu_compressor, load_image_dataset
from robot_intel.coflow.compressors.deployed import DeployedCPUEncoder
from robot_intel.coflow.compressors.learned import (
    DWConvCPUEncoder,
    OmniRepDWCPUEncoder,
    PRISMRepDWCPUEncoder,
    RepDWCPUEncoder,
)
from robot_intel.coflow.core.interfaces import PolicyTrainer
from robot_intel.coflow.core.types import (
    CompressedLatentDataset,
    CompressorAugConfig,
    CPUCompressorConfig,
)
from robot_intel.coflow.policies.latent_flow import LatentCoFlowConfig, LatentCoFlowPolicy
from robot_intel.coflow.trainers.distillation import train_latent_coflow_reflow, train_latent_meanflow


class JointCoFlowZipTrainer(PolicyTrainer):
    """Jointly trains a CPU visual encoder and GPU latent rectified-flow policy with QAT-STE."""

    def __init__(
        self,
        comp_cfg: CPUCompressorConfig,
        model_cfg: LatentCoFlowConfig,
        output_dir: str | Path,
        *,
        repo_id: str,
        image_key: str = "observation.image",
        resize_hw: tuple[int, int] | None = None,
        init_cpu_encoder: DeployedCPUEncoder | None = None,
        init_policy: LatentCoFlowPolicy | None = None,
        seed: int = 42,
        steps: int = 12_000,
        batch_size: int = 64,
        lr_encoder: float = 1.5e-4,
        lr_policy: float = 3e-4,
        weight_decay: float = 1e-4,
        ema_decay: float = 0.996,
        drop_n_last_frames: int = 0,
        use_bf16: bool = True,
        aug: CompressorAugConfig | None = None,
        qat_ste: bool = True,
        reflow_steps: int = 0,
        reflow_anchor_weight: float = 0.25,
        meanflow_steps: int = 0,
        grad_accum: int = 1,
        obs_repeat_prob: float = 0.0,
        kd_r18_weight: float = 0.0,
        device: str = "cuda",
        log_freq: int = 2000,
    ) -> None:
        self.comp_cfg = comp_cfg
        self.model_cfg = model_cfg
        self.output_dir = Path(output_dir)
        self.repo_id = repo_id
        self.image_key = image_key
        self.resize_hw = resize_hw
        self.init_cpu_encoder = init_cpu_encoder
        self.init_policy = init_policy
        self.seed = seed
        self.steps = steps
        self.batch_size = batch_size
        self.lr_encoder = lr_encoder
        self.lr_policy = lr_policy
        self.weight_decay = weight_decay
        self.ema_decay = ema_decay
        self.drop_n_last_frames = drop_n_last_frames
        self.use_bf16 = use_bf16
        self.aug = aug or CompressorAugConfig()
        self.qat_ste = qat_ste
        self.reflow_steps = reflow_steps
        self.reflow_anchor_weight = reflow_anchor_weight
        self.meanflow_steps = meanflow_steps
        self.grad_accum = max(1, int(grad_accum))
        self.obs_repeat_prob = obs_repeat_prob
        self.kd_r18_weight = kd_r18_weight
        self.device = device
        self.log_freq = log_freq

    def _build_encoder(self, dev: torch.device) -> nn.Module:
        init_is_fused = bool(
            self.init_cpu_encoder is not None and getattr(self.init_cpu_encoder.encoder, "deploy", False)
        )
        if self.comp_cfg.arch == "coflow_zip_v4":
            encoder: nn.Module = OmniRepDWCPUEncoder(self.comp_cfg, deploy=init_is_fused).to(dev)
        elif self.comp_cfg.arch == "coflow_zip_v3":
            encoder = PRISMRepDWCPUEncoder(self.comp_cfg, deploy=init_is_fused).to(dev)
        elif self.comp_cfg.arch == "coflow_zip_v2":
            encoder = RepDWCPUEncoder(self.comp_cfg, deploy=init_is_fused).to(dev)
        else:
            encoder = DWConvCPUEncoder(self.comp_cfg).to(dev)
        if self.init_cpu_encoder is not None and type(self.init_cpu_encoder.encoder) is type(encoder):
            encoder.load_state_dict(self.init_cpu_encoder.encoder.state_dict(), strict=True)
        for p in encoder.parameters():
            p.requires_grad_(True)
        return encoder

    def fit(self) -> tuple[DeployedCPUEncoder, LatentCoFlowPolicy, dict[str, Any]]:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        dev = torch.device(self.device if torch.cuda.is_available() else "cpu")
        ds = load_image_dataset(self.repo_id, self.image_key, resize_hw=self.resize_hw)
        encoder = self._build_encoder(dev)

        kd_teacher_l2: nn.Module | None = None
        kd_teacher_l3: nn.Module | None = None
        kd_proj_fine: nn.Module | None = None
        kd_proj_coarse: nn.Module | None = None
        kd_extra_params: list[nn.Parameter] = []
        if self.kd_r18_weight > 0.0:
            import torchvision.models as tv_models

            backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
            kd_teacher_l2 = nn.Sequential(
                backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool, backbone.layer1, backbone.layer2
            ).to(dev).eval()
            kd_teacher_l3 = backbone.layer3.to(dev).eval()
            for p in list(kd_teacher_l2.parameters()) + list(kd_teacher_l3.parameters()):
                p.requires_grad_(False)
            kd_proj_fine = nn.Conv2d(128, 128, 1).to(dev)
            kd_proj_coarse = nn.Conv2d(192, 256, 1).to(dev)
            kd_extra_params = list(kd_proj_fine.parameters()) + list(kd_proj_coarse.parameters())

        policy = (
            copy.deepcopy(self.init_policy).to(dev)
            if self.init_policy is not None
            else LatentCoFlowPolicy(self.model_cfg).to(dev)
        )
        for p in policy.parameters():
            p.requires_grad_(True)

        if self.init_policy is None:
            if self.model_cfg.use_identity_latent_norm:
                tok_mean = torch.zeros(self.comp_cfg.token_dim, dtype=torch.float32)
                tok_std = torch.ones(self.comp_cfg.token_dim, dtype=torch.float32)
                glob_mean = torch.zeros(self.comp_cfg.global_dim, dtype=torch.float32)
                glob_std = torch.ones(self.comp_cfg.global_dim, dtype=torch.float32)
            else:
                sample_idx = np.linspace(0, len(ds.states) - 1, num=min(512, len(ds.states)), dtype=np.int64)
                with torch.no_grad():
                    pkt_s = encoder(ds.get_images(sample_idx).to(dev, dtype=torch.float32) / 255.0)
                    tok_s = pkt_s.feat_tokens.reshape(-1, self.comp_cfg.token_dim).cpu()
                    glob_s = pkt_s.global_vec.cpu()
                tok_mean, tok_std = tok_s.mean(dim=0), tok_s.std(dim=0)
                glob_mean, glob_std = glob_s.mean(dim=0), glob_s.std(dim=0)
            policy.set_norm_stats(
                state_min=ds.states.min(dim=0).values,
                state_max=ds.states.max(dim=0).values,
                action_min=ds.actions.min(dim=0).values,
                action_max=ds.actions.max(dim=0).values,
                tok_mean=tok_mean,
                tok_std=tok_std,
                glob_mean=glob_mean,
                glob_std=glob_std,
            )

        ema_encoder = copy.deepcopy(encoder).eval()
        ema_policy = copy.deepcopy(policy).eval()
        for p in list(ema_encoder.parameters()) + list(ema_policy.parameters()):
            p.requires_grad_(False)

        drop_k = max(0, int(self.drop_n_last_frames))
        valid_anchors = np.array(
            [idx for ep, st in ds.ep_starts.items() for idx in range(st, max(st + 1, ds.ep_ends[ep] - drop_k))],
            dtype=np.int64,
        )
        obs_off = np.arange(-(self.model_cfg.n_obs_steps - 1), 1, dtype=np.int64)[None, :]
        act_off = np.arange(0, self.model_cfg.horizon, dtype=np.int64)[None, :]

        opt = torch.optim.AdamW(
            [
                {"params": list(encoder.parameters()) + kd_extra_params, "lr": self.lr_encoder},
                {"params": policy.parameters(), "lr": self.lr_policy},
            ],
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )
        warm = min(500, max(1, self.steps // 10))

        def _lr_mult(s: int) -> float:
            if s < warm:
                return float(s + 1) / float(warm)
            prog = float(s - warm) / float(max(1, self.steps - warm))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        rng = np.random.default_rng(self.seed)
        # Keep compact image datasets (e.g. PushT ~708 MB uint8) resident on GPU to eliminate H2D bottleneck
        gpu_images: torch.Tensor | None = None
        if (
            dev.type == "cuda"
            and isinstance(ds.images, torch.Tensor)
            and ds.images.numel() * ds.images.element_size() < 1_200_000_000
        ):
            gpu_images = ds.images.to(dev)
        gpu_states = ds.states.to(dev) if dev.type == "cuda" else ds.states
        gpu_actions = ds.actions.to(dev) if dev.type == "cuda" else ds.actions
        ema_enc_p, cur_enc_p = list(ema_encoder.parameters()), list(encoder.parameters())
        ema_pol_p, cur_pol_p = list(ema_policy.parameters()), list(policy.parameters())
        t0 = time.perf_counter()
        last_stats: dict[str, float] = {}
        ema_loss_track: float | None = None
        skipped_spikes = 0

        encoder.train()
        policy.train()
        for step in range(1, self.steps + 1):
            opt.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            bad_step = False
            stats: dict[str, float] = {}

            for _ in range(self.grad_accum):
                ch = rng.choice(valid_anchors, size=self.batch_size, replace=True)
                ep_ids = ds.episode_indices[ch].numpy()
                starts = np.array([ds.ep_starts[int(e)] for e in ep_ids], dtype=np.int64)[:, None]
                ends = np.array([ds.ep_ends[int(e)] for e in ep_ids], dtype=np.int64)[:, None]
                oi = np.clip(ch[:, None] + obs_off, starts, ends - 1)
                if self.obs_repeat_prob > 0.0 and oi.shape[1] >= 2:
                    rep_mask = rng.random(self.batch_size) < self.obs_repeat_prob
                    if np.any(rep_mask):
                        oi[rep_mask, -1] = oi[rep_mask, -2]
                ai = np.clip(ch[:, None] + act_off, starts, ends - 1)

                b_sz, t_obs = oi.shape
                oi_t = torch.from_numpy(oi)
                ai_t = torch.from_numpy(ai)
                if gpu_images is not None:
                    imgs_flat = gpu_images[oi_t.reshape(-1).to(dev)].to(dtype=torch.float32) / 255.0
                else:
                    imgs_flat = ds.get_images(oi.reshape(-1)).to(dev, dtype=torch.float32, non_blocking=True) / 255.0
                if self.aug.enabled:
                    imgs_seq = apply_temporal_drq_augmentation(
                        imgs_flat.reshape(b_sz, t_obs, *imgs_flat.shape[1:]), self.aug
                    )
                    imgs_flat = imgs_seq.reshape(b_sz * t_obs, *imgs_flat.shape[1:])
                st_b = gpu_states[oi_t.to(dev)] if dev.type == "cuda" else ds.states[oi_t]
                act_b = gpu_actions[ai_t.to(dev)] if dev.type == "cuda" else ds.actions[ai_t]

                with torch.autocast(
                    device_type=dev.type, dtype=torch.bfloat16, enabled=(self.use_bf16 and dev.type == "cuda")
                ):
                    if (
                        kd_teacher_l2 is not None
                        and kd_teacher_l3 is not None
                        and kd_proj_fine is not None
                        and kd_proj_coarse is not None
                    ):
                        if isinstance(encoder, OmniRepDWCPUEncoder):
                            f_hi, f_fine, f_coarse = encoder.forward_pyramid(imgs_flat)
                            pkt = (
                                encoder.bottleneck(f_hi, f_fine, f_coarse)
                                if encoder.use_hires_kp
                                else encoder.bottleneck(f_fine, f_coarse)
                            )
                        elif isinstance(encoder, PRISMRepDWCPUEncoder):
                            f_hi, f_fine, f_coarse = encoder.forward_pyramid(imgs_flat)
                            pkt = encoder.bottleneck(f_hi, f_fine, f_coarse)
                        else:
                            f_fine, f_coarse = encoder.forward_features(imgs_flat)
                            pkt = encoder.bottleneck(f_fine, f_coarse)
                        with torch.no_grad():
                            img_norm = (imgs_flat - encoder.img_mean) / encoder.img_std
                            t_l2 = kd_teacher_l2(img_norm)
                            t_l3 = kd_teacher_l3(t_l2)
                        pf = kd_proj_fine(f_fine)
                        if pf.shape[-2:] != t_l2.shape[-2:]:
                            pf = F.interpolate(pf, size=t_l2.shape[-2:], mode="bilinear", align_corners=False)
                        pc = kd_proj_coarse(f_coarse)
                        if pc.shape[-2:] != t_l3.shape[-2:]:
                            pc = F.interpolate(pc, size=t_l3.shape[-2:], mode="bilinear", align_corners=False)
                        l_kd = 0.5 * (
                            (1.0 - F.cosine_similarity(pf, t_l2, dim=1)).mean()
                            + (1.0 - F.cosine_similarity(pc, t_l3, dim=1)).mean()
                        )
                    else:
                        pkt = encoder(imgs_flat)
                        l_kd = torch.tensor(0.0, device=dev)

                    lat_raw = pkt.to_flat()
                    if self.qat_ste:
                        lat_raw = ste_quantize_wire(lat_raw, self.comp_cfg.latent_dtype)
                    loss, stats = policy.compute_loss(lat_raw.reshape(b_sz, t_obs, -1), st_b, act_b)
                    if self.kd_r18_weight > 0.0:
                        loss = loss + self.kd_r18_weight * l_kd
                    loss_scaled = loss / float(self.grad_accum)

                lv = float(loss.detach())
                if not math.isfinite(lv) or (
                    step > 1500 and ema_loss_track is not None and lv > max(0.5, 12.0 * ema_loss_track)
                ):
                    bad_step = True
                    break
                loss_scaled.backward()
                step_loss_val += lv / float(self.grad_accum)

            if bad_step:
                skipped_spikes += 1
                opt.zero_grad(set_to_none=True)
                if skipped_spikes % 3 == 0:
                    with torch.no_grad():
                        for cp, ep in zip(cur_enc_p, ema_enc_p, strict=True):
                            cp.copy_(ep)
                        for cp, ep in zip(cur_pol_p, ema_pol_p, strict=True):
                            cp.copy_(ep)
                sched.step()
                continue

            gn = float(torch.nn.utils.clip_grad_norm_(cur_enc_p + cur_pol_p + kd_extra_params, 1.0))
            if not math.isfinite(gn):
                skipped_spikes += 1
                opt.zero_grad(set_to_none=True)
                sched.step()
                continue
            opt.step()
            sched.step()
            ema_loss_track = step_loss_val if ema_loss_track is None else (0.98 * ema_loss_track + 0.02 * step_loss_val)

            d_ema = min(self.ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                torch._foreach_lerp_(ema_enc_p, cur_enc_p, 1.0 - d_ema)
                torch._foreach_lerp_(ema_pol_p, cur_pol_p, 1.0 - d_ema)

            last_stats = stats
            if step == 1 or step % self.log_freq == 0 or step == self.steps:
                dt_s = time.perf_counter() - t0
                print(
                    f"  [JointCoFlowZip step {step}/{self.steps} ({step/max(dt_s,1e-3):.0f} st/s)] "
                    f"loss={stats['loss']:.4f} flow={stats['flow_loss']:.4f} vel={stats['vel_loss']:.4f}",
                    flush=True,
                )

        wall = time.perf_counter() - t0
        peak_gb = float(torch.cuda.max_memory_allocated() / 1e9) if dev.type == "cuda" else 0.0

        self.output_dir.mkdir(parents=True, exist_ok=True)
        enc_cpu = copy.deepcopy(ema_encoder).to("cpu").eval()
        export_cfg = copy.deepcopy(self.comp_cfg)
        if isinstance(enc_cpu, (RepDWCPUEncoder, PRISMRepDWCPUEncoder, OmniRepDWCPUEncoder)):
            enc_cpu.fuse_reparam()
            export_cfg.reparam_fused = True
        enc_cpu = enc_cpu.to(memory_format=torch.channels_last)
        deployed = DeployedCPUEncoder(enc_cpu, export_cfg, precision=export_cfg.cpu_precision)
        deployed.save_pretrained(self.output_dir / "cpu_encoder")
        ema_policy.save_pretrained(self.output_dir / "ema_checkpoint")

        reflow_meta: dict[str, Any] | None = None
        meanflow_meta: dict[str, Any] | None = None
        lds_shared: CompressedLatentDataset | None = None
        if self.reflow_steps > 0 or self.meanflow_steps > 0:
            lds_shared = encode_dataset_with_cpu_compressor(
                deployed,
                repo_id=self.repo_id,
                image_key=self.image_key,
                resize_hw=self.resize_hw,
                batch_size=max(32, self.batch_size),
                encode_on_gpu_if_avail=True,
            )
        if self.reflow_steps > 0 and lds_shared is not None:
            _, reflow_meta = train_latent_coflow_reflow(
                ema_policy,
                lds_shared,
                self.output_dir / "reflow_2r",
                seed=self.seed,
                steps=self.reflow_steps,
                batch_size=128,
                lr=1.5e-4,
                teacher_ode_steps=4,
                real_anchor_weight=self.reflow_anchor_weight,
                drop_n_last_frames=self.drop_n_last_frames,
                device=self.device,
            )
        if self.meanflow_steps > 0 and lds_shared is not None:
            _, meanflow_meta = train_latent_meanflow(
                ema_policy,
                lds_shared,
                self.output_dir / "meanflow_ex",
                seed=self.seed,
                steps=self.meanflow_steps,
                batch_size=128,
                lr=1.5e-4,
                teacher_ode_steps=4,
                dir_align_weight=0.15,
                vel_weight=0.25,
                drop_n_last_frames=self.drop_n_last_frames,
                use_bf16=False,
                device=self.device,
            )

        meta = {
            "stage": f"stage_ab_joint_{self.comp_cfg.arch}",
            "arch": self.comp_cfg.arch,
            "reparam_fused": bool(export_cfg.reparam_fused),
            "qat_ste": bool(self.qat_ste),
            "cpu_encoder_params": sum(p.numel() for p in deployed.encoder.parameters()),
            "gpu_policy_params": sum(p.numel() for p in ema_policy.parameters()),
            "vision_params_on_gpu_at_inference": 0,
            "train_wall_seconds": round(wall, 2),
            "peak_train_mem_gb": round(peak_gb, 4),
            "final_loss": round(last_stats.get("loss", 0.0), 6),
            "steps": self.steps,
            "skipped_spikes": skipped_spikes,
            "reflow_meta": reflow_meta,
            "meanflow_meta": meanflow_meta,
        }
        (self.output_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return deployed, ema_policy, meta


def train_joint_coflow_zip(
    comp_cfg: CPUCompressorConfig,
    model_cfg: LatentCoFlowConfig,
    output_dir: str | Path,
    **kwargs: Any,
) -> tuple[DeployedCPUEncoder, LatentCoFlowPolicy, dict[str, Any]]:
    """Functional entry point delegating to `JointCoFlowZipTrainer`."""
    return JointCoFlowZipTrainer(comp_cfg, model_cfg, output_dir, **kwargs).fit()
