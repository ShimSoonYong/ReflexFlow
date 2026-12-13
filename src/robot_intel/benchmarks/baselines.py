"""Unified head-to-head baseline policies (VQ-BeT, Bare-GPU DiT-Policy, Diffusion, ACT) across suites."""

from __future__ import annotations

import gc
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from robot_intel.benchmarks.metaworld_suite import (
    evaluate_policy_on_metaworld_mt10,
    load_or_collect_metaworld_mt10,
)
from robot_intel.coflow.compressors.data import load_image_dataset
from robot_intel.coflow.policies.dense_flow_dit import DenseAdaLNFlowBlock, RMSNorm, _build_1d_rope
from robot_intel.coflow.runtimes.dense_eval import _extract_obs, _make_env
from robot_intel.env_paths import configure_local_env, project_root
from robot_intel.provenance import capture_provenance


def _make_gn_resnet18(pretrained: bool = True) -> nn.Module:
    weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    r18 = tv_models.resnet18(weights=weights)

    def _replace_bn(m: nn.Module) -> None:
        for name, child in list(m.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                g = 32 if child.num_features % 32 == 0 else 8
                setattr(m, name, nn.GroupNorm(g, child.num_features))
            else:
                _replace_bn(child)

    _replace_bn(r18)
    return nn.Sequential(r18.conv1, r18.bn1, r18.relu, r18.maxpool, r18.layer1, r18.layer2, r18.layer3, r18.layer4)


class ResidualVQ(nn.Module):
    """2-level Residual Vector Quantizer for VQ-BeT action chunk discretization."""

    def __init__(self, dim: int, n_codes: int = 16, n_levels: int = 2) -> None:
        super().__init__()
        self.n_codes = n_codes
        self.n_levels = n_levels
        self.codebooks = nn.ParameterList([nn.Parameter(torch.randn(n_codes, dim) * 0.1) for _ in range(n_levels)])

    def quantize(self, z: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        residual = z
        quantized = torch.zeros_like(z)
        indices: list[torch.Tensor] = []
        vq_loss = torch.tensor(0.0, device=z.device, dtype=z.dtype)
        for cb in self.codebooks:
            dists = torch.cdist(residual.float(), cb.float())
            idx = dists.argmin(dim=-1)
            q = F.embedding(idx, cb)
            vq_loss = vq_loss + F.mse_loss(q, residual.detach()) + 0.25 * F.mse_loss(residual, q.detach())
            quantized = quantized + (q - residual).detach() + residual
            residual = residual - q.detach()
            indices.append(idx)
        return quantized, indices, vq_loss

    def decode_indices(self, idx_list: list[torch.Tensor]) -> torch.Tensor:
        out = torch.zeros((idx_list[0].shape[0], self.codebooks[0].shape[1]), device=idx_list[0].device)
        for cb, idx in zip(self.codebooks, idx_list, strict=True):
            out = out + F.embedding(idx, cb)
        return out


class VQBeTBaselinePolicy(nn.Module):
    """Vector-Quantized Behavior Transformer (VQ-BeT) baseline with GPU ResNet-18 vision."""

    def __init__(self, state_dim: int, action_dim: int, horizon: int, *, d_model: int = 256, n_codes: int = 16) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.horizon = horizon
        self.n_codes = n_codes
        self.vision = _make_gn_resnet18(pretrained=True)
        self.vis_proj = nn.Linear(512, d_model)
        self.state_proj = nn.Linear(state_dim, d_model)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Action chunk RVQ autoencoder + GPT transformer predicting code logits & continuous residual offset
        flat_a = horizon * action_dim
        self.act_enc = nn.Sequential(nn.Linear(flat_a, d_model), nn.SiLU(), nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
        self.rvq = ResidualVQ(d_model, n_codes=n_codes, n_levels=2)
        self.act_dec = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, flat_a))

        self.vis_pos = nn.Parameter(torch.randn(1, 32, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, dim_feedforward=d_model * 4, batch_first=True, norm_first=True)
        self.gpt = nn.TransformerEncoder(enc_layer, num_layers=6)
        self.code_heads = nn.ModuleList([nn.Linear(d_model, n_codes) for _ in range(2)])
        self.offset_head = nn.Linear(d_model, flat_a)
        self._rvq_frozen = False

        self.register_buffer("s_min", torch.zeros(state_dim))
        self.register_buffer("s_max", torch.ones(state_dim))
        self.register_buffer("a_min", torch.zeros(action_dim))
        self.register_buffer("a_max", torch.ones(action_dim))

    def freeze_rvq(self) -> None:
        self._rvq_frozen = True
        for mod in (self.act_enc, self.rvq, self.act_dec):
            for p in mod.parameters():
                p.requires_grad_(False)

    def _encode_ctx(self, imgs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        b, t = imgs.shape[:2]
        x = (imgs.reshape(b * t, *imgs.shape[2:]) - self.img_mean) / self.img_std
        fmap = F.adaptive_avg_pool2d(self.vision(x), (4, 4)).flatten(2).transpose(1, 2)  # (B*T, 16, 512)
        v_tok = self.vis_proj(fmap).reshape(b, t * 16, -1) + self.vis_pos[:, : t * 16]
        sn = 2.0 * (states - self.s_min) / (self.s_max - self.s_min).clamp(min=1e-6) - 1.0
        s_tok = self.state_proj(sn)
        toks = torch.cat([v_tok, s_tok], dim=1)
        return self.gpt(toks)[:, -1]

    def compute_loss(self, imgs: torch.Tensor, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        an = 2.0 * (actions - self.a_min) / (self.a_max - self.a_min).clamp(min=1e-6) - 1.0
        flat_a = an.reshape(actions.shape[0], -1)
        if not self._rvq_frozen:
            z = self.act_enc(flat_a)
            zq, idxs, vq_loss = self.rvq.quantize(z)
            rec = self.act_dec(zq)
            ae_loss = F.mse_loss(rec, flat_a) + 0.5 * vq_loss
        else:
            with torch.no_grad():
                z = self.act_enc(flat_a)
                zq, idxs, _ = self.rvq.quantize(z)
                rec = self.act_dec(zq)
            ae_loss = torch.tensor(0.0, device=actions.device, dtype=actions.dtype)

        ctx = self._encode_ctx(imgs, states)
        ce_loss = sum(F.cross_entropy(h(ctx), idx) for h, idx in zip(self.code_heads, idxs, strict=True))
        pred_off = self.offset_head(ctx)
        off_loss = F.smooth_l1_loss(rec.detach() + pred_off, flat_a)
        return ae_loss + 0.5 * ce_loss + 4.0 * off_loss

    @torch.inference_mode()
    def sample(self, imgs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        ctx = self._encode_ctx(imgs, states)
        idxs = [h(ctx).argmax(dim=-1) for h in self.code_heads]
        zq = self.rvq.decode_indices(idxs)
        an = (self.act_dec(zq) + self.offset_head(ctx)).reshape(-1, self.horizon, self.action_dim).clamp(-1.05, 1.05)
        return (an + 1.0) * 0.5 * (self.a_max - self.a_min).clamp(min=1e-6) + self.a_min


class BareGPUDiTPolicy(nn.Module):
    """Bare-GPU Dense-Token DiT Flow-Matching Policy (ResNet-18 on GPU + SwiGLU DiT)."""

    def __init__(self, state_dim: int, action_dim: int, horizon: int, *, d_model: int = 384, n_layers: int = 8) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.horizon = horizon
        self.vision = _make_gn_resnet18(pretrained=True)
        self.vis_proj = nn.Linear(512, d_model)
        self.state_proj = nn.Linear(state_dim, d_model)
        self.act_in = nn.Linear(action_dim, d_model)
        self.act_pos = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)
        from robot_intel.coflow.model import SinusoidalTimeEmbed

        self.time_embed = SinusoidalTimeEmbed(d_model)
        cos, sin = _build_1d_rope(max(128, horizon), d_model // 8)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        self.blocks = nn.ModuleList([DenseAdaLNFlowBlock(d_model, 8) for _ in range(n_layers)])
        self.norm_out = RMSNorm(d_model)
        self.act_out = nn.Linear(d_model, action_dim)
        nn.init.zeros_(self.act_out.weight)
        nn.init.zeros_(self.act_out.bias)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("s_min", torch.zeros(state_dim))
        self.register_buffer("s_max", torch.ones(state_dim))
        self.register_buffer("a_min", torch.zeros(action_dim))
        self.register_buffer("a_max", torch.ones(action_dim))

    def _encode_cond(self, imgs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        b, t = imgs.shape[:2]
        x = (imgs.reshape(b * t, *imgs.shape[2:]) - self.img_mean) / self.img_std
        fmap = F.adaptive_avg_pool2d(self.vision(x), (4, 4)).flatten(2).transpose(1, 2)  # (B*T, 16, 512)
        v_tok = self.vis_proj(fmap).reshape(b, t * 16, -1)
        sn = 2.0 * (states - self.s_min) / (self.s_max - self.s_min).clamp(min=1e-6) - 1.0
        s_tok = self.state_proj(sn)
        return torch.cat([v_tok, s_tok], dim=1)

    def _vel(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        te = self.time_embed(t)
        h = self.act_in(x_t) + self.act_pos
        for blk in self.blocks:
            h = blk(h, cond, te, self.rope_cos, self.rope_sin)
        return self.act_out(self.norm_out(h))

    def compute_loss(self, imgs: torch.Tensor, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        an = 2.0 * (actions - self.a_min) / (self.a_max - self.a_min).clamp(min=1e-6) - 1.0
        x0 = torch.randn_like(an)
        t = torch.rand(an.shape[0], device=an.device).clamp(1e-4, 1.0 - 1e-4)
        xt = (1.0 - t.view(-1, 1, 1)) * x0 + t.view(-1, 1, 1) * an
        cond = self._encode_cond(imgs, states)
        return F.mse_loss(self._vel(xt, t, cond), an - x0)

    @torch.inference_mode()
    def sample(self, imgs: torch.Tensor, states: torch.Tensor, steps: int = 4) -> torch.Tensor:
        cond = self._encode_cond(imgs, states)
        x = torch.randn((imgs.shape[0], self.horizon, self.action_dim), device=imgs.device)
        dt = 1.0 / float(steps)
        for k in range(steps):
            t0 = torch.full((imgs.shape[0],), k * dt, device=imgs.device)
            v1 = self._vel(x, t0, cond)
            vm = self._vel(x + 0.5 * dt * v1, t0 + 0.5 * dt, cond)
            x = x + dt * vm
        return (x.clamp(-1.05, 1.05) + 1.0) * 0.5 * (self.a_max - self.a_min).clamp(min=1e-6) + self.a_min


class ACTBaselinePolicy(nn.Module):
    """Action Chunking Transformer (ACT-style CVAE with ResNet-18 GPU vision)."""

    def __init__(self, state_dim: int, action_dim: int, horizon: int, *, d_model: int = 256) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.horizon = horizon
        self.vision = _make_gn_resnet18(pretrained=True)
        self.vis_proj = nn.Linear(512, d_model)
        self.state_proj = nn.Linear(state_dim, d_model)
        self.queries = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=8, dim_feedforward=d_model * 4, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=6)
        self.out_proj = nn.Linear(d_model, action_dim)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("s_min", torch.zeros(state_dim))
        self.register_buffer("s_max", torch.ones(state_dim))
        self.register_buffer("a_min", torch.zeros(action_dim))
        self.register_buffer("a_max", torch.ones(action_dim))

    def _forward_chunk(self, imgs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        b, t = imgs.shape[:2]
        x = (imgs.reshape(b * t, *imgs.shape[2:]) - self.img_mean) / self.img_std
        fmap = F.adaptive_avg_pool2d(self.vision(x), (4, 4)).flatten(2).transpose(1, 2)
        sn = 2.0 * (states - self.s_min) / (self.s_max - self.s_min).clamp(min=1e-6) - 1.0
        mem = torch.cat([self.vis_proj(fmap).reshape(b, t * 16, -1), self.state_proj(sn)], dim=1)
        q = self.queries.expand(b, -1, -1)
        return self.out_proj(self.decoder(q, mem))

    def compute_loss(self, imgs: torch.Tensor, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        an = 2.0 * (actions - self.a_min) / (self.a_max - self.a_min).clamp(min=1e-6) - 1.0
        return F.l1_loss(self._forward_chunk(imgs, states), an)

    @torch.inference_mode()
    def sample(self, imgs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        an = self._forward_chunk(imgs, states).clamp(-1.05, 1.05)
        return (an + 1.0) * 0.5 * (self.a_max - self.a_min).clamp(min=1e-6) + self.a_min


class _BaselineController:
    def __init__(self, model: nn.Module, *, h_exec: int, t_obs: int = 2) -> None:
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.h_exec = h_exec
        self.t_obs = t_obs
        self.queue: deque[np.ndarray] = deque()
        self.img_hist: deque[torch.Tensor] = deque(maxlen=t_obs)
        self.st_hist: deque[torch.Tensor] = deque(maxlen=t_obs)
        self.lat_ms: list[float] = []

    def reset(self) -> None:
        self.queue.clear()
        self.img_hist.clear()
        self.st_hist.clear()

    @torch.inference_mode()
    def select_action(self, img_t: torch.Tensor, st_t: torch.Tensor) -> np.ndarray:
        t0 = time.perf_counter()
        self.img_hist.append(img_t.to(self.device))
        self.st_hist.append(st_t.to(self.device))
        if not self.queue:
            while len(self.img_hist) < self.t_obs:
                self.img_hist.appendleft(self.img_hist[0])
                self.st_hist.appendleft(self.st_hist[0])
            b_img = torch.stack(list(self.img_hist), dim=1)
            b_st = torch.stack(list(self.st_hist), dim=1)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                chunk = self.model.sample(b_img, b_st)[0, : self.h_exec].float().cpu().numpy()
            for row in chunk:
                self.queue.append(row)
        act = self.queue.popleft()
        self.lat_ms.append((time.perf_counter() - t0) * 1000.0)
        return act

    def telemetry(self) -> dict[str, float]:
        arr = np.asarray(self.lat_ms, dtype=np.float64) if self.lat_ms else np.array([0.0])
        return {
            "e2e_mean_ms": round(float(np.mean(arr)), 3),
            "e2e_p95_ms": round(float(np.percentile(arr, 95)), 3),
            "control_hz": round(float(1000.0 / max(1e-6, float(np.mean(arr)))), 2),
        }


def run_baseline_suite_training(
    *,
    suite: str,
    arch: str,
    seeds: list[int],
    steps: int = 12_000,
    batch_size: int = 32,
    out_root: Path | None = None,
) -> dict[str, Any]:
    """Train and evaluate compute-matched VQ-BeT, Bare-GPU DiT, or ACT baselines across suites."""
    root = project_root()
    configure_local_env(root)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_dir = root / "results" / "dense_sota" / suite / arch
    res_dir.mkdir(parents=True, exist_ok=True)
    out_base = out_root or (root / "outputs" / "dense_sota" / suite / arch)
    out_base.mkdir(parents=True, exist_ok=True)

    if suite == "pusht":
        ds = load_image_dataset("lerobot/pusht", "observation.image")
        horizon, h_exec, n_eps = 16, 8, 50
    elif suite == "aloha_transfer":
        ds = load_image_dataset("lerobot/aloha_sim_transfer_cube_human", "observation.images.top", resize_hw=(240, 320))
        horizon, h_exec, n_eps = 50, 25, 20
    elif suite == "aloha_insertion":
        ds = load_image_dataset("lerobot/aloha_sim_insertion_human", "observation.images.top", resize_hw=(240, 320))
        horizon, h_exec, n_eps = 50, 25, 20
    elif suite == "metaworld_mt10":
        ds = None
        imgs_u8, states_t, actions_t, ep_ids = load_or_collect_metaworld_mt10(root=root)
        horizon, h_exec, n_eps = 16, 4, 100
    else:
        raise ValueError(f"Unsupported suite: {suite}")
    if ds is not None:
        imgs_u8 = ds.images
        states_t = ds.states if isinstance(ds.states, torch.Tensor) else torch.from_numpy(np.asarray(ds.states, dtype=np.float32))
        actions_t = ds.actions if isinstance(ds.actions, torch.Tensor) else torch.from_numpy(np.asarray(ds.actions, dtype=np.float32))
        ep_ids = ds.episode_indices.cpu().numpy() if isinstance(ds.episode_indices, torch.Tensor) else np.asarray(ds.episode_indices, dtype=np.int64)

    n_total = len(ep_ids)
    ep_start = np.empty(n_total, dtype=np.int64)
    ep_end = np.empty(n_total, dtype=np.int64)
    for i in range(n_total):
        ep_start[i] = i if (i == 0 or ep_ids[i] != ep_ids[i - 1]) else ep_start[i - 1]
    for i in range(n_total - 1, -1, -1):
        ep_end[i] = i if (i == n_total - 1 or ep_ids[i] != ep_ids[i + 1]) else ep_end[i + 1]

    s_min, s_max = states_t.min(dim=0).values, states_t.max(dim=0).values
    a_min, a_max = actions_t.min(dim=0).values, actions_t.max(dim=0).values
    obs_offs = np.arange(-1, 1, dtype=np.int64)[None, :]
    act_offs = np.arange(horizon, dtype=np.int64)[None, :]

    seed_rows = []
    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        sdim, adim = int(states_t.shape[-1]), int(actions_t.shape[-1])
        if arch == "vqbet":
            model: nn.Module = VQBeTBaselinePolicy(sdim, adim, horizon).to(dev)
        elif arch in ("dit", "diffusion"):
            model = BareGPUDiTPolicy(sdim, adim, horizon).to(dev)
        elif arch == "act":
            model = ACTBaselinePolicy(sdim, adim, horizon).to(dev)
        else:
            raise ValueError(f"Unsupported baseline arch: {arch}")

        model.s_min.copy_(s_min.to(dev))
        model.s_max.copy_(s_max.to(dev))
        model.a_min.copy_(a_min.to(dev))
        model.a_max.copy_(a_max.to(dev))
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4, fused=(dev.type == "cuda"))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=1e-5)
        n_elems = int(np.prod(imgs_u8.shape))
        imgs_gpu: torch.Tensor | None = None
        if dev.type == "cuda" and n_elems < 900_000_000:
            imgs_gpu = (
                imgs_u8.to(dev)
                if isinstance(imgs_u8, torch.Tensor)
                else torch.from_numpy(np.array(imgs_u8, copy=True)).to(dev)
            )
        states_dev = states_t.to(dev)
        actions_dev = actions_t.to(dev)
        rng = np.random.default_rng(s)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        model.train()
        rvq_freeze_step = max(500, steps // 5)
        for step in range(1, steps + 1):
            if arch == "vqbet" and step == rvq_freeze_step and isinstance(model, VQBeTBaselinePolicy):
                model.freeze_rvq()
            idx = rng.integers(0, n_total, size=batch_size)
            o_idx = np.maximum(idx[:, None] + obs_offs, ep_start[idx][:, None])
            a_idx = np.minimum(idx[:, None] + act_offs, ep_end[idx][:, None])
            o_t = torch.from_numpy(o_idx).to(dev)
            a_t = torch.from_numpy(a_idx).to(dev)
            if imgs_gpu is not None:
                b_img = imgs_gpu[o_t].float() / 255.0
            elif isinstance(imgs_u8, torch.Tensor):
                b_img = imgs_u8[torch.from_numpy(o_idx)].to(dev, dtype=torch.float32) / 255.0
            else:
                b_img = torch.from_numpy(np.array(imgs_u8[o_idx], copy=True)).to(dev, dtype=torch.float32) / 255.0
            b_st = states_dev[o_t]
            b_act = actions_dev[a_t]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                loss = model.compute_loss(b_img, b_st, b_act)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 3000 == 0 or step == steps:
                print(f"  [Baseline {arch}/{suite} s={s}] {step}/{steps} loss={loss.item():.4f}", flush=True)
        del imgs_gpu

        train_vram_gb = float(torch.cuda.max_memory_allocated() / (1024**3)) if dev.type == "cuda" else 0.0
        torch.save(model.state_dict(), out_base / f"seed_{s}.pt")

        # Evaluate closed-loop
        model.eval()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if suite == "metaworld_mt10":
            row = evaluate_policy_on_metaworld_mt10(
                lambda model=model: _BaselineController(model, h_exec=h_exec),
                eval_seed=s,
                episodes_per_task=10,
            )
        else:
            env = _make_env(suite)
            ctrl = _BaselineController(model, h_exec=h_exec)
            episodes = []
            max_st = 300 if suite == "pusht" else 400
            try:
                for ep in range(n_eps):
                    obs, _ = env.reset(seed=s * 1000 + ep)
                    ctrl.reset()
                    max_r, succ, st_taken = 0.0, False, 0
                    for _ in range(max_st):
                        im, st = _extract_obs(obs, suite)
                        if suite != "pusht" and im.shape[-2:] != (240, 320):
                            im = F.interpolate(im, size=(240, 320), mode="bilinear", align_corners=False)
                        act = ctrl.select_action(im, st)
                        obs, r, term, trunc, info = env.step(act)
                        max_r = max(max_r, float(r))
                        st_taken += 1
                        if bool(info.get("is_success", False)) or (suite == "pusht" and float(r) >= 1.0 - 1e-6) or (suite != "pusht" and float(r) >= 4.0 - 1e-6):
                            succ = True
                        if term or trunc:
                            break
                    episodes.append({"episode_idx": ep, "seed": s * 1000 + ep, "success": succ, "max_reward": round(max_r, 4), "steps": st_taken})
            finally:
                env.close()
            row = {
                "seed": s,
                "suite": suite,
                "arch": arch,
                "n_episodes": len(episodes),
                "success_rate": float(np.mean([1.0 if e["success"] else 0.0 for e in episodes])),
                "mean_max_reward": float(np.mean([e["max_reward"] for e in episodes])),
                "telemetry": ctrl.telemetry(),
                "episodes": episodes,
            }
        row["peak_train_vram_gb"] = round(train_vram_gb, 3)
        row["peak_gpu_vram_mb"] = round(float(torch.cuda.max_memory_allocated() / 1e6), 2) if dev.type == "cuda" else 0.0
        row["params_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
        row["wall_seconds"] = round(time.perf_counter() - t0, 1)
        seed_rows.append(row)
        (res_dir / f"seed_{s}.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        opt.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        model.cpu()
        del model, opt, sched, states_dev, actions_dev
        if dev.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    all_eps = [e for r in seed_rows for e in r["episodes"]]
    agg = {
        "suite": suite,
        "arch": arch,
        "seeds": seeds,
        "n_episodes": len(all_eps),
        "success_rate": float(np.mean([r["success_rate"] for r in seed_rows])),
        "success_rate_std": float(np.std([r["success_rate"] for r in seed_rows])),
        "mean_max_reward": float(np.mean([r["mean_max_reward"] for r in seed_rows])),
        "peak_train_vram_gb": float(np.max([r["peak_train_vram_gb"] for r in seed_rows])),
        "peak_gpu_vram_mb": float(np.max([r["peak_gpu_vram_mb"] for r in seed_rows])),
        "params_m": seed_rows[0]["params_m"],
        "telemetry": {k: round(float(np.mean([r["telemetry"][k] for r in seed_rows])), 3) for k in seed_rows[0]["telemetry"]},
        "episodes": all_eps,
        "provenance": capture_provenance(),
    }
    (res_dir / "aggregate.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    return {
        "suite": suite,
        "arch": arch,
        "sr_pct": round(agg["success_rate"] * 100.0, 2),
        "sr_std_pct": round(agg["success_rate_std"] * 100.0, 2),
        "train_vram_gb": agg["peak_train_vram_gb"],
        "eval_vram_mb": agg["peak_gpu_vram_mb"],
        "hz": agg["telemetry"].get("control_hz", 0.0),
    }
