"""Backbone-matched implementations of SOTA fast 1-step/few-step visuomotor policy baselines.

All three baselines share the exact same GroupNorm multi-scale SpatialSoftmax2D + 6-layer
AdaLN-Zero DiT-1D architecture (~22.1M params) and RAM training pipeline as CoFlowPolicy so
algorithmic comparisons on PushT-v0 are 100% fair and controlled:

1. ConsistencyPolicy (Prasad et al., RSS 2024; Song & Dhariwal, ICLR 2024):
   Boundary-preserving EDM-parameterized continuous-time consistency trajectory policy
   with pseudo-Huber EMA consistency loss and 1/2/4-step chaining inference.
2. FlowPolicy (Consistency Flow Matching, Zhang et al., AAAI 2025):
   OT-CFM velocity matching augmented with self-consistency velocity & endpoint matching
   along linear flow segments for straight 1-step inference.
3. ShortcutPolicy (Shortcut Models, Frans et al., ICLR 2025):
   Step-size conditioned velocity field v_theta(x_t, t, d | C) trained with 75% OT-CFM
   (d=0) and 25% dyadic self-consistency bootstrap (2d <- d + d) for native 1/2/4-step sampling.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_intel.coflow.model import CoFlowConfig, CoFlowPolicy, SinusoidalTimeEmbed
from robot_intel.coflow.train import TrainCoFlowConfig, _extract_success, _sample_window_batch, load_ram_dataset
from robot_intel.data_subsets import select_episode_indices
from robot_intel.metrics import EpisodeResult, InferenceProfiler, SeedEvalMetrics


class FastBaselinePolicy(CoFlowPolicy):
    """Unified backbone supporting 'consistency', 'flowpolicy', and 'shortcut' algorithms."""

    def __init__(self, config: CoFlowConfig, algo: str) -> None:
        super().__init__(config)
        assert algo in ("consistency", "flowpolicy", "shortcut"), f"Unknown algo: {algo}"
        self.algo = algo
        # Extra step-size embedding for ShortcutPolicy (Frans et al., ICLR 2025)
        self.step_embed: SinusoidalTimeEmbed | None = (
            SinusoidalTimeEmbed(config.d_model) if algo == "shortcut" else None
        )
        # EDM consistency hyperparameters (Prasad et al., RSS 2024)
        self.sigma_min = 0.002
        self.sigma_max = 80.0
        self.sigma_data = 0.5
        self.rho_edm = 7.0

    def predict_field(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        d_step: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_emb = self.time_embed(t)
        if self.step_embed is not None and d_step is not None:
            t_emb = t_emb + self.step_embed(d_step)
        h = self.action_in(x_t) + self.action_pos
        for blk in self.blocks:
            h = blk(h, cond, t_emb)
        sh, sc = self.final_mod(t_emb).unsqueeze(1).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + sc) + sh
        return self.action_out(h)

    def _consistency_f(self, x_sig: torch.Tensor, sigma: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Boundary-preserving EDM consistency function f_theta(x, sigma | cond)."""
        sd2 = self.sigma_data**2
        diff = (sigma - self.sigma_min).clamp(min=0.0)
        c_skip = sd2 / (diff.pow(2) + sd2)
        c_out = self.sigma_data * diff / torch.sqrt(sigma.pow(2) + sd2)
        c_in = 1.0 / torch.sqrt(sigma.pow(2) + sd2)
        # Map log-sigma smoothly into [0, 1] for sinusoidal time embedding
        t_in = (torch.log(sigma.clamp(min=self.sigma_min)) - math.log(self.sigma_min)) / (
            math.log(self.sigma_max) - math.log(self.sigma_min)
        )
        raw = self.predict_field(x_sig * c_in.view(-1, 1, 1), t_in.clamp(0.0, 1.0), cond)
        return c_skip.view(-1, 1, 1) * x_sig + c_out.view(-1, 1, 1) * raw

    def compute_baseline_loss(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        actions: torch.Tensor,
        ema_target: FastBaselinePolicy,
        *,
        step_frac: float = 0.5,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        b = actions.shape[0]
        device = actions.device
        a1 = self.normalize_action(actions)
        cond = self.encode_observations(images, states, training=True)

        if self.algo == "consistency":
            # Improved Consistency Training (iCT, Song & Dhariwal ICLR 2024; Prasad et al. RSS 2024)
            n_disc = int(min(150, max(10, round(10 + 140 * step_frac))))
            idx = torch.randint(0, n_disc, (b,), device=device)
            inv_rho = 1.0 / self.rho_edm
            s_min_r = self.sigma_min**inv_rho
            s_max_r = self.sigma_max**inv_rho
            sig_i = (s_min_r + (idx.float() / float(n_disc)) * (s_max_r - s_min_r)).pow(self.rho_edm)
            sig_next = (s_min_r + ((idx.float() + 1.0) / float(n_disc)) * (s_max_r - s_min_r)).pow(self.rho_edm)

            eps = torch.randn_like(a1)
            x_next = a1 + sig_next.view(b, 1, 1) * eps
            x_i = a1 + sig_i.view(b, 1, 1) * eps

            pred = self._consistency_f(x_next, sig_next, cond)
            with torch.no_grad():
                cond_t = ema_target.encode_observations(images, states, training=False)
                targ = ema_target._consistency_f(x_i, sig_i, cond_t)
                # Anchor boundary step i==0 directly to ground-truth a1
                is_zero = (idx == 0).view(b, 1, 1)
                targ = torch.where(is_zero, a1, targ)

            # Pseudo-Huber loss with EDM weighting
            c_huber = 0.00054 * math.sqrt(self.config.horizon * self.config.action_dim)
            diff_sq = (pred - targ).pow(2).mean(dim=(1, 2))
            ph_loss = torch.sqrt(diff_sq + c_huber**2) - c_huber
            w = 1.0 / (sig_next - sig_i).clamp(min=1e-3)
            w = (w / w.mean().clamp(min=1e-6)).clamp(max=5.0)
            loss = (w * ph_loss).mean()
            return loss, {"loss": float(loss.item()), "aux": float(diff_sq.mean().item())}

        if self.algo == "flowpolicy":
            # Consistency Flow Matching (Zhang et al., AAAI 2025)
            x0 = torch.randn_like(a1)
            delta = 0.05
            t = torch.rand(b, device=device) * (1.0 - 2.0 * delta) + 1e-3
            t_next = (t + delta).clamp(max=1.0 - 1e-4)
            x_t = (1.0 - t.view(b, 1, 1)) * x0 + t.view(b, 1, 1) * a1
            x_next = (1.0 - t_next.view(b, 1, 1)) * x0 + t_next.view(b, 1, 1) * a1

            v_pred = self.predict_field(x_t, t, cond)
            v_fm = a1 - x0
            fm_loss = F.mse_loss(v_pred, v_fm)

            with torch.no_grad():
                cond_t = ema_target.encode_observations(images, states, training=False)
                v_next = ema_target.predict_field(x_next, t_next, cond_t)
                x1_next = x_next + (1.0 - t_next.view(b, 1, 1)) * v_next

            x1_cur = x_t + (1.0 - t.view(b, 1, 1)) * v_pred
            cons_loss = F.mse_loss(v_pred, v_next) + F.mse_loss(x1_cur, x1_next)
            loss = fm_loss + 0.5 * cons_loss
            return loss, {"loss": float(loss.item()), "aux": float(cons_loss.item())}

        if self.algo == "shortcut":
            # Shortcut Models (Frans et al., ICLR 2025)
            x0 = torch.randn_like(a1)
            n_boot = max(1, b // 4)
            n_fm = b - n_boot

            # 75% empirical OT-CFM at d=0
            t_fm = torch.rand(n_fm, device=device).clamp(1e-4, 1.0 - 1e-4)
            d_fm = torch.zeros(n_fm, device=device)
            x_fm = (1.0 - t_fm.view(n_fm, 1, 1)) * x0[:n_fm] + t_fm.view(n_fm, 1, 1) * a1[:n_fm]
            v_fm_pred = self.predict_field(x_fm, t_fm, cond[:n_fm], d_step=d_fm)
            fm_loss = F.mse_loss(v_fm_pred, a1[:n_fm] - x0[:n_fm])

            # 25% dyadic self-consistency bootstrap: d in {1/16, 1/8, 1/4, 1/2} -> 2d
            d_choices = torch.tensor([1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0], device=device)
            d_sel = d_choices[torch.randint(0, len(d_choices), (n_boot,), device=device)]
            t_max = (1.0 - 2.0 * d_sel).clamp(min=0.0)
            t_b = torch.rand(n_boot, device=device) * t_max
            x_b = (1.0 - t_b.view(n_boot, 1, 1)) * x0[n_fm:] + t_b.view(n_boot, 1, 1) * a1[n_fm:]

            with torch.no_grad():
                cond_t = ema_target.encode_observations(images[n_fm:], states[n_fm:], training=False)
                v1 = ema_target.predict_field(x_b, t_b, cond_t, d_step=d_sel)
                x_mid = x_b + d_sel.view(n_boot, 1, 1) * v1
                v2 = ema_target.predict_field(x_mid, (t_b + d_sel).clamp(max=1.0 - 1e-4), cond_t, d_step=d_sel)
                v_boot_targ = 0.5 * (v1 + v2)

            v_boot_pred = self.predict_field(x_b, t_b, cond[n_fm:], d_step=2.0 * d_sel)
            boot_loss = F.mse_loss(v_boot_pred, v_boot_targ)
            loss = fm_loss + 0.5 * boot_loss
            return loss, {"loss": float(loss.item()), "aux": float(boot_loss.item())}

        raise RuntimeError(f"Unsupported algo: {self.algo}")

    @torch.inference_mode()
    def sample_baseline(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        *,
        num_steps: int = 1,
        num_candidates: int = 1,
    ) -> torch.Tensor:
        """Generate (N, H, A) unnormalized action chunks in K steps."""
        device = images.device
        cond = self.encode_observations(images, states, training=False).expand(num_candidates, -1, -1)

        if self.algo == "consistency":
            # 1-step or K-step consistency chaining along EDM noise levels
            x = torch.randn((num_candidates, self.config.horizon, self.config.action_dim), device=device, dtype=cond.dtype) * self.sigma_max
            sig_max = torch.full((num_candidates,), self.sigma_max, device=device, dtype=cond.dtype)
            x0_hat = self._consistency_f(x, sig_max, cond)
            if num_steps > 1:
                inv_rho = 1.0 / self.rho_edm
                s_min_r = self.sigma_min**inv_rho
                s_max_r = self.sigma_max**inv_rho
                for s_i in range(1, num_steps):
                    frac = 1.0 - float(s_i) / float(num_steps)
                    sig_val = float((s_min_r + frac * (s_max_r - s_min_r)) ** self.rho_edm)
                    sig_t = torch.full((num_candidates,), sig_val, device=device, dtype=cond.dtype)
                    x_noisy = x0_hat + math.sqrt(max(sig_val**2 - self.sigma_min**2, 1e-8)) * torch.randn_like(x0_hat)
                    x0_hat = self._consistency_f(x_noisy, sig_t, cond)
            return self.unnormalize_action(x0_hat.to(torch.float32))

        if self.algo == "flowpolicy":
            x = torch.randn((num_candidates, self.config.horizon, self.config.action_dim), device=device, dtype=cond.dtype)
            dt = 1.0 / float(num_steps)
            for i in range(num_steps):
                t_cur = torch.full((num_candidates,), i * dt, device=device, dtype=cond.dtype)
                x = x + dt * self.predict_field(x, t_cur, cond)
            return self.unnormalize_action(x.to(torch.float32))

        if self.algo == "shortcut":
            x = torch.randn((num_candidates, self.config.horizon, self.config.action_dim), device=device, dtype=cond.dtype)
            dt = 1.0 / float(num_steps)
            d_vec = torch.full((num_candidates,), dt, device=device, dtype=cond.dtype)
            for i in range(num_steps):
                t_cur = torch.full((num_candidates,), i * dt, device=device, dtype=cond.dtype)
                x = x + dt * self.predict_field(x, t_cur, cond, d_step=d_vec)
            return self.unnormalize_action(x.to(torch.float32))

        raise RuntimeError(f"Unsupported algo: {self.algo}")

    def save_pretrained(self, save_dir: str | Path) -> Path:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        cfg_d = self.config.to_dict()
        cfg_d["_algo"] = self.algo
        (out / "config.json").write_text(json.dumps(cfg_d, indent=2), encoding="utf-8")
        torch.save(self.state_dict(), out / "model.pt")
        return out

    @classmethod
    def from_pretrained(cls, load_dir: str | Path, device: str = "cuda") -> FastBaselinePolicy:
        src = Path(load_dir)
        raw = json.loads((src / "config.json").read_text(encoding="utf-8"))
        algo = raw.pop("_algo")
        cfg = CoFlowConfig.from_dict(raw)
        cfg_no_dl = CoFlowConfig.from_dict(cfg.to_dict())
        cfg_no_dl.pretrained_vision = False
        pol = cls(cfg_no_dl, algo=algo)
        pol.config = cfg
        pol.load_state_dict(torch.load(src / "model.pt", map_location="cpu", weights_only=True))
        pol.to(device).eval()
        return pol


def train_fast_baseline(
    algo: str,
    model_cfg: CoFlowConfig,
    train_cfg: TrainCoFlowConfig,
    output_dir: str | Path,
) -> tuple[FastBaselinePolicy, dict[str, Any]]:
    """Train ConsistencyPolicy, FlowPolicy, or ShortcutPolicy on the exact same RAM pipeline."""
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.seed)

    device = torch.device(train_cfg.device if torch.cuda.is_available() else "cpu")
    ds = load_ram_dataset(train_cfg.repo_id, train_cfg.image_key, resize_hw=train_cfg.resize_hw)
    selected_eps = select_episode_indices(len(ds.ep_starts), train_cfg.data_fraction, seed=train_cfg.subset_seed)
    drop_k = max(0, int(train_cfg.drop_n_last_frames))
    valid_anchors = np.array(
        [
            idx
            for ep in selected_eps
            for idx in range(ds.ep_starts[ep], max(ds.ep_starts[ep] + 1, ds.ep_ends[ep] - drop_k))
        ],
        dtype=np.int64,
    )
    all_sel = np.array([idx for ep in selected_eps for idx in range(ds.ep_starts[ep], ds.ep_ends[ep])], dtype=np.int64)

    pol = FastBaselinePolicy(model_cfg, algo=algo).to(device)
    pol.set_norm_stats(
        state_min=ds.states[all_sel].min(dim=0).values,
        state_max=ds.states[all_sel].max(dim=0).values,
        action_min=ds.actions[all_sel].min(dim=0).values,
        action_max=ds.actions[all_sel].max(dim=0).values,
    )
    ema_pol = copy.deepcopy(pol).eval()
    for p in ema_pol.parameters():
        p.requires_grad_(False)

    vision_params = list(pol.vision_encoder.parameters())
    vision_ids = {id(p) for p in vision_params}
    other_params = [p for p in pol.parameters() if id(p) not in vision_ids]
    opt = torch.optim.AdamW(
        [{"params": vision_params, "lr": train_cfg.vision_lr}, {"params": other_params, "lr": train_cfg.lr}],
        weight_decay=train_cfg.weight_decay,
        betas=(0.9, 0.95),
    )

    def lr_lambda(st: int) -> float:
        if st < train_cfg.warmup_steps:
            return float(st + 1) / float(max(1, train_cfg.warmup_steps))
        prog = float(st - train_cfg.warmup_steps) / float(max(1, train_cfg.steps - train_cfg.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    rng = np.random.default_rng(train_cfg.seed)
    use_amp = device.type == "cuda" and train_cfg.use_bf16
    loss_curve: list[dict[str, float]] = []
    t0 = time.perf_counter()
    pol.train()

    for step in range(1, train_cfg.steps + 1):
        imgs, states, actions, _ = _sample_window_batch(
            ds, valid_anchors, train_cfg.batch_size, model_cfg.n_obs_steps, model_cfg.horizon, rng, device
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, ld = pol.compute_baseline_loss(
                imgs, states, actions, ema_pol, step_frac=float(step) / float(train_cfg.steps)
            )
        loss.backward()
        if train_cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(pol.parameters(), train_cfg.grad_clip)
        opt.step()
        sched.step()

        decay = min(train_cfg.ema_decay, (1.0 + step) / (10.0 + step)) if step < 200 else train_cfg.ema_decay
        with torch.no_grad():
            for p_e, p_c in zip(ema_pol.parameters(), pol.parameters(), strict=True):
                p_e.lerp_(p_c, 1.0 - decay)
            for b_e, b_c in zip(ema_pol.buffers(), pol.buffers(), strict=True):
                b_e.copy_(b_c)

        if step == 1 or step % train_cfg.log_freq == 0 or step == train_cfg.steps:
            el = time.perf_counter() - t0
            mem_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
            rec = {
                "step": step,
                "loss": round(ld["loss"], 5),
                "aux": round(ld["aux"], 5),
                "steps_per_s": round(step / max(el, 1e-6), 2),
                "mem_gb": round(mem_gb, 3),
            }
            loss_curve.append(rec)
            print(
                f"  [{algo:11s} step {step:5d}/{train_cfg.steps}] loss={rec['loss']:.4f} "
                f"aux={rec['aux']:.4f} {rec['steps_per_s']:.1f} step/s mem={rec['mem_gb']:.2f}GB",
                flush=True,
            )

    wall_s = time.perf_counter() - t0
    out_dir = Path(output_dir)
    ckpt = ema_pol.save_pretrained(out_dir / "ema_checkpoint")
    meta = {
        "algo": algo,
        "n_params": sum(p.numel() for p in ema_pol.parameters()),
        "train_wall_seconds": round(wall_s, 2),
        "peak_train_mem_gb": max((p["mem_gb"] for p in loss_curve), default=0.0),
        "final_loss": loss_curve[-1]["loss"] if loss_curve else None,
        "loss_curve": loss_curve,
        "checkpoint_dir": str(ckpt),
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ema_pol, meta


@torch.inference_mode()
def evaluate_fast_baseline_env(
    policy: FastBaselinePolicy,
    *,
    num_steps: int,
    h_exec: int = 8,
    env_type: str = "pusht",
    env_task: str = "PushT-v0",
    experiment_name: str,
    seeds: list[int],
    n_episodes: int = 50,
) -> list[SeedEvalMetrics]:
    """Closed-loop evaluation of ConsistencyPolicy, FlowPolicy, or ShortcutPolicy."""
    from lerobot.envs import close_envs, make_env, make_env_config
    from lerobot.utils.random_utils import set_seed

    device = next(policy.parameters()).device
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    policy.eval()

    env_cfg = make_env_config(env_type, task=env_task)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    _, group = next(iter(envs.items()))
    _, env = next(iter(group.items()))
    max_steps = int(env.call("_max_episode_steps")[0])

    n_obs = policy.config.n_obs_steps
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    results: list[SeedEvalMetrics] = []

    try:
        for seed in seeds:
            set_seed(seed)
            profiler = InferenceProfiler(device=str(device))
            profiler.reset_peak_memory()
            ep_results: list[EpisodeResult] = []
            ov_list: list[float] = []
            jk_list: list[float] = []
            t0 = time.perf_counter()

            for ep_i in range(n_episodes):
                ep_seed = seed + ep_i
                obs, _ = env.reset(seed=[ep_seed])
                img_q: deque[torch.Tensor] = deque()
                st_q: deque[torch.Tensor] = deque()
                act_q: deque[torch.Tensor] = deque()
                prev_ov: torch.Tensor | None = None

                done = False
                step = 0
                sum_r = 0.0
                max_r = float("-inf")
                succ = False

                while not done and step < max_steps:
                    raw_img = obs["observation.image"][0] if "observation.image" in obs else obs["pixels"][0]
                    if raw_img.ndim == 3 and raw_img.shape[0] == 3 and raw_img.shape[2] != 3:
                        raw_img = np.transpose(raw_img, (1, 2, 0))
                    img_t = torch.from_numpy(np.ascontiguousarray(raw_img)).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32)
                    if img_t.max() > 1.5:
                        img_t = img_t / 255.0
                    raw_st = obs.get("observation.state", obs.get("agent_pos"))
                    st_t = torch.from_numpy(np.asarray(raw_st[0], dtype=np.float32)).unsqueeze(0).to(device)

                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        with profiler:
                            if not img_q:
                                for _ in range(n_obs):
                                    img_q.append(img_t)
                                    st_q.append(st_t)
                            else:
                                img_q.popleft(); img_q.append(img_t)
                                st_q.popleft(); st_q.append(st_t)
                            if not act_q:
                                imgs_seq = torch.stack(list(img_q), dim=1)
                                st_seq = torch.stack(list(st_q), dim=1)
                                chunk = policy.sample_baseline(imgs_seq, st_seq, num_steps=num_steps, num_candidates=1)[0]
                                c_norm = policy.normalize_action(chunk)
                                if prev_ov is not None:
                                    l_ov = min(prev_ov.shape[0], c_norm.shape[0])
                                    ov_list.append(float(torch.sqrt((c_norm[:l_ov] - prev_ov[:l_ov]).pow(2).mean().clamp_min(1e-12)).item()))
                                if h_exec >= 3:
                                    acc = c_norm[2:h_exec] - 2.0 * c_norm[1 : h_exec - 1] + c_norm[: h_exec - 2]
                                    jk_list.append(float(torch.sqrt(acc.pow(2).mean().clamp_min(1e-12)).item()))
                                prev_ov = c_norm[h_exec:].detach().clone() if h_exec < c_norm.shape[0] else None
                                for k in range(h_exec):
                                    act_q.append(chunk[k : k + 1])
                            act_t = act_q.popleft()

                    obs, reward, terminated, truncated, info = env.step(act_t.to("cpu", dtype=torch.float32).numpy())
                    rv = float(reward[0])
                    sum_r += rv
                    if rv > max_r:
                        max_r = rv
                    if _extract_success(info):
                        succ = True
                    done = bool(terminated[0] or truncated[0])
                    step += 1

                ep_results.append(
                    EpisodeResult(
                        episode_idx=ep_i,
                        seed=ep_seed,
                        success=succ,
                        sum_reward=sum_r,
                        max_reward=0.0 if max_r == float("-inf") else max_r,
                        steps=step,
                    )
                )

            wall_s = time.perf_counter() - t0
            lat = profiler.summarize()
            sm = SeedEvalMetrics(
                run_id=f"{experiment_name}_s{seed}_{stamp}",
                experiment_name=experiment_name,
                tier="tier1",
                policy_family=policy.algo,
                policy_source=f"{policy.algo}_local",
                env_type=env_type,
                env_task=env_task,
                mode="benchmark",
                seed=seed,
                data_fraction=1.0,
                n_episodes=len(ep_results),
                success_rate=float(np.mean([1.0 if e.success else 0.0 for e in ep_results])),
                mean_max_reward=float(np.mean([e.max_reward for e in ep_results])),
                std_max_reward=float(np.std([e.max_reward for e in ep_results])),
                mean_sum_reward=float(np.mean([e.sum_reward for e in ep_results])),
                mean_episode_steps=float(np.mean([e.steps for e in ep_results])),
                latency_mean_ms=lat.mean_ms,
                latency_p50_ms=lat.p50_ms,
                latency_p95_ms=lat.p95_ms,
                control_hz=lat.control_hz,
                peak_vram_mb=profiler.peak_vram_mb(),
                device_name=device_name,
                eval_wall_seconds=wall_s,
                timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                failure_episodes=[e.episode_idx for e in ep_results if not e.success],
                episodes=ep_results,
                policy_overrides={
                    "algo": policy.algo,
                    "num_steps": num_steps,
                    "h_exec": h_exec,
                    "mean_overlap_rms": float(np.mean(ov_list)) if ov_list else 0.0,
                    "mean_jerk_rms": float(np.mean(jk_list)) if jk_list else 0.0,
                },
            )
            print(
                f"  [{experiment_name} s={seed}] SR={sm.success_rate*100:.1f}% MaxR={sm.mean_max_reward:.3f} "
                f"p95={sm.latency_p95_ms:.1f}ms Hz={sm.control_hz:.1f} ov={sm.policy_overrides['mean_overlap_rms']:.4f} "
                f"jk={sm.policy_overrides['mean_jerk_rms']:.4f}",
                flush=True,
            )
            results.append(sm)
    finally:
        close_envs(envs)
    return results
