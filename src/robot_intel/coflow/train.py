"""Fast RAM-cached local trainer and closed-loop evaluator for CoFlowPolicy."""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from robot_intel.coflow.inference import CoFlowInferConfig, CoFlowWrapper
from robot_intel.coflow.model import CoFlowConfig, CoFlowPolicy
from robot_intel.data_subsets import select_episode_indices
from robot_intel.env_paths import local_dataset_root, project_root
from robot_intel.metrics import EpisodeResult, InferenceProfiler, SeedEvalMetrics


@dataclass
class RAMDataset:
    images: torch.Tensor  # (N, 3, H, W) uint8
    states: torch.Tensor  # (N, S) float32
    actions: torch.Tensor  # (N, A) float32
    episode_indices: torch.Tensor  # (N,) int64
    ep_starts: dict[int, int]
    ep_ends: dict[int, int]


def load_ram_dataset(
    repo_id: str,
    image_key: str,
    resize_hw: tuple[int, int] | None = None,
) -> RAMDataset:
    """Sequentially decode local LeRobot parquet + MP4 once into a fast .cache/coflow_ram tensor."""
    slug = repo_id.replace("/", "__")
    size_tag = f"{resize_hw[0]}x{resize_hw[1]}" if resize_hw else "native"
    cache_path = project_root() / ".cache" / "coflow_ram" / f"{slug}_{size_tag}.pt"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        return RAMDataset(**blob)

    ds_root = local_dataset_root(repo_id)
    if ds_root is None:
        raise FileNotFoundError(f"Dataset {repo_id} not prefetched under .cache/huggingface")

    # 1. Read all parquet chunks in sorted order
    pq_files = sorted((ds_root / "data").rglob("*.parquet"))
    dfs = [pd.read_parquet(f) for f in pq_files]
    df = pd.concat(dfs, ignore_index=True)

    states_np = np.stack([np.asarray(x, dtype=np.float32) for x in df["observation.state"].tolist()], axis=0)
    actions_np = np.stack([np.asarray(x, dtype=np.float32) for x in df["action"].tolist()], axis=0)
    ep_idx_np = df["episode_index"].to_numpy(dtype=np.int64)
    n_frames = len(df)

    # 2. Decode all MP4 files sequentially for image_key
    vid_files = sorted((ds_root / "videos" / image_key).rglob("*.mp4"))
    frames_list: list[np.ndarray] = []
    for vf in vid_files:
        with av.open(str(vf)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            for frame in container.decode(video=0):
                arr = frame.to_ndarray(format="rgb24")
                if resize_hw is not None and (arr.shape[0] != resize_hw[0] or arr.shape[1] != resize_hw[1]):
                    arr = cv2.resize(arr, (resize_hw[1], resize_hw[0]), interpolation=cv2.INTER_AREA)
                frames_list.append(arr)

    if len(frames_list) != n_frames:
        # Handle slight decoder count mismatch cleanly via clamping/verification
        if abs(len(frames_list) - n_frames) <= 2:
            m = min(len(frames_list), n_frames)
            frames_list = frames_list[:m]
            states_np = states_np[:m]
            actions_np = actions_np[:m]
            ep_idx_np = ep_idx_np[:m]
        else:
            raise RuntimeError(
                f"Decoded {len(frames_list)} video frames vs {n_frames} parquet rows for {repo_id}"
            )

    imgs_np = np.stack(frames_list, axis=0)  # (N, H, W, 3) uint8
    imgs_t = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).contiguous()  # (N, 3, H, W) uint8
    states_t = torch.from_numpy(states_np).contiguous()
    actions_t = torch.from_numpy(actions_np).contiguous()
    ep_t = torch.from_numpy(ep_idx_np).contiguous()

    ep_starts: dict[int, int] = {}
    ep_ends: dict[int, int] = {}
    unique_eps = np.unique(ep_idx_np)
    for ep in unique_eps:
        pos = np.where(ep_idx_np == ep)[0]
        ep_starts[int(ep)] = int(pos[0])
        ep_ends[int(ep)] = int(pos[-1]) + 1

    blob = {
        "images": imgs_t,
        "states": states_t,
        "actions": actions_t,
        "episode_indices": ep_t,
        "ep_starts": ep_starts,
        "ep_ends": ep_ends,
    }
    torch.save(blob, cache_path)
    return RAMDataset(**blob)


def _sample_window_batch(
    ds: RAMDataset,
    valid_anchors: np.ndarray,
    batch_size: int,
    n_obs_steps: int,
    horizon: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a vectorized batch of (images, states, actions, action_is_pad) windows directly from RAM."""
    chosen = rng.choice(valid_anchors, size=batch_size, replace=True)
    ep_ids = ds.episode_indices[chosen].numpy()

    obs_offsets = np.arange(-(n_obs_steps - 1), 1, dtype=np.int64)[None, :]  # (1, T_obs)
    act_offsets = np.arange(0, horizon, dtype=np.int64)[None, :]  # (1, H)

    starts = np.array([ds.ep_starts[int(e)] for e in ep_ids], dtype=np.int64)[:, None]
    ends = np.array([ds.ep_ends[int(e)] for e in ep_ids], dtype=np.int64)[:, None]

    obs_idx = np.clip(chosen[:, None] + obs_offsets, starts, ends - 1)  # (B, T_obs)
    raw_act_idx = chosen[:, None] + act_offsets
    act_is_pad = raw_act_idx >= ends
    act_idx = np.clip(raw_act_idx, starts, ends - 1)  # (B, H)

    obs_idx_t = torch.from_numpy(obs_idx)
    act_idx_t = torch.from_numpy(act_idx)

    imgs = ds.images[obs_idx_t].to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
    states = ds.states[obs_idx_t].to(device=device, non_blocking=True)
    actions = ds.actions[act_idx_t].to(device=device, non_blocking=True)
    pad_t = torch.from_numpy(act_is_pad).to(device=device, non_blocking=True)
    return imgs, states, actions, pad_t


@dataclass
class TrainCoFlowConfig:
    repo_id: str = "lerobot/pusht"
    image_key: str = "observation.image"
    resize_hw: tuple[int, int] | None = None
    data_fraction: float = 1.0
    subset_seed: int = 42
    seed: int = 42
    steps: int = 25_000
    batch_size: int = 128
    lr: float = 3e-4
    vision_lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    drop_n_last_frames: int = 0
    use_bf16: bool = True
    log_freq: int = 500
    device: str = "cuda"


def train_coflow(
    model_cfg: CoFlowConfig,
    train_cfg: TrainCoFlowConfig,
    output_dir: str | Path,
) -> tuple[CoFlowPolicy, dict[str, Any]]:
    """Train CoFlowPolicy locally in RAM with EMA, cosine LR, bf16 AMP, and loss logging."""
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.seed)

    device = torch.device(train_cfg.device if torch.cuda.is_available() else "cpu")
    ds = load_ram_dataset(train_cfg.repo_id, train_cfg.image_key, resize_hw=train_cfg.resize_hw)

    total_eps = len(ds.ep_starts)
    selected_eps = select_episode_indices(
        total_episodes=total_eps,
        fraction=train_cfg.data_fraction,
        seed=train_cfg.subset_seed,
    )
    selected_set = set(selected_eps)
    drop_k = max(0, int(train_cfg.drop_n_last_frames))
    valid_anchors = np.array(
        [
            idx
            for ep in selected_eps
            for idx in range(ds.ep_starts[ep], max(ds.ep_starts[ep] + 1, ds.ep_ends[ep] - drop_k))
        ],
        dtype=np.int64,
    )
    all_selected_frames = np.array(
        [idx for ep in selected_eps for idx in range(ds.ep_starts[ep], ds.ep_ends[ep])],
        dtype=np.int64,
    )

    # Compute normalization stats strictly on the selected training episodes
    sel_states = ds.states[all_selected_frames]
    sel_actions = ds.actions[all_selected_frames]

    policy = CoFlowPolicy(model_cfg).to(device)
    policy.set_norm_stats(
        state_min=sel_states.min(dim=0).values,
        state_max=sel_states.max(dim=0).values,
        action_min=sel_actions.min(dim=0).values,
        action_max=sel_actions.max(dim=0).values,
    )

    ema_policy = copy.deepcopy(policy).eval()
    for p in ema_policy.parameters():
        p.requires_grad_(False)

    vision_params = list(policy.vision_encoder.parameters())
    vision_ids = {id(p) for p in vision_params}
    other_params = [p for p in policy.parameters() if id(p) not in vision_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": vision_params, "lr": train_cfg.vision_lr},
            {"params": other_params, "lr": train_cfg.lr},
        ],
        weight_decay=train_cfg.weight_decay,
        betas=(0.9, 0.95),
    )

    def lr_lambda(step: int) -> float:
        if step < train_cfg.warmup_steps:
            return float(step + 1) / float(max(1, train_cfg.warmup_steps))
        progress = float(step - train_cfg.warmup_steps) / float(max(1, train_cfg.steps - train_cfg.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    rng = np.random.default_rng(train_cfg.seed)
    loss_curve: list[dict[str, float]] = []
    t_start = time.perf_counter()
    policy.train()

    use_amp = device.type == "cuda" and train_cfg.use_bf16
    ema_warmup = 200

    for step in range(1, train_cfg.steps + 1):
        imgs, states, actions, pad = _sample_window_batch(
            ds,
            valid_anchors,
            train_cfg.batch_size,
            model_cfg.n_obs_steps,
            model_cfg.horizon,
            rng,
            device,
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, loss_dict = policy.compute_loss(imgs, states, actions, action_is_pad=pad)

        loss.backward()
        if train_cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), train_cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        # EMA update with warmup ramp
        decay = min(train_cfg.ema_decay, (1.0 + step) / (10.0 + step)) if step < ema_warmup else train_cfg.ema_decay
        with torch.no_grad():
            for p_ema, p_cur in zip(ema_policy.parameters(), policy.parameters(), strict=True):
                p_ema.lerp_(p_cur, 1.0 - decay)
            for b_ema, b_cur in zip(ema_policy.buffers(), policy.buffers(), strict=True):
                b_ema.copy_(b_cur)

        if step == 1 or step % train_cfg.log_freq == 0 or step == train_cfg.steps:
            elapsed = time.perf_counter() - t_start
            mem_gb = (
                torch.cuda.max_memory_allocated() / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            rec = {
                "step": step,
                "loss": round(loss_dict["loss"], 5),
                "flow_loss": round(loss_dict["flow_loss"], 5),
                "vel_loss": round(loss_dict["vel_loss"], 5),
                "lr": float(scheduler.get_last_lr()[1]),
                "steps_per_s": round(step / max(elapsed, 1e-6), 2),
                "mem_gb": round(mem_gb, 3),
            }
            loss_curve.append(rec)
            print(
                f"  [CoFlow step {step:5d}/{train_cfg.steps}] "
                f"loss={rec['loss']:.4f} (flow={rec['flow_loss']:.4f}, vel={rec['vel_loss']:.4f}) "
                f"{rec['steps_per_s']:.1f} step/s mem={rec['mem_gb']:.2f}GB",
                flush=True,
            )

    wall_s = time.perf_counter() - t_start
    out_dir = Path(output_dir)
    ckpt_dir = ema_policy.save_pretrained(out_dir / "ema_checkpoint")
    n_params = sum(p.numel() for p in ema_policy.parameters())
    meta = {
        "n_params": n_params,
        "selected_episodes_count": len(selected_set),
        "total_frames_used": int(len(valid_anchors)),
        "train_wall_seconds": round(wall_s, 2),
        "peak_train_mem_gb": max((p["mem_gb"] for p in loss_curve), default=0.0),
        "final_loss": loss_curve[-1]["loss"] if loss_curve else None,
        "loss_curve": loss_curve,
        "checkpoint_dir": str(ckpt_dir),
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ema_policy, meta


def train_coflow_reflow(
    teacher_ckpt: str | Path,
    train_cfg: TrainCoFlowConfig,
    output_dir: str | Path,
    *,
    teacher_steps: int = 8,
    real_anchor_weight: float = 0.25,
) -> tuple[CoFlowPolicy, dict[str, Any]]:
    """Stage 2: 2-Rectification (Reflow, Liu et al. ICLR 2023) straightening flows for 1-2 NFE accuracy.

    Generates deterministic (x_0, a_1_hat = ODE(x_0 | C)) couplings online from the frozen Stage 1
    EMA teacher and fine-tunes the student with paired linear-path velocity matching + velocity
    consistency + optional real-demonstration anchor regularization.
    """
    torch.manual_seed(train_cfg.seed + 1000)
    np.random.seed(train_cfg.seed + 1000)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.seed + 1000)

    device = torch.device(train_cfg.device if torch.cuda.is_available() else "cpu")
    teacher = CoFlowPolicy.from_pretrained(teacher_ckpt, device=str(device)).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = copy.deepcopy(teacher).train()
    for p in student.parameters():
        p.requires_grad_(True)
    ema_student = copy.deepcopy(student).eval()
    for p in ema_student.parameters():
        p.requires_grad_(False)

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

    vision_params = list(student.vision_encoder.parameters())
    vision_ids = {id(p) for p in vision_params}
    other_params = [p for p in student.parameters() if id(p) not in vision_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": vision_params, "lr": train_cfg.vision_lr},
            {"params": other_params, "lr": train_cfg.lr},
        ],
        weight_decay=train_cfg.weight_decay,
        betas=(0.9, 0.95),
    )

    def lr_lambda(step: int) -> float:
        if step < train_cfg.warmup_steps:
            return float(step + 1) / float(max(1, train_cfg.warmup_steps))
        prog = float(step - train_cfg.warmup_steps) / float(max(1, train_cfg.steps - train_cfg.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    rng = np.random.default_rng(train_cfg.seed + 1000)
    use_amp = device.type == "cuda" and train_cfg.use_bf16
    loss_curve: list[dict[str, float]] = []
    t_start = time.perf_counter()
    dt_t = 1.0 / float(teacher_steps)

    for step in range(1, train_cfg.steps + 1):
        imgs, states, actions, pad = _sample_window_batch(
            ds, valid_anchors, train_cfg.batch_size, student.config.n_obs_steps, student.config.horizon, rng, device
        )
        b = actions.shape[0]
        x0 = torch.randn((b, student.config.horizon, student.config.action_dim), device=device)

        # Generate deterministic rectified target coupling (x0, a1_teacher) from frozen teacher
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            cond_t = teacher.encode_observations(imgs, states, training=False)
            x_cur = x0.to(cond_t.dtype)
            for i in range(teacher_steps):
                t_vec = torch.full((b,), i * dt_t, device=device, dtype=cond_t.dtype)
                x_cur = x_cur + dt_t * teacher.predict_velocity(x_cur, t_vec, cond_t)
            a1_rect = x_cur.to(torch.float32).clamp(-1.05, 1.05)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            # Sample hybrid flow time covering [0, 1] including exact t=0 boundary
            u = torch.randn(b, device=device) * student.config.logit_normal_std + student.config.logit_normal_mean
            t_ln = torch.sigmoid(u)
            t_uni = torch.rand(b, device=device)
            # 40% uniform / 60% logit-normal in Stage 2 Reflow for razor-sharp 1-NFE t=0 accuracy
            t = torch.where(torch.rand(b, device=device) < 0.4, t_uni, t_ln).clamp(1e-4, 1.0 - 1e-4)
            t_view = t.view(b, 1, 1)

            x_t = (1.0 - t_view) * x0 + t_view * a1_rect
            target_v = a1_rect - x0
            cond_s = student.encode_observations(imgs, states, training=True)
            pred_v = student.predict_velocity(x_t, t, cond_s)

            reflow_loss = F.mse_loss(pred_v, target_v)
            vel_loss = F.mse_loss(pred_v[:, 1:] - pred_v[:, :-1], target_v[:, 1:] - target_v[:, :-1])
            loss = reflow_loss + student.config.vel_consistency_weight * vel_loss

            if real_anchor_weight > 0.0:
                a1_real = student.normalize_action(actions)
                x0_r = torch.randn_like(a1_real)
                x_tr = (1.0 - t_view) * x0_r + t_view * a1_real
                pred_vr = student.predict_velocity(x_tr, t, cond_s)
                loss = (1.0 - real_anchor_weight) * loss + real_anchor_weight * F.mse_loss(pred_vr, a1_real - x0_r)

        loss.backward()
        if train_cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(student.parameters(), train_cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        decay = min(train_cfg.ema_decay, (1.0 + step) / (10.0 + step)) if step < 200 else train_cfg.ema_decay
        with torch.no_grad():
            for p_e, p_c in zip(ema_student.parameters(), student.parameters(), strict=True):
                p_e.lerp_(p_c, 1.0 - decay)
            for b_e, b_c in zip(ema_student.buffers(), student.buffers(), strict=True):
                b_e.copy_(b_c)

        if step == 1 or step % train_cfg.log_freq == 0 or step == train_cfg.steps:
            el = time.perf_counter() - t_start
            mem_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
            rec = {
                "step": step,
                "loss": round(float(loss.item()), 5),
                "reflow_loss": round(float(reflow_loss.item()), 5),
                "vel_loss": round(float(vel_loss.item()), 5),
                "steps_per_s": round(step / max(el, 1e-6), 2),
                "mem_gb": round(mem_gb, 3),
            }
            loss_curve.append(rec)
            print(
                f"  [CoFlow-2R Reflow {step:5d}/{train_cfg.steps}] "
                f"loss={rec['loss']:.4f} (reflow={rec['reflow_loss']:.4f}, vel={rec['vel_loss']:.4f}) "
                f"{rec['steps_per_s']:.1f} step/s mem={rec['mem_gb']:.2f}GB",
                flush=True,
            )

    wall_s = time.perf_counter() - t_start
    out_dir = Path(output_dir)
    ckpt_dir = ema_student.save_pretrained(out_dir / "ema_checkpoint")
    meta = {
        "n_params": sum(p.numel() for p in ema_student.parameters()),
        "stage": "reflow_2r",
        "teacher_ckpt": str(teacher_ckpt),
        "teacher_steps": teacher_steps,
        "train_wall_seconds": round(wall_s, 2),
        "peak_train_mem_gb": max((p["mem_gb"] for p in loss_curve), default=0.0),
        "final_loss": loss_curve[-1]["loss"] if loss_curve else None,
        "loss_curve": loss_curve,
        "checkpoint_dir": str(ckpt_dir),
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ema_student, meta


def _extract_success(info: dict[str, Any]) -> bool:
    if "final_info" in info:
        fi = info["final_info"]
        if isinstance(fi, dict):
            v = fi.get("is_success", False)
            return bool(v[0]) if hasattr(v, "__len__") else bool(v)
        if isinstance(fi, (list, tuple, np.ndarray)) and len(fi) > 0 and isinstance(fi[0], dict):
            return bool(fi[0].get("is_success", False))
    if "is_success" in info:
        v = info["is_success"]
        return bool(v[0]) if hasattr(v, "__len__") else bool(v)
    return False


@torch.inference_mode()
def evaluate_coflow_env(
    policy: CoFlowPolicy,
    infer_cfg: CoFlowInferConfig,
    *,
    env_type: str,
    env_task: str,
    experiment_name: str,
    seeds: list[int],
    n_episodes: int,
    data_fraction: float = 1.0,
    policy_source: str = "coflow_local",
    resize_hw: tuple[int, int] | None = None,
    output_dir: Path | None = None,
    max_failure_videos: int = 3,
    save_success_videos: int = 1,
) -> list[SeedEvalMetrics]:
    """Closed-loop multi-seed evaluation of CoFlowPolicy + CoFlow-Infer on PushT or ALOHA-Sim."""
    from lerobot.envs import close_envs, make_env, make_env_config
    from lerobot.utils.io_utils import write_video
    from lerobot.utils.random_utils import set_seed

    device = next(policy.parameters()).device
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    policy.eval()

    env_cfg = make_env_config(env_type, task=env_task)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    tg, group = next(iter(envs.items()))
    tid, env = next(iter(group.items()))
    fps = int(env.unwrapped.metadata.get("render_fps", env_cfg.fps or 10))
    max_steps = int(env.call("_max_episode_steps")[0])

    controller = CoFlowWrapper(policy, infer_cfg)
    seed_metrics_list: list[SeedEvalMetrics] = []
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M%S")

    try:
        for seed in seeds:
            set_seed(seed)
            profiler = InferenceProfiler(device=str(device))
            profiler.reset_peak_memory()
            controller.clear_diagnostics()

            ep_results: list[EpisodeResult] = []
            saved_fail = 0
            saved_succ = 0
            t0 = time.perf_counter()

            for ep_i in range(n_episodes):
                ep_seed = seed + ep_i
                controller.reset()
                obs, _ = env.reset(seed=[ep_seed])
                frames: list[np.ndarray] = []
                capture = output_dir is not None and (
                    saved_fail < max_failure_videos or saved_succ < save_success_videos
                )
                if capture:
                    fr = env.call("render")[0]
                    if fr is not None:
                        frames.append(fr)

                done = False
                step = 0
                sum_r = 0.0
                max_r = float("-inf")
                succ = False

                while not done and step < max_steps:
                    # Extract image and state from raw gymnasium/lerobot obs
                    if "observation.image" in obs:
                        raw_img = obs["observation.image"][0]
                    elif "observation.images.top" in obs:
                        raw_img = obs["observation.images.top"][0]
                    elif "pixels" in obs:
                        px = obs["pixels"]
                        raw_img = px["top"][0] if isinstance(px, dict) else px[0]
                    else:
                        raise KeyError(f"Unexpected obs keys: {list(obs.keys())}")

                    if raw_img.ndim == 3 and raw_img.shape[0] == 3 and raw_img.shape[2] != 3:
                        raw_img_hwc = np.transpose(raw_img, (1, 2, 0))
                    else:
                        raw_img_hwc = raw_img

                    if resize_hw is not None and (
                        raw_img_hwc.shape[0] != resize_hw[0] or raw_img_hwc.shape[1] != resize_hw[1]
                    ):
                        raw_img_hwc = cv2.resize(
                            raw_img_hwc, (resize_hw[1], resize_hw[0]), interpolation=cv2.INTER_AREA
                        )

                    img_t = (
                        torch.from_numpy(np.ascontiguousarray(raw_img_hwc))
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(device=device, dtype=torch.float32)
                    )
                    if img_t.max() > 1.5:
                        img_t = img_t / 255.0

                    raw_state = obs.get("observation.state", obs.get("agent_pos"))
                    state_t = torch.from_numpy(np.asarray(raw_state[0], dtype=np.float32)).unsqueeze(0).to(device)

                    with (
                        torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")),
                        profiler,
                    ):
                        act_t = controller.select_action(img_t, state=state_t)

                    act_np = act_t.to("cpu", dtype=torch.float32).numpy()
                    obs, reward, terminated, truncated, info = env.step(act_np)
                    if capture:
                        fr = env.call("render")[0]
                        if fr is not None:
                            frames.append(fr)

                    rv = float(reward[0])
                    sum_r += rv
                    if rv > max_r:
                        max_r = rv
                    if _extract_success(info):
                        succ = True
                    done = bool(terminated[0] or truncated[0])
                    step += 1

                if max_r == float("-inf"):
                    max_r = 0.0

                vpath_str: str | None = None
                if output_dir is not None and frames:
                    if not succ and saved_fail < max_failure_videos:
                        vd = output_dir / f"seed_{seed}" / "videos" / "failures"
                        vd.mkdir(parents=True, exist_ok=True)
                        vp = vd / f"{tg}_ep{ep_i:03d}_s{ep_seed}.mp4"
                        write_video(str(vp), np.stack(frames, axis=0), fps)
                        vpath_str = str(vp)
                        saved_fail += 1
                    elif succ and saved_succ < save_success_videos:
                        vd = output_dir / f"seed_{seed}" / "videos" / "success"
                        vd.mkdir(parents=True, exist_ok=True)
                        vp = vd / f"{tg}_ep{ep_i:03d}_s{ep_seed}.mp4"
                        write_video(str(vp), np.stack(frames, axis=0), fps)
                        vpath_str = str(vp)
                        saved_succ += 1

                ep_results.append(
                    EpisodeResult(
                        episode_idx=ep_i,
                        seed=ep_seed,
                        success=succ,
                        sum_reward=sum_r,
                        max_reward=max_r,
                        steps=step,
                        video_path=vpath_str,
                    )
                )

            wall_s = time.perf_counter() - t0
            lat = profiler.summarize()
            peak_vram = profiler.peak_vram_mb()
            diag = controller.diagnostics_summary()

            sm = SeedEvalMetrics(
                run_id=f"{experiment_name}_s{seed}_{stamp}",
                experiment_name=experiment_name,
                tier="tier1",
                policy_family="coflow",
                policy_source=policy_source,
                env_type=env_type,
                env_task=env_task,
                mode="benchmark",
                seed=seed,
                data_fraction=data_fraction,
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
                peak_vram_mb=peak_vram,
                device_name=device_name,
                eval_wall_seconds=wall_s,
                timestamp_utc=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                failure_episodes=[e.episode_idx for e in ep_results if not e.success],
                episodes=ep_results,
                policy_overrides={
                    "num_candidates": infer_cfg.num_candidates,
                    "h_nom": infer_cfg.h_nom,
                    "h_min": infer_cfg.h_min,
                    "h_max": infer_cfg.h_max,
                    "adaptive_horizon": infer_cfg.adaptive_horizon,
                    "blend_steps": infer_cfg.blend_steps,
                    "num_steps": infer_cfg.num_steps,
                    **diag,
                },
            )
            print(
                f"  [{experiment_name} s={seed}] SR={sm.success_rate*100:.1f}% "
                f"MaxR={sm.mean_max_reward:.3f} p50={sm.latency_p50_ms:.2f}ms "
                f"p95={sm.latency_p95_ms:.2f}ms Hz={sm.control_hz:.1f} "
                f"VRAM={sm.peak_vram_mb:.1f}MB diag={ {k: round(v, 4) for k, v in diag.items()} }",
                flush=True,
            )
            seed_metrics_list.append(sm)
    finally:
        close_envs(envs)

    return seed_metrics_list
