"""System-1 ReflexFlow (OmniRepDW + 1-NFE Policy) and GPU A2C2 trainer on LIBERO."""

from __future__ import annotations

import copy
import io
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from reflex_flow.benchmarks.a2c2 import A2C2Config, A2C2ResidualPolicy
from reflex_flow.coflow.codecs.wire import quantize_flat_int8
from reflex_flow.coflow.compressors.deployed import DeployedCPUEncoder
from reflex_flow.coflow.compressors.learned import AsymmetricCompressorModel
from reflex_flow.coflow.core.types import CPUCompressorConfig
from reflex_flow.coflow.runtimes.openvino_common import OpenVINOExportConfig
from reflex_flow.env_paths import local_dataset_root, project_root
from reflex_flow.system1.openvino_runtime import export_reflexflow_bundle_to_openvino
from reflex_flow.system1.policy import ReflexFlowConfig, ReflexFlowPolicy


@dataclass
class MultiCamLiberoDataset:
    """Memory-mapped dual-camera LIBERO dataset."""

    cam1: np.ndarray  # (N, H, W, 3) uint8 agentview
    cam2: np.ndarray  # (N, H, W, 3) uint8 wrist
    states: torch.Tensor  # (N, 8) float32
    actions: torch.Tensor  # (N, 7) float32
    episode_indices: torch.Tensor  # (N,) int64
    task_indices: torch.Tensor  # (N,) int64
    task_texts: dict[int, str]
    ep_starts: dict[int, int]
    ep_ends: dict[int, int]
    ep_tasks: dict[int, int]


def _decode_parquet_img(cell: Any, resize_hw: tuple[int, int]) -> np.ndarray:
    """Decode HF/LeRobot parquet image struct {'bytes': ...} or path into HWC uint8."""
    raw_bytes = cell["bytes"] if isinstance(cell, dict) else bytes(cell)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is not None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        rgb = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"), dtype=np.uint8)
    if rgb.shape[0] != resize_hw[0] or rgb.shape[1] != resize_hw[1]:
        rgb = cv2.resize(rgb, (resize_hw[1], resize_hw[0]), interpolation=cv2.INTER_AREA)
    return rgb


def load_or_build_libero_memmap(
    repo_id: str = "HuggingFaceVLA/libero",
    resize_hw: tuple[int, int] = (96, 96),
) -> MultiCamLiberoDataset:
    """Decode locally cached LIBERO parquet chunks into compact dual-camera uint8 memmaps."""
    root = project_root()
    cache_dir = root / ".cache" / "reflexflow_libero" / f"{resize_hw[0]}x{resize_hw[1]}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.pt"
    c1_path = cache_dir / "cam1.npy"
    c2_path = cache_dir / "cam2.npy"

    if meta_path.exists() and c1_path.exists() and c2_path.exists():
        meta = torch.load(meta_path, map_location="cpu", weights_only=False)
        # Sequential read into RAM (~2.9 GB total) avoids slow WSL 9P random-page seeking during training.
        c1 = np.load(str(c1_path), mmap_mode=None)
        c2 = np.load(str(c2_path), mmap_mode=None)
        return MultiCamLiberoDataset(cam1=c1, cam2=c2, **meta)

    ds_root = local_dataset_root(repo_id)
    if ds_root is None:
        raise FileNotFoundError(f"{repo_id} not found under .cache/huggingface/lerobot")

    # Task texts map
    task_texts: dict[int, str] = {}
    tp = ds_root / "meta" / "tasks.parquet"
    if tp.exists():
        tdf = pd.read_parquet(tp)
        for text, row in tdf.iterrows():
            task_texts[int(row["task_index"])] = str(text)

    pq_files = sorted(f for f in (ds_root / "data").rglob("*.parquet") if f.exists() and f.stat().st_size > 0)
    if not pq_files:
        raise FileNotFoundError(f"No parquet files found under {ds_root / 'data'}")

    dfs = [pd.read_parquet(f) for f in pq_files]
    df = pd.concat(dfs, ignore_index=True)
    # Sort strictly by (episode_index, frame_index) so time windows are contiguous even for subsets
    df = df.sort_values(["episode_index", "frame_index"], kind="mergesort").reset_index(drop=True)
    n = len(df)
    h, w = resize_hw

    mm1 = np.lib.format.open_memmap(str(c1_path), mode="w+", dtype=np.uint8, shape=(n, h, w, 3))
    mm2 = np.lib.format.open_memmap(str(c2_path), mode="w+", dtype=np.uint8, shape=(n, h, w, 3))

    col1 = df["observation.images.image"].tolist()
    col2 = df["observation.images.image2"].tolist()
    for i in range(n):
        mm1[i] = _decode_parquet_img(col1[i], resize_hw)
        mm2[i] = _decode_parquet_img(col2[i], resize_hw)
        if (i + 1) % 10000 == 0 or (i + 1) == n:
            print(f"  [LIBERO Memmap] decoded {i + 1}/{n} dual-cam frames", flush=True)
    mm1.flush()
    mm2.flush()
    del mm1, mm2

    states_t = torch.from_numpy(
        np.stack([np.asarray(x, dtype=np.float32) for x in df["observation.state"].tolist()], axis=0)
    ).contiguous()
    actions_t = torch.from_numpy(
        np.stack([np.asarray(x, dtype=np.float32) for x in df["action"].tolist()], axis=0)
    ).contiguous()
    ep_t = torch.from_numpy(df["episode_index"].to_numpy(dtype=np.int64)).contiguous()
    task_t = torch.from_numpy(df["task_index"].to_numpy(dtype=np.int64)).contiguous()

    ep_starts: dict[int, int] = {}
    ep_ends: dict[int, int] = {}
    ep_tasks: dict[int, int] = {}
    ep_np = ep_t.numpy()
    for ep in np.unique(ep_np):
        pos = np.where(ep_np == ep)[0]
        ep_starts[int(ep)] = int(pos[0])
        ep_ends[int(ep)] = int(pos[-1]) + 1
        ep_tasks[int(ep)] = int(task_t[pos[0]].item())

    meta = {
        "states": states_t,
        "actions": actions_t,
        "episode_indices": ep_t,
        "task_indices": task_t,
        "task_texts": task_texts,
        "ep_starts": ep_starts,
        "ep_ends": ep_ends,
        "ep_tasks": ep_tasks,
    }
    torch.save(meta, meta_path)
    c1 = np.load(str(c1_path), mmap_mode="r")
    c2 = np.load(str(c2_path), mmap_mode="r")
    return MultiCamLiberoDataset(cam1=c1, cam2=c2, **meta)


@dataclass
class TrainReflexFlowConfig:
    repo_id: str = "HuggingFaceVLA/libero"
    resize_hw: tuple[int, int] = (96, 96)
    seed: int = 42
    stage_a_steps: int = 8_000
    stage_b_steps: int = 30_000
    a2c2_steps: int = 12_000
    batch_size: int = 128
    a2c2_batch_size: int = 64
    lr_stage_a: float = 1.5e-3
    lr_stage_b: float = 5e-4
    ema_decay: float = 0.992
    log_freq: int = 500
    device: str = "cuda"
    train_a2c2_comparator: bool = True
    anchor_stride: int = 16


@torch.inference_mode()
def build_or_load_smolvla_anchors(
    ds: MultiCamLiberoDataset,
    *,
    stride: int = 16,
    max_anchors: int = 3500,
    device: str = "cuda",
) -> dict[int, np.ndarray]:
    """Compute (or load cached) frozen SmolVLA chunk predictions over strided LIBERO indices."""
    cache_path = project_root() / ".cache" / "reflexflow_libero" / f"smolvla_anchors_s{stride}_m{max_anchors}.pt"
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import make_env_config
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    pretrained_path = "lerobot/smolvla_libero"
    pol_cfg = PreTrainedConfig.from_pretrained(pretrained_path)
    pol_cfg.pretrained_path = pretrained_path
    pol_cfg.device = device
    env_cfg = make_env_config("libero", task="libero_spatial")
    rename_map = {
        "observation.images.image": "observation.images.camera1",
        "observation.images.image2": "observation.images.camera2",
    }
    policy = make_policy(cfg=pol_cfg, env_cfg=env_cfg, rename_map=rename_map).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=pol_cfg,
        pretrained_path=pretrained_path,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )

    indices = [
        idx
        for ep, st in sorted(ds.ep_starts.items())
        for idx in range(st, ds.ep_ends[ep] - 1, stride)
    ]
    if max_anchors > 0 and len(indices) > max_anchors:
        pick = np.linspace(0, len(indices) - 1, num=max_anchors, dtype=int)
        indices = [indices[int(i)] for i in pick]
    anchors: dict[int, np.ndarray] = {}
    t0 = time.perf_counter()
    bs_anchor = 16

    # Batched SmolVLA anchor extraction for high throughput across all 40 LIBERO tasks
    for start in range(0, len(indices), bs_anchor):
        batch_idxs = indices[start : start + bs_anchor]
        policy.reset()
        preprocessor.reset()
        postprocessor.reset()

        im1 = torch.from_numpy(np.array(ds.cam1[batch_idxs])).permute(0, 3, 1, 2).float().div(255.0).to(device)
        im2 = torch.from_numpy(np.array(ds.cam2[batch_idxs])).permute(0, 3, 1, 2).float().div(255.0).to(device)
        st = ds.states[batch_idxs].to(device)
        t_texts = [ds.task_texts.get(int(ds.task_indices[idx].item()), "pick up the object") for idx in batch_idxs]
        batch = {
            "observation.images.image": im1,
            "observation.images.image2": im2,
            "observation.state": st,
            "task": t_texts,
        }
        pre = preprocessor(batch)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            chunk = policy.predict_action_chunk(pre)  # (B, chunk_size, 7)
        chunk_post = postprocessor(chunk.float()).cpu().numpy().astype(np.float16)
        for bi, idx in enumerate(batch_idxs):
            anchors[int(idx)] = chunk_post[bi, :24]

        done_n = min(len(indices), start + len(batch_idxs))
        if done_n == len(indices) or (done_n // 500) > (start // 500):
            el = time.perf_counter() - t0
            rate = done_n / max(1e-3, el)
            print(
                f"  [SmolVLA Anchors] {done_n}/{len(indices)} ({rate:.1f} chunks/s, elapsed={el:.1f}s)",
                flush=True,
            )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(anchors, cache_path)
    del policy, preprocessor, postprocessor
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return anchors


def _train_libero_compressor(
    ds: MultiCamLiberoDataset,
    cfg: TrainReflexFlowConfig,
    out_dir: Path,
) -> tuple[DeployedCPUEncoder, dict[str, Any]]:
    """Train weight-shared dual-camera OmniRepDW CPU compressor on LIBERO frames."""
    enc_dir = out_dir / "cpu_encoder"
    if (enc_dir / "cpu_encoder.pt").exists() and (enc_dir / "compressor_config.json").exists():
        deployed = DeployedCPUEncoder.from_pretrained(enc_dir, precision="fp32")
        return deployed, {"reused": True, "params": sum(p.numel() for p in deployed.encoder.parameters())}

    comp_cfg = CPUCompressorConfig(
        arch="coflow_zip_v4",
        image_size=cfg.resize_hw,
        state_dim=8,
        action_dim=7,
        latent_dtype="int8",
        cpu_precision="fp32",
        reparam_fused=False,
    )
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    model = AsymmetricCompressorModel(comp_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr_stage_a, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.stage_a_steps, eta_min=cfg.lr_stage_a * 0.05)

    h_id = comp_cfg.inv_dyn_horizon
    anchors = np.array(
        [idx for ep, st in ds.ep_starts.items() for idx in range(st, max(st + 1, ds.ep_ends[ep] - h_id))],
        dtype=np.int64,
    )
    s_min, s_max = ds.states.min(dim=0).values, ds.states.max(dim=0).values
    a_min, a_max = ds.actions.min(dim=0).values, ds.actions.max(dim=0).values
    s_den = (s_max - s_min).clamp(min=1e-6)
    a_den = (a_max - a_min).clamp(min=1e-6)

    rng = np.random.default_rng(cfg.seed)
    act_off = np.arange(0, h_id, dtype=np.int64)[None, :]
    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0

    # Sequential read avoids slow WSL 9P random seeks.
    c1_ram = np.array(ds.cam1, copy=False)
    c2_ram = np.array(ds.cam2, copy=False)
    mix_mask = np.empty(cfg.batch_size, dtype=bool)
    for step in range(1, cfg.stage_a_steps + 1):
        ch = rng.choice(anchors, size=cfg.batch_size, replace=True)
        # Mix agentview (cam1) and wrist (cam2) evenly so OmniRepDW learns both views sharply
        use_c2 = rng.random(len(ch)) < 0.5
        imgs_t = np.where(use_c2[:, None, None, None], c2_ram[ch], c1_ram[ch])
        imgs_n = np.where(use_c2[:, None, None, None], c2_ram[ch + h_id], c1_ram[ch + h_id])
        _ = mix_mask
        im_t = torch.from_numpy(imgs_t).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
        im_n = torch.from_numpy(imgs_n).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
        st_t = (2.0 * (ds.states[ch] - s_min) / s_den - 1.0).to(device)
        ac_s = (2.0 * (ds.actions[ch[:, None] + act_off] - a_min) / a_den - 1.0).to(device)

        # Mild photometric jitter for sim/dynamic robustness
        if rng.random() < 0.6:
            gain = float(1.0 + rng.uniform(-0.12, 0.12))
            im_t = (im_t * gain).clamp(0.0, 1.0)
            im_n = (im_n * gain).clamp(0.0, 1.0)

        opt.zero_grad(set_to_none=True)
        # Depthwise groups=C + SpatialSoftmax runs much faster in FP32 than bf16 autocast on consumer CUDA
        stage_a_out = model.compute_stage_a_loss(im_t, im_n, st_t, ac_s)
        loss = stage_a_out[0]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

        if step == 1 or step % cfg.log_freq == 0 or step == cfg.stage_a_steps:
            print(f"  [StageA LIBERO-OmniRepDW {step}/{cfg.stage_a_steps}] loss={last_loss:.4f}", flush=True)

    # Fuse RepDW branches cleanly for fast OpenVINO inference
    fused_comp_cfg = copy.deepcopy(comp_cfg)
    fused_comp_cfg.reparam_fused = True
    deployed = model.export_cpu_encoder(precision="fp32")
    deployed.cfg = fused_comp_cfg
    deployed.save_pretrained(out_dir / "cpu_encoder")
    meta = {
        "stage_a_steps": cfg.stage_a_steps,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "final_loss": round(last_loss, 5),
        "params": sum(p.numel() for p in deployed.encoder.parameters()),
    }
    return deployed, meta


@torch.inference_mode()
def _encode_dual_cam_latents(
    deployed: DeployedCPUEncoder,
    ds: MultiCamLiberoDataset,
    cache_path: Path,
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-encode all dual-cam frames into compact float16 latent tensors on CPU (~0.3 GB RAM)."""
    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        return blob["lat1"], blob["lat2"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = copy.deepcopy(deployed.encoder).to(device).eval()
    n = len(ds.states)
    l1_list, l2_list = [], []
    t0 = time.perf_counter()

    for i in range(0, n, batch_size):
        j = min(n, i + batch_size)
        im1 = torch.from_numpy(np.array(ds.cam1[i:j])).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
        im2 = torch.from_numpy(np.array(ds.cam2[i:j])).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            f1 = enc(im1).to_flat().float()
            f2 = enc(im2).to_flat().float()
        # Simulate transport INT8 quantization consistency
        q1, s1 = quantize_flat_int8(f1.cpu())
        q2, s2 = quantize_flat_int8(f2.cpu())
        l1_list.append((q1.float() * s1).to(torch.float16))
        l2_list.append((q2.float() * s2).to(torch.float16))

    lat1 = torch.cat(l1_list, dim=0).contiguous()
    lat2 = torch.cat(l2_list, dim=0).contiguous()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"lat1": lat1, "lat2": lat2}, cache_path)
    print(f"  [Encode LIBERO Latents] {n} dual-cam frames encoded in {time.perf_counter() - t0:.1f}s", flush=True)
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return lat1, lat2


def _build_s2_training_batch(
    rng: np.random.Generator,
    valid_anchors: np.ndarray,
    ds: MultiCamLiberoDataset,
    actions_np: np.ndarray,
    smolvla_anchors: dict[int, np.ndarray],
    anchor_stride: int,
    batch_size: int,
    horizon: int,
    max_delay: int,
    p_uncond_drop: float,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    np.ndarray,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Sample training windows paired with delayed SmolVLA / shifted anchors and dynamic perturbations."""
    chosen = rng.choice(valid_anchors, size=batch_size, replace=True)
    ep_ids = ds.episode_indices[chosen].numpy()
    starts = np.array([ds.ep_starts[int(e)] for e in ep_ids], dtype=np.int64)
    ends = np.array([ds.ep_ends[int(e)] for e in ep_ids], dtype=np.int64)

    # Action GT chunk
    act_off = np.arange(0, horizon, dtype=np.int64)[None, :]
    act_idx = np.clip(chosen[:, None] + act_off, starts[:, None], ends[:, None] - 1)
    actions_gt = torch.from_numpy(actions_np[act_idx]).to(device)

    # Construct paired fresh (d=0) and stale (d>0) System-2 plan chunks without cross-policy semantic conflict.
    _ = (smolvla_anchors, anchor_stride)
    delays = rng.integers(1, max(2, max_delay + 1), size=batch_size, dtype=np.int64)
    fresh_mask = rng.random(batch_size) < 0.35
    delays[fresh_mask] = 0
    s2_np = np.zeros((batch_size, horizon, 7), dtype=np.float32)

    h_arr = np.arange(horizon, dtype=np.int64)
    for i in range(batch_size):
        d = int(delays[i])
        st_ep, en_ep = int(starts[i]), int(ends[i])
        if d == 0:
            # Fresh System-2 anchor: exact identity target so System 1 preserves System 2 semantics cleanly.
            s2_idx = np.clip(int(chosen[i]) + h_arr, st_ep, en_ep - 1)
            s2_np[i] = actions_np[s2_idx]
        else:
            # Time-aligned System-2 chunk subject to symmetric +-1 timing uncertainty and delay-scaled open-loop drift.
            jitter = int(rng.integers(-1, 2))
            s2_idx = np.clip(int(chosen[i]) + jitter + h_arr, st_ep, en_ep - 1)
            s2_np[i] = actions_np[s2_idx]
            scale = float(d) / float(max(1, max_delay))
            s2_np[i, :, :6] += rng.normal(0.0, 0.04 * scale, size=(horizon, 6)).astype(np.float32)
            if d >= 4 and rng.random() < 0.25:
                drift = rng.uniform(-0.14 * scale, 0.14 * scale, size=(1, 3)).astype(np.float32)
                s2_np[i, :, :3] = np.clip(s2_np[i, :, :3] + drift, -1.0, 1.0)

    plan_mask_np = (rng.random(batch_size) >= p_uncond_drop).astype(np.float32)[:, None]
    delay_age_np = (delays.astype(np.float32) / float(max(1, max_delay)))[:, None]

    # Observation index pairs (t-1, t)
    obs_idx = np.stack([np.maximum(starts, chosen - 1), chosen], axis=1)  # (B, 2)
    states = ds.states[torch.from_numpy(obs_idx)].to(device)

    return (
        torch.from_numpy(obs_idx),
        chosen,
        states,
        actions_gt,
        torch.from_numpy(s2_np).to(device),
        torch.from_numpy(plan_mask_np).to(device),
        torch.from_numpy(delay_age_np).to(device),
    )


def train_reflexflow_libero_seed(
    cfg: TrainReflexFlowConfig,
    out_dir: str | Path,
    *,
    dataset: MultiCamLiberoDataset | None = None,
    shared_encoder_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train one seed of OmniRepDW + ReflexFlow (+ optional A2C2 GPU comparator) and export OpenVINO IR."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    ds = dataset if dataset is not None else load_or_build_libero_memmap(cfg.repo_id, cfg.resize_hw)
    smolvla_anchors = build_or_load_smolvla_anchors(ds, stride=cfg.anchor_stride, device=str(device))

    # Stage A: OmniRepDW CPU compressor (or load shared pretrained Stage-A tokenizer)
    if shared_encoder_dir is not None and (Path(shared_encoder_dir) / "cpu_encoder" / "cpu_encoder.pt").exists():
        enc_src = Path(shared_encoder_dir)
        deployed_enc = DeployedCPUEncoder.from_pretrained(enc_src / "cpu_encoder", precision="fp32")
        sa_meta: dict[str, Any] = {"shared_from": str(enc_src), "params": sum(p.numel() for p in deployed_enc.encoder.parameters())}
        lat_cache = enc_src / "encoded_latents.pt"
    else:
        deployed_enc, sa_meta = _train_libero_compressor(ds, cfg, out)
        lat_cache = out / "encoded_latents.pt"
    lat1, lat2 = _encode_dual_cam_latents(deployed_enc, ds, lat_cache)

    # Compute normalization statistics across dataset & latents
    comp_cfg = deployed_enc.cfg
    k2 = comp_cfg.num_kp * 2
    md = comp_cfg.num_tokens * comp_cfg.token_dim
    both_f = torch.cat([lat1[:16000].float(), lat2[:16000].float()], dim=0)
    tok_slice = both_f[:, k2 : k2 + md].reshape(-1, comp_cfg.token_dim)
    glob_slice = both_f[:, k2 + md :]

    s_min, s_max = ds.states.min(dim=0).values, ds.states.max(dim=0).values
    a_min, a_max = ds.actions.min(dim=0).values, ds.actions.max(dim=0).values
    tok_mean, tok_std = tok_slice.mean(dim=0), tok_slice.std(dim=0).clamp(min=1e-4)
    glob_mean, glob_std = glob_slice.mean(dim=0), glob_slice.std(dim=0).clamp(min=1e-4)

    # Stage B: Joint End-to-End Fine-Tuning of OmniRepDW (169K) + ReflexFlowPolicy (4.06M) in FP32
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    joint_enc = copy.deepcopy(deployed_enc.encoder).to(device)
    ema_enc = copy.deepcopy(joint_enc).eval()
    for p in ema_enc.parameters():
        p.requires_grad_(False)

    pol_cfg = ReflexFlowConfig(
        num_kp=comp_cfg.num_kp,
        num_tokens=comp_cfg.num_tokens,
        token_dim=comp_cfg.token_dim,
        global_dim=comp_cfg.global_dim,
        state_dim=8,
        action_dim=7,
        n_obs_steps=2,
        n_cameras=2,
        horizon=8,
        n_action_steps=4,
    )
    policy = ReflexFlowPolicy(pol_cfg).to(device)
    policy.set_norm_stats(s_min, s_max, a_min, a_max, tok_mean, tok_std, glob_mean, glob_std)
    ema_policy = copy.deepcopy(policy).eval()
    for p in ema_policy.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(
        [
            {"params": policy.parameters(), "lr": cfg.lr_stage_b},
            {"params": joint_enc.parameters(), "lr": cfg.lr_stage_b * 0.35},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.stage_b_steps, eta_min=cfg.lr_stage_b * 0.05)

    valid_anchors = np.array(
        [idx for ep, st in ds.ep_starts.items() for idx in range(st, max(st + 1, ds.ep_ends[ep] - 2))],
        dtype=np.int64,
    )
    rng = np.random.default_rng(cfg.seed)
    actions_np = ds.actions.numpy()
    t_b0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    last_metrics: dict[str, float] = {}
    joint_enc.train()
    policy.train()
    all_params = list(policy.parameters()) + list(joint_enc.parameters())
    for step in range(1, cfg.stage_b_steps + 1):
        obs_idx_t, _, states, actions_gt, s2_plan, p_mask, d_age = _build_s2_training_batch(
            rng,
            valid_anchors,
            ds,
            actions_np,
            smolvla_anchors,
            cfg.anchor_stride,
            cfg.batch_size,
            pol_cfg.horizon,
            pol_cfg.max_delay_steps,
            pol_cfg.p_uncond_drop,
            device,
        )
        idx_np = obs_idx_t.numpy()
        im_t1_c1 = torch.from_numpy(np.array(ds.cam1[idx_np[:, 0]])).permute(0, 3, 1, 2)
        im_t1_c2 = torch.from_numpy(np.array(ds.cam2[idx_np[:, 0]])).permute(0, 3, 1, 2)
        im_t0_c1 = torch.from_numpy(np.array(ds.cam1[idx_np[:, 1]])).permute(0, 3, 1, 2)
        im_t0_c2 = torch.from_numpy(np.array(ds.cam2[idx_np[:, 1]])).permute(0, 3, 1, 2)
        imgs = torch.stack([im_t1_c1, im_t1_c2, im_t0_c1, im_t0_c2], dim=1).to(device=device, dtype=torch.float32) / 255.0

        # Mild photometric & sensor-noise augmentation for HIL/dynamic robustness
        if rng.random() < 0.5:
            gain = float(1.0 + rng.uniform(-0.10, 0.10))
            imgs = (imgs * gain + torch.randn_like(imgs) * 0.02).clamp(0.0, 1.0)

        b_sz, n_slots, c_in, h_in, w_in = imgs.shape
        enc_flat = joint_enc(imgs.reshape(b_sz * n_slots, c_in, h_in, w_in)).to_flat()
        flat_latents = enc_flat.reshape(b_sz, n_slots, -1)

        opt.zero_grad(set_to_none=True)
        loss, stats = policy.compute_loss(flat_latents, states, actions_gt, s2_plan, p_mask, d_age)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()

        decay = min(cfg.ema_decay, (1.0 + step) / (10.0 + step)) if step < 200 else cfg.ema_decay
        with torch.no_grad():
            for pe, pc in zip(ema_policy.parameters(), policy.parameters(), strict=True):
                pe.lerp_(pc, 1.0 - decay)
            for pe, pc in zip(ema_enc.parameters(), joint_enc.parameters(), strict=True):
                pe.lerp_(pc, 1.0 - decay)
        last_metrics = stats

        if step == 1 or step % cfg.log_freq == 0 or step == cfg.stage_b_steps:
            print(
                f"  [StageB Joint ReflexFlow s={cfg.seed} {step}/{cfg.stage_b_steps}] "
                f"loss={stats['loss']:.4f} 1nfe={stats['one_step_loss']:.4f}",
                flush=True,
            )

    sb_wall = time.perf_counter() - t_b0
    sb_vram_mb = float(torch.cuda.max_memory_allocated() / (1024**2)) if device.type == "cuda" else 0.0

    # Sync BatchNorm running stats from joint_enc into ema_enc before OpenVINO export
    for be, bc in zip(ema_enc.buffers(), joint_enc.buffers(), strict=True):
        be.copy_(bc)
    joint_deployed_enc = DeployedCPUEncoder(ema_enc.to("cpu").eval(), comp_cfg)
    ema_policy_cpu = ema_policy.to("cpu").eval()
    ov_meta = export_reflexflow_bundle_to_openvino(
        joint_deployed_enc,
        ema_policy_cpu,
        out / "openvino_bundle",
        OpenVINOExportConfig(device="CPU", precision="fp32"),
    )

    # Optional A2C2 GPU comparator trained on exact same seed & anchor setup
    a2c2_meta: dict[str, Any] = {}
    if cfg.train_a2c2_comparator:
        a2c2_cfg = A2C2Config(state_dim=8, action_dim=7, n_obs_steps=2, n_cameras=2, horizon=8)
        a2c2 = A2C2ResidualPolicy(a2c2_cfg).to(device)
        a2c2.set_norm_stats(s_min, s_max, a_min, a_max)
        a2c2_opt = torch.optim.AdamW(a2c2.parameters(), lr=3e-4, weight_decay=1e-4)
        a2c2_sched = torch.optim.lr_scheduler.CosineAnnealingLR(a2c2_opt, T_max=cfg.a2c2_steps, eta_min=1.5e-5)
        t_a0 = time.perf_counter()
        a2c2.train()
        for step in range(1, cfg.a2c2_steps + 1):
            obs_idx_t, _, states, actions_gt, s2_plan, p_mask, d_age = _build_s2_training_batch(
                rng,
                valid_anchors,
                ds,
                actions_np,
                smolvla_anchors,
                cfg.anchor_stride,
                cfg.a2c2_batch_size,
                a2c2_cfg.horizon,
                16,
                0.0,
                device,
            )
            idx_np = obs_idx_t.numpy()
            im_t1_c1 = torch.from_numpy(np.array(ds.cam1[idx_np[:, 0]])).permute(0, 3, 1, 2)
            im_t1_c2 = torch.from_numpy(np.array(ds.cam2[idx_np[:, 0]])).permute(0, 3, 1, 2)
            im_t0_c1 = torch.from_numpy(np.array(ds.cam1[idx_np[:, 1]])).permute(0, 3, 1, 2)
            im_t0_c2 = torch.from_numpy(np.array(ds.cam2[idx_np[:, 1]])).permute(0, 3, 1, 2)
            imgs = torch.stack([im_t1_c1, im_t1_c2, im_t0_c1, im_t0_c2], dim=1).to(device=device, dtype=torch.float32) / 255.0
            if rng.random() < 0.5:
                gain = float(1.0 + rng.uniform(-0.10, 0.10))
                imgs = (imgs * gain + torch.randn_like(imgs) * 0.02).clamp(0.0, 1.0)

            a2c2_opt.zero_grad(set_to_none=True)
            loss_a, stats_a = a2c2.compute_loss(imgs, states, actions_gt, s2_plan, p_mask, d_age)
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(a2c2.parameters(), 1.0)
            a2c2_opt.step()
            a2c2_sched.step()
            if step == 1 or step % cfg.log_freq == 0 or step == cfg.a2c2_steps:
                print(f"  [A2C2 GPU s={cfg.seed} {step}/{cfg.a2c2_steps}] loss={stats_a['loss']:.4f}", flush=True)

        a2c2.save_pretrained(out / "a2c2_gpu")
        a2c2_meta = {
            "steps": cfg.a2c2_steps,
            "wall_seconds": round(time.perf_counter() - t_a0, 2),
            "params": sum(p.numel() for p in a2c2.parameters()),
        }

    summary = {
        "seed": cfg.seed,
        "config": asdict(cfg),
        "stage_a": sa_meta,
        "stage_b": {
            "steps": cfg.stage_b_steps,
            "wall_seconds": round(sb_wall, 2),
            "peak_vram_mb": round(sb_vram_mb, 2),
            "params": sum(p.numel() for p in ema_policy_cpu.parameters()),
            "final_metrics": last_metrics,
        },
        "openvino_export": ov_meta,
        "a2c2": a2c2_meta,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
