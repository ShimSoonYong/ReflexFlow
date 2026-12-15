"""Dataset loading (RAM/memmap) and offline bulk latent dataset pre-encoding."""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import torch

from reflex_flow.coflow.codecs.wire import quantize_flat_int8
from reflex_flow.coflow.compressors.deployed import DeployedCPUEncoder
from reflex_flow.coflow.core.types import (
    CompressedLatentDataset,
    CPUCompressorConfig,
    MemmapImageDataset,
)
from reflex_flow.env_paths import local_dataset_root, project_root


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

    pq_files = sorted((ds_root / "data").rglob("*.parquet"))
    dfs = [pd.read_parquet(f) for f in pq_files]
    df = pd.concat(dfs, ignore_index=True)

    states_np = np.stack([np.asarray(x, dtype=np.float32) for x in df["observation.state"].tolist()], axis=0)
    actions_np = np.stack([np.asarray(x, dtype=np.float32) for x in df["action"].tolist()], axis=0)
    ep_idx_np = df["episode_index"].to_numpy(dtype=np.int64)
    n_frames = len(df)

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

    imgs_np = np.stack(frames_list, axis=0)
    imgs_t = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).contiguous()
    states_t = torch.from_numpy(states_np).contiguous()
    actions_t = torch.from_numpy(actions_np).contiguous()
    ep_t = torch.from_numpy(ep_idx_np).contiguous()

    ep_starts: dict[int, int] = {}
    ep_ends: dict[int, int] = {}
    for ep in np.unique(ep_idx_np):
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


def load_image_dataset(
    repo_id: str,
    image_key: str,
    resize_hw: tuple[int, int] | None = None,
) -> MemmapImageDataset:
    """Load RGB demonstrations into RAM (<=240p or PushT) or a uint8 disk memmap (480p+)."""
    if (resize_hw is not None and (resize_hw[0] * resize_hw[1] <= 240 * 320)) or repo_id == "lerobot/pusht":
        ds = load_ram_dataset(repo_id, image_key, resize_hw=resize_hw)
        return MemmapImageDataset(
            images=ds.images,
            states=ds.states,
            actions=ds.actions,
            episode_indices=ds.episode_indices,
            ep_starts=ds.ep_starts,
            ep_ends=ds.ep_ends,
        )

    slug = repo_id.replace("/", "__")
    size_tag = f"{resize_hw[0]}x{resize_hw[1]}" if resize_hw else "native"
    cache_dir = project_root() / ".cache" / "coflow_ram"
    cache_dir.mkdir(parents=True, exist_ok=True)
    npy_path = cache_dir / f"{slug}_{size_tag}_imgs.npy"
    meta_path = cache_dir / f"{slug}_{size_tag}_meta.pt"

    if npy_path.exists() and meta_path.exists():
        meta = torch.load(meta_path, map_location="cpu", weights_only=False)
        imgs_mm = np.load(str(npy_path), mmap_mode="r")
        return MemmapImageDataset(images=imgs_mm, **meta)

    ds_root = local_dataset_root(repo_id)
    if ds_root is None:
        raise FileNotFoundError(f"Dataset {repo_id} not cached locally.")

    pq_files = sorted((ds_root / "data").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in pq_files], ignore_index=True)
    states_np = np.stack([np.asarray(x, dtype=np.float32) for x in df["observation.state"].tolist()], axis=0)
    actions_np = np.stack([np.asarray(x, dtype=np.float32) for x in df["action"].tolist()], axis=0)
    ep_idx_np = df["episode_index"].to_numpy(dtype=np.int64)
    n_frames = len(df)

    vid_files = sorted((ds_root / "videos" / image_key).rglob("*.mp4"))
    with av.open(str(vid_files[0])) as c0:
        f0 = next(c0.decode(video=0)).to_ndarray(format="rgb24")
        h0, w0 = (resize_hw[0], resize_hw[1]) if resize_hw else (f0.shape[0], f0.shape[1])

    mm = np.lib.format.open_memmap(str(npy_path), mode="w+", dtype=np.uint8, shape=(n_frames, 3, h0, w0))
    cursor = 0
    for vf in vid_files:
        with av.open(str(vf)) as container:
            container.streams.video[0].thread_type = "AUTO"
            for frame in container.decode(video=0):
                if cursor >= n_frames:
                    break
                arr = frame.to_ndarray(format="rgb24")
                if arr.shape[0] != h0 or arr.shape[1] != w0:
                    arr = cv2.resize(arr, (w0, h0), interpolation=cv2.INTER_AREA)
                mm[cursor] = np.transpose(arr, (2, 0, 1))
                cursor += 1
    mm.flush()
    del mm

    if cursor < n_frames:
        states_np = states_np[:cursor]
        actions_np = actions_np[:cursor]
        ep_idx_np = ep_idx_np[:cursor]

    ep_starts, ep_ends = {}, {}
    for ep in np.unique(ep_idx_np):
        pos = np.where(ep_idx_np == ep)[0]
        ep_starts[int(ep)] = int(pos[0])
        ep_ends[int(ep)] = int(pos[-1]) + 1

    meta = {
        "states": torch.from_numpy(states_np).contiguous(),
        "actions": torch.from_numpy(actions_np).contiguous(),
        "episode_indices": torch.from_numpy(ep_idx_np).contiguous(),
        "ep_starts": ep_starts,
        "ep_ends": ep_ends,
    }
    torch.save(meta, meta_path)
    imgs_mm = np.load(str(npy_path), mmap_mode="r")
    return MemmapImageDataset(images=imgs_mm, **meta)


@torch.inference_mode()
def encode_dataset_with_cpu_compressor(
    deployed: DeployedCPUEncoder,
    repo_id: str,
    image_key: str,
    resize_hw: tuple[int, int] | None,
    cache_path: str | Path | None = None,
    batch_size: int = 64,
    encode_on_gpu_if_avail: bool = False,
) -> CompressedLatentDataset:
    """Pre-encode all frames of a demonstration dataset into a compact latent tensor."""
    if cache_path is not None and Path(cache_path).exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        blob["compressor_cfg"] = CPUCompressorConfig.from_dict(blob["compressor_cfg"])
        return CompressedLatentDataset(**blob)

    ds = load_image_dataset(repo_id, image_key, resize_hw=resize_hw)
    n = len(ds.states)
    cfg = deployed.cfg
    torch.set_num_threads(cfg.cpu_threads)

    use_gpu = encode_on_gpu_if_avail and torch.cuda.is_available() and deployed.precision != "int8"
    enc_mod = copy.deepcopy(deployed.encoder).to("cuda").eval() if use_gpu else deployed.encoder

    t0 = time.perf_counter()
    flats: list[torch.Tensor] = []
    for i in range(0, n, batch_size):
        idx = np.arange(i, min(n, i + batch_size), dtype=np.int64)
        imgs = ds.get_images(idx).to(dtype=torch.float32) / 255.0
        if use_gpu:
            flat = enc_mod(imgs.to("cuda")).to_flat().to("cpu", dtype=torch.float32)
        else:
            flat = deployed.encode(imgs, apply_transport_quant=False).to_flat().to(torch.float32)
        flats.append(flat)
    wall = time.perf_counter() - t0
    all_flat = torch.cat(flats, dim=0).contiguous()

    if cfg.latent_dtype == "int8":
        lat_t, lat_sc = quantize_flat_int8(all_flat)
        ram_bytes = lat_t.numel() * lat_t.element_size() + lat_sc.numel() * lat_sc.element_size()
    elif cfg.latent_dtype == "fp16":
        lat_t, lat_sc = all_flat.to(torch.float16), None
        ram_bytes = lat_t.numel() * lat_t.element_size()
    else:
        lat_t, lat_sc = all_flat.to(torch.float32), None
        ram_bytes = lat_t.numel() * lat_t.element_size()

    if use_gpu:
        del enc_mod
        torch.cuda.empty_cache()

    res = CompressedLatentDataset(
        latents_flat=lat_t,
        latents_scale=lat_sc,
        states=ds.states,
        actions=ds.actions,
        episode_indices=ds.episode_indices,
        ep_starts=ds.ep_starts,
        ep_ends=ds.ep_ends,
        compressor_cfg=cfg,
        encode_wall_seconds=round(wall, 3),
        encode_fps=round(n / max(1e-6, wall), 1),
        compressed_ram_mb=round(ram_bytes / 1e6, 2),
    )
    if cache_path is not None:
        p = Path(cache_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        save_blob = asdict(res)
        save_blob["compressor_cfg"] = cfg.to_dict()
        torch.save(save_blob, p)
    return res
