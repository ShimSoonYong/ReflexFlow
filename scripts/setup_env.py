"""Unified environment setup: Git hooks, local asset prefetch, and GPU VRAM limit probing."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import reflex_flow  # noqa: F401 - pins caches under <repo>/.cache/
from reflex_flow.env_paths import project_root

PRETRAINED_MODELS = [
    "lerobot/diffusion_pusht",
    "lerobot/smolvla_libero",
]

DATASETS = [
    "lerobot/pusht",
]

LIBERO_DATASETS = [
    "HuggingFaceVLA/libero",
]


def install_hooks(root: Path | None = None) -> int:
    repo = (root or project_root()).resolve()
    hooks_dir = repo / ".githooks"
    if not hooks_dir.exists():
        print(f"ERROR: Missing hooks directory: {hooks_dir}", file=sys.stderr)
        return 1
    for hook in hooks_dir.iterdir():
        if hook.is_file():
            with contextlib.suppress(OSError):
                hook.chmod(hook.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    proc = subprocess.run(
        ["git", "config", "core.hooksPath", ".githooks"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print(proc.stderr or proc.stdout, file=sys.stderr)
        return proc.returncode
    print(f"Configured git core.hooksPath = .githooks in {repo} (platform={os.name})")
    return 0


def prefetch_assets(*, include_libero: bool = False, libero_files_per_task: int = 3) -> int:
    import glob

    import pandas as pd
    import torchvision.models as tv_models
    from huggingface_hub import snapshot_download
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    print("1/4 Caching torchvision ResNet-18 weights...")
    tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)

    if include_libero:
        print("2/4 Caching LIBERO assets into .cache/libero/assets...")
        assets_dir = project_root() / ".cache" / "libero" / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        if not (assets_dir / "scenes" / "libero_tabletop_base_style.xml").exists():
            snapshot_download(repo_id="lerobot/libero-assets", repo_type="dataset", local_dir=str(assets_dir))

    print("3/4 Caching pretrained LeRobot Hub checkpoints...")
    for repo_id in PRETRAINED_MODELS:
        p = snapshot_download(repo_id=repo_id)
        print(f"    {repo_id} -> {p}")

    print("4/4 Caching LeRobot simulation datasets...")
    for repo_id in DATASETS:
        ds = LeRobotDataset(repo_id)
        print(f"    {repo_id}: {ds.num_episodes} episodes, {len(ds)} frames")

    if include_libero:
        for repo_id in LIBERO_DATASETS:
            # First pull lightweight metadata so we can select a stratified 40-task subset quickly
            meta_snap = snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                allow_patterns=["meta/*", "meta/**/*", "README*"],
            )
            ep_files = sorted(glob.glob(f"{meta_snap}/meta/episodes/*/*.parquet"))
            if ep_files and libero_files_per_task > 0:
                df = pd.concat([pd.read_parquet(f) for f in ep_files], ignore_index=True)
                df["t0"] = df["tasks"].apply(
                    lambda x: x[0]
                    if isinstance(x, (list, tuple)) or (hasattr(x, "__iter__") and not isinstance(x, str))
                    else x
                )
                grouped = df.groupby("t0")["data/file_index"].unique()
                sel = sorted({int(fi) for fis in grouped for fi in list(fis)[:libero_files_per_task]})
                pats = ["meta/*", "meta/**/*", "README*"] + [
                    f"data/chunk-{fi // 1000:03d}/file-{fi:03d}.parquet" for fi in sel
                ]
                sub = df[df["data/file_index"].isin(sel)]
                print(
                    f"    {repo_id}: caching {len(sel)} stratified parquet files "
                    f"({len(sub)} episodes, {int(sub['length'].sum())} frames across {len(grouped)} tasks)..."
                )
                snapshot_download(repo_id=repo_id, repo_type="dataset", allow_patterns=pats)
            else:
                ds = LeRobotDataset(repo_id)
                print(f"    {repo_id}: {ds.num_episodes} episodes, {len(ds)} frames")
    return 0


def probe_vram_limit() -> int:
    """Measure peak GPU VRAM across candidate DiT scale profiles to stay safely under 8 GB."""
    import torch

    if not torch.cuda.is_available():
        print("CUDA unavailable; skipping GPU VRAM limit probe.")
        return 0

    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / (1024**3)
    print(f"GPU: {props.name} ({total_gb:.2f} GB total)")

    from reflex_flow.coflow.policies import LatentCoFlowConfig, LatentCoFlowPolicy

    profiles = [
        ("compact_11m", 256, 6, 8, 64),
        ("scaled_29m", 384, 8, 8, 64),
        ("dense_base_42m", 512, 8, 8, 64),
        ("dense_xl_115m", 768, 12, 12, 64),
        ("dense_xl_145m", 768, 16, 12, 64),
    ]
    rows = []
    for name, d_model, n_layers, n_heads, bs in profiles:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cfg = LatentCoFlowConfig(
            num_kp=48,
            num_tokens=64,
            token_dim=48,
            global_dim=64,
            state_dim=14,
            action_dim=14,
            n_obs_steps=2,
            horizon=50,
            n_action_steps=16,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
        )
        try:
            pol = LatentCoFlowPolicy(cfg).cuda()
            n_params = sum(p.numel() for p in pol.parameters())
            opt = torch.optim.AdamW(pol.parameters(), lr=3e-4, fused=True)
            lat = torch.randn(bs, 2, cfg.flat_latent_dim, device="cuda")
            st = torch.randn(bs, 2, 14, device="cuda")
            act = torch.randn(bs, 50, 14, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = pol.compute_loss(lat, st, act)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            rows.append({"profile": name, "params_m": round(n_params / 1e6, 2), "batch": bs, "peak_vram_gb": round(peak_gb, 2)})
            del pol, opt, lat, st, act, loss
        except RuntimeError as exc:
            rows.append({"profile": name, "error": str(exc)[:120]})
        torch.cuda.empty_cache()
    print(json.dumps(rows, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Environment setup, asset prefetch, and GPU limit probe.")
    parser.add_argument("--install-hooks", action="store_true", help="Configure .githooks via git config.")
    parser.add_argument("--prefetch", action="store_true", help="Prefetch Hub datasets and checkpoints.")
    parser.add_argument("--include-libero", action="store_true", help="Also prefetch LIBERO assets (Linux).")
    parser.add_argument("--probe-vram-limit", action="store_true", help="Profile peak VRAM for scaled policies.")
    args = parser.parse_args(argv)

    if not any([args.install_hooks, args.prefetch, args.probe_vram_limit]):
        parser.print_help()
        return 0
    rc = 0
    if args.install_hooks:
        rc |= install_hooks()
    if args.prefetch:
        rc |= prefetch_assets(include_libero=args.include_libero)
    if args.probe_vram_limit:
        rc |= probe_vram_limit()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
