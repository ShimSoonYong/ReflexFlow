"""Prefetch all open datasets, pretrained checkpoints, and LIBERO assets into ./.cache/."""

from __future__ import annotations

import robot_intel  # noqa: F401 - pins all caches to <repo>/.cache/

from huggingface_hub import snapshot_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset


PRETRAINED_MODELS = [
    "lerobot/diffusion_pusht",
    "lerobot/act_aloha_sim_insertion_human",
    "lerobot/act_aloha_sim_transfer_cube_human",
    "lerobot/smolvla_libero",
]

DATASETS = [
    "lerobot/pusht",
    "lerobot/aloha_sim_insertion_human",
]


def main() -> None:
    import shutil
    from pathlib import Path
    import torchvision.models as tv_models

    print("1/5 Caching torchvision ResNet-18 weights into local .cache/torch...")
    tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
    print("    ResNet-18 cached.")

    print("2/5 Downloading LIBERO simulation assets locally inside workspace...")
    import libero.libero as libero_pkg

    local_assets = Path(libero_pkg.__file__).resolve().parent / "assets"
    if not (local_assets / "scenes" / "libero_tabletop_base_style.xml").exists():
        snapshot_download(
            repo_id="lerobot/libero-assets",
            repo_type="dataset",
            local_dir=str(local_assets),
        )
    print(f"    LIBERO assets ready inside workspace at: {local_assets}")

    print("3/5 Downloading pretrained policy checkpoints into local .cache/huggingface...")
    for repo_id in PRETRAINED_MODELS:
        path = snapshot_download(repo_id=repo_id)
        print(f"    Model cached: {repo_id} -> {path}")

    print("4/5 Checking SmolVLA VLM backbone / tokenizer cache...")
    import json

    smol_cfg_path = Path(snapshot_download(repo_id="lerobot/smolvla_libero")) / "config.json"
    smol_cfg = json.loads(smol_cfg_path.read_text(encoding="utf-8"))
    vlm_id = smol_cfg.get("vlm_model_name")
    if vlm_id:
        vlm_path = snapshot_download(repo_id=vlm_id)
        print(f"    SmolVLA VLM backbone cached: {vlm_id} -> {vlm_path}")

    print("5/5 Downloading LeRobot datasets into local .cache/huggingface...")
    for repo_id in DATASETS:
        ds = LeRobotDataset(repo_id)
        print(f"    Dataset ready: {repo_id} ({ds.num_episodes} episodes, {len(ds)} frames)")

    print("All local assets prefetched successfully.")


if __name__ == "__main__":
    main()
