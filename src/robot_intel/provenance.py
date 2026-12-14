"""Git, lockfile, configuration, and hardware provenance tracking for reproducible experiments."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from robot_intel.env_paths import project_root


def _run_git(args: list[str], cwd: Path) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.returncode, proc.stdout.strip()
    except Exception:
        return 1, ""


def sha256_file(path: Path) -> str | None:
    """Return hex SHA-256 of a file if it exists, otherwise None."""
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    """Deterministic SHA-256 digest of a JSON-serializable object or dataclass."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        payload: Any = dataclasses.asdict(obj)
    else:
        payload = obj
    raw = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def capture_provenance(
    config_obj: Any = None,
    *,
    root: Path | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture Git commit, lockfile digest, config digest, and hardware/runtime provenance."""
    repo = (root or project_root()).resolve()
    rc_sha, git_sha = _run_git(["rev-parse", "HEAD"], repo)
    _, git_short = _run_git(["rev-parse", "--short", "HEAD"], repo)
    _, git_branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], repo)
    rc_status, status_out = _run_git(["status", "--porcelain"], repo)
    _, git_tag = _run_git(["describe", "--tags", "--exact-match"], repo)

    torch_version = None
    cuda_version = None
    cuda_available = False
    gpu_name = None
    gpu_vram_gb = None
    try:
        import torch

        torch_version = torch.__version__
        cuda_version = torch.version.cuda
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            gpu_vram_gb = round(props.total_memory / (1024**3), 2)
    except Exception:
        pass

    hostname_val = socket.gethostname() if os.environ.get("ROBOT_INTEL_LOG_HOSTNAME") == "1" else "workstation"
    prov: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": git_sha if rc_sha == 0 else None,
        "git_short_sha": git_short if rc_sha == 0 else None,
        "git_branch": git_branch or None,
        "git_dirty": bool(status_out) if rc_status == 0 else None,
        "git_tag_head": git_tag or None,
        "uv_lock_sha256": sha256_file(repo / "uv.lock"),
        "config_sha256": sha256_json(config_obj) if config_obj is not None else None,
        "hostname": hostname_val,
        "os_platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
    }
    if extra:
        prov["extra"] = extra
    return prov


def create_git_tag(
    tag_name: str,
    message: str,
    *,
    root: Path | None = None,
    force: bool = False,
) -> bool:
    """Create an annotated Git tag for an experiment or promoted champion."""
    repo = (root or project_root()).resolve()
    args = ["tag", "-a"]
    if force:
        args.append("-f")
    args.extend([tag_name, "-m", message])
    rc, _ = _run_git(args, repo)
    return rc == 0
