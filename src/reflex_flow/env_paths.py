from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path


def project_root() -> Path:
    """Return the repository root directory containing pyproject.toml."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def configure_local_env(root: Path | None = None) -> dict[str, str]:
    """Pin all ML/data/rendering caches inside `<repo_root>/.cache` for self-contained local runs."""
    base = (root or project_root()).resolve()
    cache_root = base / ".cache"
    env_defaults: dict[str, str] = {
        "HF_HOME": str(cache_root / "huggingface"),
        "HF_HUB_CACHE": str(cache_root / "huggingface" / "hub"),
        "HF_DATASETS_CACHE": str(cache_root / "huggingface" / "datasets"),
        "TORCH_HOME": str(cache_root / "torch"),
        "MPLCONFIGDIR": str(cache_root / "matplotlib"),
        "XDG_CACHE_HOME": str(cache_root / "xdg"),
        "LIBERO_CONFIG_PATH": str(cache_root / "libero"),
        "OPENVINO_TELEMETRY_OPTOUT": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128",
    }
    # Headless EGL rendering is Linux-only; on Windows MuJoCo uses native WGL/glfw and
    # setting MUJOCO_GL=egl raises RuntimeError on import.
    if sys.platform.startswith("linux"):
        env_defaults.update(
            {
                "MUJOCO_GL": "egl",
                "PYOPENGL_PLATFORM": "egl",
                "MUJOCO_EGL_DEVICE_ID": "0",
            }
        )
    for key, val in env_defaults.items():
        os.environ.setdefault(key, val)
        if key not in (
            "MUJOCO_GL",
            "PYOPENGL_PLATFORM",
            "MUJOCO_EGL_DEVICE_ID",
            "OPENVINO_TELEMETRY_OPTOUT",
            "PYTORCH_CUDA_ALLOC_CONF",
        ):
            Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

    _ensure_libero_config(Path(os.environ["LIBERO_CONFIG_PATH"]))
    return {k: os.environ[k] for k in env_defaults}


def is_wsl_container() -> bool:
    """Return True when running inside a Linux WSL2 / wslc container environment."""
    if not sys.platform.startswith("linux"):
        return False
    return Path("/dev/dxg").exists() and (Path("/.dockerenv").exists() or Path("/run/.containerenv").exists())


def _ensure_libero_config(libero_cfg_dir: Path) -> None:
    """Create non-interactive LIBERO config.yaml and persistent asset symlink inside local cache."""
    import contextlib

    assets_dir = libero_cfg_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform.startswith("linux"):
        home_cache_libero = Path.home() / ".cache" / "libero"
        home_cache_libero.parent.mkdir(parents=True, exist_ok=True)
        if not home_cache_libero.exists() and not home_cache_libero.is_symlink():
            with contextlib.suppress(OSError):
                home_cache_libero.symlink_to(libero_cfg_dir, target_is_directory=True)

    cfg_file = libero_cfg_dir / "config.yaml"
    if cfg_file.exists():
        # If cache is shared between Windows host and Linux container, regenerate mismatched OS paths.
        existing = cfg_file.read_text(encoding="utf-8", errors="ignore")
        has_win_paths = bool(re.search(r"[A-Za-z]:[\\/]", existing))
        if ((os.name == "nt" and has_win_paths) or (os.name != "nt" and not has_win_paths)) and str(assets_dir) in existing:
            return
    import importlib.util

    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        return
    pkg_root = Path(list(spec.submodule_search_locations)[0]) / "libero"
    if not pkg_root.exists():
        return

    datasets_dir = libero_cfg_dir / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    import yaml

    cfg_data = {
        "benchmark_root": str(pkg_root),
        "bddl_files": str(pkg_root / "bddl_files"),
        "init_states": str(pkg_root / "init_files"),
        "datasets": str(datasets_dir),
        "assets": str(assets_dir),
    }
    cfg_file.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")


def local_tex_bin(root: Path | None = None) -> Path | None:
    """Return a directory containing a native `pdflatex` executable (workspace TinyTeX or system TeX)."""
    base = (root or project_root()).resolve()
    is_win = os.name == "nt"
    exe_name = "pdflatex.exe" if is_win else "pdflatex"
    candidates = (
        [
            base / ".local" / ".TinyTeX" / "bin" / "windows",
            base / ".local" / ".TinyTeX" / "bin" / "win32",
        ]
        if is_win
        else [base / ".local" / ".TinyTeX" / "bin" / "x86_64-linux"]
    )
    for candidate in candidates:
        if candidate.exists() and (candidate / exe_name).exists():
            return candidate
    which_pdflatex = shutil.which("pdflatex")
    if which_pdflatex:
        return Path(which_pdflatex).resolve().parent
    return None


def local_dataset_root(repo_id: str, root: Path | None = None) -> Path | None:
    """Return the locally cached LeRobot dataset snapshot directory if already prefetched."""
    base = (root or project_root()).resolve()
    slug = f"datasets--{repo_id.replace('/', '--')}"
    snap_root = base / ".cache" / "huggingface" / "lerobot" / "hub" / slug / "snapshots"
    if not snap_root.exists():
        return None
    snaps = sorted([p for p in snap_root.iterdir() if p.is_dir() and (p / "meta").exists()])
    return snaps[-1] if snaps else None
