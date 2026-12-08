"""Configure repository-local Git hooks (`core.hooksPath = .githooks`) cross-platform."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

from robot_intel.env_paths import project_root


def install_hooks(root: Path | None = None) -> int:
    repo = (root or project_root()).resolve()
    hooks_dir = repo / ".githooks"
    if not hooks_dir.exists():
        print(f"ERROR: Missing hooks directory: {hooks_dir}", file=sys.stderr)
        return 1

    # Ensure executable bits are set on POSIX / Git Bash
    for hook in hooks_dir.iterdir():
        if hook.is_file():
            try:
                mode = hook.stat().st_mode
                hook.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            except OSError:
                pass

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


if __name__ == "__main__":
    raise SystemExit(install_hooks())
