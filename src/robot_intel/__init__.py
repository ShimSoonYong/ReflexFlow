"""robot_intel: Open-dataset visuomotor manipulation and VLA benchmark harness."""

from robot_intel.env_paths import configure_local_env

configure_local_env()

from robot_intel.cli import main  # noqa: E402

__all__ = ["configure_local_env", "main"]
