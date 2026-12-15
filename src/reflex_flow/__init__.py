"""reflex_flow: Open-dataset visuomotor manipulation and VLA benchmark harness."""

from reflex_flow.env_paths import configure_local_env

configure_local_env()

from reflex_flow.cli import main  # noqa: E402

__all__ = ["configure_local_env", "main"]
