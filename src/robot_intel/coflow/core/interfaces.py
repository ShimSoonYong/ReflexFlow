"""Abstract interfaces and runtime-checkable contracts for CoFlow components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol, runtime_checkable

import torch

from robot_intel.coflow.core.types import CPUCompressorConfig, LatentPacket, PackedLatentWire


@runtime_checkable
class VisualEncoder(Protocol):
    """Contract for host-side visual encoders (PyTorch CPU or OpenVINO CPU/iGPU/NPU)."""

    cfg: CPUCompressorConfig

    def encode(self, img_cpu: torch.Tensor, *, apply_transport_quant: bool = True) -> LatentPacket:
        """Encode an RGB tensor (B, 3, H, W) in [0, 1] into a structured LatentPacket."""
        ...

    def encode_wire(self, img_cpu: torch.Tensor, *, pin_memory: bool = False) -> PackedLatentWire:
        """Encode an RGB tensor directly into a compact wire payload."""
        ...


@runtime_checkable
class WireCodec(Protocol):
    """Contract for stateful or stateless latent wire codecs."""

    def reset(self) -> None:
        """Reset episode-local codec state."""
        ...

    def clear_telemetry(self) -> None:
        """Clear accumulated telemetry counters."""
        ...

    def encode_latent(
        self,
        flat_z: torch.Tensor,
        *,
        img_cpu: torch.Tensor | None = None,
        pin_memory: bool = False,
    ) -> PackedLatentWire:
        """Encode a flat latent tensor (B, D) into a PackedLatentWire."""
        ...

    def decode_wire_to_device(
        self,
        wire: PackedLatentWire,
        device: torch.device,
        *,
        non_blocking: bool = True,
    ) -> torch.Tensor:
        """Transfer and reconstruct a wire payload on the target device."""
        ...

    def stats(self) -> dict[str, Any]:
        """Return codec bandwidth and fidelity statistics."""
        ...


@runtime_checkable
class ActionFlowPolicy(Protocol):
    """Contract for latent action-chunking flow policies (GPU PyTorch or OpenVINO CPU)."""

    config: Any

    def parameters(self) -> Any:
        """Return an iterator containing at least one parameter identifying the execution device."""
        ...

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        """Map raw environment actions into normalized [-1, 1] space."""
        ...

    def unnormalize_action(self, action_norm: torch.Tensor) -> torch.Tensor:
        """Map normalized [-1, 1] actions back into environment coordinates."""
        ...

    def sample_candidates(
        self,
        flat_latents: torch.Tensor,
        states: torch.Tensor,
        *,
        num_candidates: int = 1,
        num_steps: int | None = None,
        solver: str | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample N candidate action chunks with shape (N, H, action_dim)."""
        ...


class ControlRuntime(ABC):
    """Abstract closed-loop control runtime coordinating encoding, transport, and action selection."""

    @abstractmethod
    def reset(self) -> None:
        """Reset history queues and episode state."""

    @abstractmethod
    def clear_telemetry(self) -> None:
        """Reset latency and bandwidth telemetry."""

    @abstractmethod
    def select_action(
        self,
        img_cpu: torch.Tensor | list[torch.Tensor],
        state_cpu: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Compute one environment action step (1, action_dim)."""

    @abstractmethod
    def telemetry_summary(self) -> dict[str, Any]:
        """Aggregate timing, deadline compliance, and bandwidth metrics."""

    @abstractmethod
    def close(self) -> None:
        """Release background workers or hardware inference handles."""


class PolicyTrainer(ABC):
    """Abstract base class for modular policy and compressor training pipelines."""

    @abstractmethod
    def fit(self) -> tuple[Any, ...]:
        """Execute training and return the trained artifact(s) alongside metadata."""
