"""Shared OpenVINO device probing, export configuration, and compiler property builders."""

from __future__ import annotations

import os

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from reflex_flow.env_paths import is_wsl_container


def is_openvino_available() -> bool:
    """Return True if the `openvino` Python runtime is importable."""
    try:
        import openvino  # noqa: F401

        return True
    except ImportError:
        return False


def probe_openvino_devices() -> dict[str, Any]:
    """Query installed OpenVINO/NNCF versions and available target devices."""
    info: dict[str, Any] = {
        "openvino_available": False,
        "openvino_version": None,
        "nncf_available": False,
        "nncf_version": None,
        "devices": {},
    }
    try:
        import openvino as ov

        info["openvino_available"] = True
        info["openvino_version"] = getattr(ov, "__version__", "installed")
        core = ov.Core()
        for dev in core.available_devices:
            try:
                full_name = str(core.get_property(dev, "FULL_DEVICE_NAME"))
            except Exception:
                full_name = dev
            info["devices"][dev] = full_name
        if is_wsl_container():
            notes: list[str] = []
            if "NPU" in info["devices"] and not Path("/dev/accel/accel0").exists():
                notes.append("NPU detected via WSL Level-Zero shim without graph compiler; use CPU or native Windows host.")
            if not any(d.startswith("GPU") for d in info["devices"]):
                notes.append("Intel iGPU OpenCL ICD is unavailable inside WSL2 /dev/dxg containers; use CPU or CUDA GPU.")
            if notes:
                info["wsl_notes"] = notes
    except Exception as exc:
        info["openvino_error"] = f"{type(exc).__name__}: {exc}"

    try:
        import nncf

        info["nncf_available"] = True
        info["nncf_version"] = getattr(nncf, "__version__", "installed")
    except Exception:
        pass
    return info


@dataclass
class OpenVINOExportConfig:
    """Compilation, precision, core-affinity, and NNCF quantization settings."""

    device: str = "CPU"
    precision: str = "int8"
    core_type: str = "PCORE_ONLY"
    hyper_threading: bool = False
    num_threads: int = 6
    protect_keypoint_head: bool = True
    protect_bottleneck_head: bool = True
    quant_preset: str = "mixed"
    use_smoothquant: bool = True
    calibration_samples: int = 256
    cache_dir: str | None = ".cache/openvino_cache"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OpenVINOExportConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def build_compile_config(ov: Any, cfg: OpenVINOExportConfig) -> dict[Any, Any]:
    """Construct OpenVINO `compile_model` properties for low-latency single-stream execution."""
    config: dict[Any, Any] = {}
    if cfg.device == "CPU":
        config[ov.properties.hint.performance_mode()] = ov.properties.hint.PerformanceMode.LATENCY
        config[ov.properties.hint.num_requests()] = 1
        if os.environ.get("CI"):
            # On virtualized cloud CI runners (e.g., Azure AMD EPYC), disable TBB CPU pinning
            # and skip Intel-hybrid core/HT topology hints that can segfault compile_model().
            if hasattr(ov.properties.hint, "enable_cpu_pinning"):
                config[ov.properties.hint.enable_cpu_pinning()] = False
        else:
            core_map = {
                "PCORE_ONLY": ov.properties.hint.SchedulingCoreType.PCORE_ONLY,
                "ANY_CORE": ov.properties.hint.SchedulingCoreType.ANY_CORE,
                "ECORE_ONLY": ov.properties.hint.SchedulingCoreType.ECORE_ONLY,
            }
            if cfg.core_type in core_map:
                config[ov.properties.hint.scheduling_core_type()] = core_map[cfg.core_type]
            config[ov.properties.hint.enable_hyper_threading()] = bool(cfg.hyper_threading)
        if cfg.num_threads > 0:
            config[ov.properties.inference_num_threads()] = int(cfg.num_threads)
        if cfg.precision == "bf16":
            config[ov.properties.hint.inference_precision()] = ov.Type.bf16
        elif cfg.precision == "fp32":
            config[ov.properties.hint.inference_precision()] = ov.Type.f32
    elif cfg.device.startswith("GPU") or cfg.device == "NPU":
        config[ov.properties.hint.performance_mode()] = ov.properties.hint.PerformanceMode.LATENCY
        if cfg.precision == "fp16" and cfg.device.startswith("GPU"):
            config[ov.properties.hint.inference_precision()] = ov.Type.f16
    if cfg.cache_dir and not os.environ.get("CI"):
        cdir = Path(cfg.cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        config[ov.properties.cache_dir()] = str(cdir)
    return config


def collect_keypoint_ignored_scope(ov_model: Any, *, protect_bottleneck: bool = True) -> Any | None:
    """Protect SpatialSoftmax and bottleneck readout projections in FP32 during NNCF INT8 PTQ."""
    import nncf

    head_markers: tuple[str, ...] = ("kp_head", "spatial_softmax", "bottleneck", "ssm_hi", "ssm_fine", "ssm_coarse")
    if protect_bottleneck:
        head_markers = head_markers + ("tok_attn", "tok_val", "glob_proj", "tok_norm")

    ignored_names: list[str] = []
    for op in ov_model.get_ordered_ops():
        op_type = op.get_type_name()
        name = op.get_friendly_name()
        if op_type in ("SoftMax", "Softmax") or any(m in name.lower() for m in head_markers):
            ignored_names.append(name)
    if not ignored_names:
        return None
    return nncf.IgnoredScope(names=ignored_names)
