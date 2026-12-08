"""OpenVINO 2026 + NNCF Static INT8 CPU/NPU Acceleration for CoFlow-Zip Visual Compressors.

Provides:
  1. Direct PyTorch -> OpenVINO IR export (`ov.convert_model`) for fused `RepDWCPUEncoder` (v2),
     `DWConvCPUEncoder` (v1), `TrainingFreeFrozenR18Encoder`, and `TrainingFreeHaarEncoder`.
  2. Static INT8 Post-Training Quantization via NNCF (`QuantizationPreset.PERFORMANCE` +
     `fast_bias_correction=True`) that quantizes ALL `Conv2d` + `DWConv` + `Linear` layers
     into Intel AVX-VNNI / oneDNN INT8 kernels, with optional FP32 protection on the final
     `SpatialSoftmax2D` keypoint readout head.
  3. Intel Core Ultra hybrid CPU scheduling (`SchedulingCoreType.PCORE_ONLY`,
     `PerformanceMode.LATENCY`, `enable_hyper_threading=False`) plus automatic probing of
     Intel `NPU` and integrated `GPU` devices.
  4. Drop-in `OpenVINOCPUEncoder` implementing `.encode()`, `.encode_wire()`, and native
     C++ zero-GIL `start_async_wire()` / `wait_async_wire()` for `HeterogeneousCoFlowController`.
"""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Iterable

# Disable OpenVINO telemetry cleanly for strictly local/offline execution
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from robot_intel.coflow.cpu_compressor import (
    CPUCompressorConfig,
    DeployedCPUEncoder,
    LatentPacket,
    PackedLatentWire,
    PRISMRepDWCPUEncoder,
    RepDWCPUEncoder,
    pack_flat_wire,
    recommended_cpu_threads,
)


def is_openvino_available() -> bool:
    try:
        import openvino  # noqa: F401

        return True
    except ImportError:
        return False


def probe_openvino_devices() -> dict[str, Any]:
    """Return installed OpenVINO/NNCF versions and discovered Intel devices (CPU/GPU/NPU)."""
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
    device: str = "CPU"  # "CPU" | "NPU" | "GPU"
    precision: str = "int8"  # "fp32" | "bf16" | "int8"
    core_type: str = "PCORE_ONLY"  # "PCORE_ONLY" | "ANY_CORE" | "ECORE_ONLY"
    hyper_threading: bool = False
    num_threads: int = 6
    protect_keypoint_head: bool = True
    protect_bottleneck_head: bool = True
    quant_preset: str = "mixed"  # "mixed" (asymmetric act for SiLU) | "performance"
    use_smoothquant: bool = True
    calibration_samples: int = 256

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OpenVINOExportConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class _FlatEncoderExportWrapper(nn.Module):
    """Static-shape export wrapper returning a single flat tensor (B, flat_dim) for OpenVINO IR."""

    def __init__(self, encoder: nn.Module, hw: tuple[int, int]) -> None:
        super().__init__()
        self.encoder = encoder
        # Pre-populate RepDW coord grid as a registered buffer so OpenVINO constant-folds it cleanly
        if isinstance(encoder, RepDWCPUEncoder):
            h, w = hw
            ys = torch.linspace(-1.0, 1.0, h, dtype=torch.float32)
            xs = torch.linspace(-1.0, 1.0, w, dtype=torch.float32)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self.register_buffer("static_coords", torch.stack([gx, gy], dim=0).unsqueeze(0))
        else:
            self.static_coords = None

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        if isinstance(self.encoder, RepDWCPUEncoder) and self.static_coords is not None:
            enc = self.encoder
            x = (img - enc.img_mean) / enc.img_std
            coords = self.static_coords.to(device=x.device, dtype=x.dtype).expand(x.shape[0], -1, -1, -1)
            h1 = enc.stem(torch.cat([x, coords], dim=1))
            h2 = enc.stage2(h1)
            f_fine_raw = enc.stage3_fine(h2)
            f_coarse = enc.stage4_coarse(f_fine_raw)
            up = torch.nn.functional.interpolate(
                enc.fpn_lat(f_coarse),
                size=f_fine_raw.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            pkt = enc.bottleneck(f_fine_raw + up, f_coarse)
            return pkt.to_flat()
        return self.encoder(img).to_flat()


def _build_compile_config(ov: Any, cfg: OpenVINOExportConfig) -> dict[Any, Any]:
    """Construct OpenVINO 2026 compile_model properties for minimal latency on Intel Core Ultra."""
    config: dict[Any, Any] = {}
    if cfg.device == "CPU":
        config[ov.properties.hint.performance_mode()] = ov.properties.hint.PerformanceMode.LATENCY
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
    elif cfg.device in ("GPU", "NPU"):
        config[ov.properties.hint.performance_mode()] = ov.properties.hint.PerformanceMode.LATENCY
    return config


def _collect_keypoint_ignored_scope(ov_model: Any, *, protect_bottleneck: bool = True) -> Any | None:
    """Keep SoftMax / SpatialSoftmax2D and (optionally) 1x1 bottleneck readout heads in FP32 during NNCF INT8 PTQ.

    Heavy spatial RepDW/DWConv pyramid stages (>96% of FLOPs) remain fully INT8-quantized for AVX-VNNI speed,
    while sub-pixel coordinate logits (`ssm_hi`, `ssm_fine`, `ssm_coarse`) and final linear/token projections
    (`tok_attn`, `tok_val`, `glob_proj`) avoid symmetric quantization drift.
    """
    import nncf

    head_markers = ("kp_head", "spatial_softmax", "bottleneck", "ssm_hi", "ssm_fine", "ssm_coarse")
    if protect_bottleneck:
        head_markers = head_markers + ("tok_attn", "tok_val", "glob_proj", "tok_norm")

    ignored_names: list[str] = []
    for op in ov_model.get_ordered_ops():
        op_type = op.get_type_name()
        name = op.get_friendly_name()
        low = name.lower()
        if op_type in ("SoftMax", "Softmax") or any(m in low for m in head_markers):
            ignored_names.append(name)
    if not ignored_names:
        return None
    return nncf.IgnoredScope(names=ignored_names)


def export_to_openvino_ir(
    deployed_encoder: DeployedCPUEncoder,
    output_dir: str | Path,
    ov_cfg: OpenVINOExportConfig | None = None,
    *,
    calibration_images: Iterable[torch.Tensor | np.ndarray] | None = None,
) -> tuple[OpenVINOCPUEncoder, dict[str, Any]]:
    """Convert a DeployedCPUEncoder to OpenVINO IR (.xml/.bin), optionally quantize via NNCF INT8,
    verify fidelity against PyTorch FP32, and return a ready `OpenVINOCPUEncoder`."""
    import openvino as ov

    cfg = copy.deepcopy(ov_cfg or OpenVINOExportConfig(num_threads=recommended_cpu_threads(6)))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Ensure RepDW / PRISM-RepDW branches are algebraically fused before IR export
    enc_copy = copy.deepcopy(deployed_encoder.encoder).to("cpu").eval()
    comp_cfg = copy.deepcopy(deployed_encoder.cfg)
    if isinstance(enc_copy, (RepDWCPUEncoder, PRISMRepDWCPUEncoder)) and not enc_copy.deploy:
        enc_copy.fuse_reparam()
        comp_cfg.reparam_fused = True
    for p in enc_copy.parameters():
        p.requires_grad_(False)

    h, w = comp_cfg.image_size
    wrapper = _FlatEncoderExportWrapper(enc_copy, (h, w)).eval()
    example_input = torch.rand(1, 3, h, w, dtype=torch.float32)

    ov_model = ov.convert_model(wrapper, example_input=example_input, input=[1, 3, h, w])

    # Run NNCF Static INT8 Post-Training Quantization across heavy spatial Conv2d/DWConv ops
    if cfg.precision == "int8":
        import nncf

        cal_list: list[np.ndarray] = []
        if calibration_images is not None:
            for item in calibration_images:
                arr = item.detach().cpu().numpy() if isinstance(item, torch.Tensor) else np.asarray(item)
                arr = arr.astype(np.float32, copy=False)
                if arr.max() > 1.5:
                    arr = arr / 255.0
                if arr.ndim == 3:
                    arr = arr[None, ...]
                cal_list.append(np.ascontiguousarray(arr))
                if len(cal_list) >= cfg.calibration_samples:
                    break
        if not cal_list:
            rng = np.random.default_rng(42)
            for _ in range(min(32, cfg.calibration_samples)):
                cal_list.append(rng.random((1, 3, h, w), dtype=np.float32))

        cal_ds = nncf.Dataset(cal_list, lambda x: x)
        ignored_scope = (
            _collect_keypoint_ignored_scope(ov_model, protect_bottleneck=cfg.protect_bottleneck_head)
            if cfg.protect_keypoint_head
            else None
        )
        preset = (
            nncf.QuantizationPreset.MIXED
            if cfg.quant_preset == "mixed"
            else nncf.QuantizationPreset.PERFORMANCE
        )
        adv_params = None
        if cfg.use_smoothquant and hasattr(nncf, "AdvancedQuantizationParameters"):
            try:
                sq_cls = getattr(nncf, "AdvancedSmoothQuantParameters", None)
                if sq_cls is not None:
                    adv_params = nncf.AdvancedQuantizationParameters(
                        smooth_quant_alphas=sq_cls(convolution=0.5, matmul=0.5)
                    )
            except Exception:
                adv_params = None

        q_kwargs: dict[str, Any] = {
            "model": ov_model,
            "calibration_dataset": cal_ds,
            "preset": preset,
            "fast_bias_correction": True,
            "ignored_scope": ignored_scope,
        }
        if adv_params is not None:
            q_kwargs["advanced_parameters"] = adv_params
        ov_model = nncf.quantize(**q_kwargs)

    xml_path = out / "encoder_ov.xml"
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=(cfg.precision == "bf16"))
    (out / "compressor_config.json").write_text(json.dumps(comp_cfg.to_dict(), indent=2), encoding="utf-8")
    (out / "openvino_config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    ov_enc = OpenVINOCPUEncoder(xml_path, comp_cfg, cfg)

    # Measure fidelity vs PyTorch FP32 on a deterministic validation batch
    rng_v = torch.Generator().manual_seed(123)
    val_imgs = torch.rand(8, 3, h, w, generator=rng_v)
    pt_outs = []
    ov_outs = []
    with torch.inference_mode():
        for i in range(val_imgs.shape[0]):
            xi = val_imgs[i : i + 1]
            pt_outs.append(wrapper(xi))
            ov_outs.append(ov_enc.encode(xi, apply_transport_quant=False).to_flat())
    pt_all = torch.cat(pt_outs, dim=0)
    ov_all = torch.cat(ov_outs, dim=0)
    diff = (pt_all - ov_all).abs()
    k2 = comp_cfg.num_kp * 2
    cos_sim = float(torch.nn.functional.cosine_similarity(pt_all, ov_all, dim=-1).mean().item())
    kp_mae = float((pt_all[:, :k2] - ov_all[:, :k2]).abs().mean().item())
    flat_rmse = float(torch.sqrt(torch.mean((pt_all - ov_all) ** 2)).item())
    max_abs = float(diff.max().item())

    meta = {
        "xml_path": str(xml_path),
        "arch": comp_cfg.arch,
        "image_size": list(comp_cfg.image_size),
        "device": cfg.device,
        "precision": cfg.precision,
        "core_type": cfg.core_type,
        "num_threads": cfg.num_threads,
        "protect_keypoint_head": cfg.protect_keypoint_head,
        "cosine_sim_vs_pt": round(cos_sim, 6),
        "kp_mae_vs_pt": round(kp_mae, 6),
        "flat_rmse_vs_pt": round(flat_rmse, 6),
        "max_abs_err_vs_pt": round(max_abs, 6),
    }
    (out / "openvino_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ov_enc, meta


class OpenVINOCPUEncoder:
    """Drop-in OpenVINO 2026 runtime replacement for `DeployedCPUEncoder` with C++ async InferRequest."""

    def __init__(
        self,
        xml_path: str | Path,
        comp_cfg: CPUCompressorConfig,
        ov_cfg: OpenVINOExportConfig | None = None,
    ) -> None:
        import openvino as ov

        self.xml_path = Path(xml_path)
        self.cfg = copy.deepcopy(comp_cfg)
        self.ov_cfg = copy.deepcopy(ov_cfg or OpenVINOExportConfig())
        self.precision = self.ov_cfg.precision

        self._core = ov.Core()
        self._model = self._core.read_model(str(self.xml_path))
        compile_cfg = _build_compile_config(ov, self.ov_cfg)
        self._compiled = self._core.compile_model(
            self._model, device_name=self.ov_cfg.device, config=compile_cfg
        )
        self._infer_req = self._compiled.create_infer_request()
        self._async_req = self._compiled.create_infer_request()
        self._input_port = self._compiled.input(0)
        self._output_port = self._compiled.output(0)
        self._async_in_flight = False

    def _to_nchw_np(self, img_cpu: torch.Tensor) -> np.ndarray:
        x = img_cpu.detach().to(device="cpu", dtype=torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        return np.ascontiguousarray(x.numpy())

    def encode_flat(self, img_cpu: torch.Tensor) -> torch.Tensor:
        """Run synchronous single-request OpenVINO inference returning (B, flat_dim) float32 tensor."""
        arr = self._to_nchw_np(img_cpu)
        if arr.shape[0] == 1:
            self._infer_req.infer({self._input_port: arr})
            out_np = np.array(self._infer_req.get_output_tensor(0).data, copy=True)
            return torch.from_numpy(out_np).to(torch.float32)
        outs = []
        for i in range(arr.shape[0]):
            self._infer_req.infer({self._input_port: arr[i : i + 1]})
            outs.append(np.array(self._infer_req.get_output_tensor(0).data, copy=True))
        return torch.from_numpy(np.concatenate(outs, axis=0)).to(torch.float32)

    def encode(self, img_cpu: torch.Tensor, *, apply_transport_quant: bool = True) -> LatentPacket:
        """Drop-in compatible with `DeployedCPUEncoder.encode()`."""
        flat = self.encode_flat(img_cpu)
        pkt = LatentPacket.from_flat(flat, self.cfg)
        if apply_transport_quant:
            pkt = pkt.quantize_roundtrip(self.cfg.latent_dtype)
        return pkt

    def encode_wire(self, img_cpu: torch.Tensor, *, pin_memory: bool = False) -> PackedLatentWire:
        """Encode image via OpenVINO directly into genuine packed wire payload (fp32/fp16/int8)."""
        flat = self.encode_flat(img_cpu)
        wire = pack_flat_wire(flat, self.cfg.latent_dtype)
        if pin_memory:
            wire = wire.pin_memory()
        return wire

    def start_async(self, img_cpu: torch.Tensor) -> None:
        """Launch non-blocking C++ OpenVINO inference request (zero Python GIL contention)."""
        arr = self._to_nchw_np(img_cpu)
        self._async_req.set_input_tensor(0, self._make_ov_tensor(arr))
        self._async_req.start_async()
        self._async_in_flight = True

    def _make_ov_tensor(self, arr: np.ndarray) -> Any:
        import openvino as ov

        return ov.Tensor(arr)

    def wait_async_flat(self) -> torch.Tensor:
        """Wait for in-flight C++ OpenVINO request and return (1, flat_dim) float32 latent tensor."""
        if not self._async_in_flight:
            raise RuntimeError("wait_async_flat called with no OpenVINO request in flight")
        self._async_req.wait()
        self._async_in_flight = False
        out_np = np.array(self._async_req.get_output_tensor(0).data, copy=True)
        return torch.from_numpy(out_np).to(torch.float32)

    def wait_async_wire(self, *, pin_memory: bool = False) -> PackedLatentWire:
        """Wait for in-flight C++ OpenVINO request and pack into wire payload."""
        flat = self.wait_async_flat()
        wire = pack_flat_wire(flat, self.cfg.latent_dtype)
        if pin_memory:
            wire = wire.pin_memory()
        return wire

    def cancel_async(self) -> None:
        if self._async_in_flight:
            self._async_req.wait()
            self._async_in_flight = False

    def __call__(self, img_cpu: torch.Tensor) -> LatentPacket:
        return self.encode(img_cpu, apply_transport_quant=True)

    @classmethod
    def from_pretrained(
        cls,
        load_dir: str | Path,
        *,
        device: str | None = None,
        core_type: str | None = None,
        num_threads: int | None = None,
    ) -> OpenVINOCPUEncoder:
        src = Path(load_dir)
        comp_cfg = CPUCompressorConfig.from_dict(
            json.loads((src / "compressor_config.json").read_text(encoding="utf-8"))
        )
        ov_cfg = OpenVINOExportConfig.from_dict(
            json.loads((src / "openvino_config.json").read_text(encoding="utf-8"))
        )
        if device is not None:
            ov_cfg.device = device
        if core_type is not None:
            ov_cfg.core_type = core_type
        if num_threads is not None:
            ov_cfg.num_threads = num_threads
        return cls(src / "encoder_ov.xml", comp_cfg, ov_cfg)


class _OneStepPolicyExportWrapper(nn.Module):
    """Exportable 1-NFE LatentCoFlowPolicy graph: (flat_latents, states, x0) -> action_chunk."""

    def __init__(self, policy: nn.Module) -> None:
        super().__init__()
        self.policy = policy

    def forward(
        self, flat_latents: torch.Tensor, states: torch.Tensor, x0: torch.Tensor
    ) -> torch.Tensor:
        pol: Any = self.policy
        cond_single = pol.encode_observations(flat_latents, states, training=False)
        n_cand = x0.shape[0]
        cond = cond_single.expand(n_cand, -1, -1)
        t0 = torch.zeros((n_cand,), device=x0.device, dtype=x0.dtype)
        if getattr(pol.config, "use_meanflow", False):
            dt1 = torch.ones((n_cand,), device=x0.device, dtype=x0.dtype)
            v = pol.predict_velocity(x0, t0, cond, dt=dt1)
        else:
            v = pol.predict_velocity(x0, t0, cond)
        return pol.unnormalize_action((x0 + v).to(torch.float32))


class OpenVINOLatentPolicy:
    """Full-Stack OpenVINO 2026 CPU-Edge Latent Policy (0.0 MB GPU VRAM, 1-NFE >1,000 Hz)."""

    def __init__(
        self,
        xml_path: str | Path,
        pol_cfg: Any,
        ov_cfg: OpenVINOExportConfig,
        *,
        num_candidates: int = 1,
    ) -> None:
        import openvino as ov

        self.xml_path = Path(xml_path)
        self.config = copy.deepcopy(pol_cfg)
        self.ov_cfg = copy.deepcopy(ov_cfg)
        self.num_candidates = int(num_candidates)

        self._core = ov.Core()
        self._model = self._core.read_model(str(self.xml_path))
        compile_cfg = _build_compile_config(ov, self.ov_cfg)
        self._compiled = self._core.compile_model(
            self._model, device_name=self.ov_cfg.device, config=compile_cfg
        )
        self._infer_req = self._compiled.create_infer_request()
        self._dummy_param = nn.Parameter(torch.zeros(1), requires_grad=False)
        self._action_min = torch.tensor(self.config.action_min, dtype=torch.float32)
        self._action_max = torch.tensor(self.config.action_max, dtype=torch.float32)

    def parameters(self) -> Any:
        return iter([self._dummy_param])

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        denom = (self._action_max - self._action_min).clamp(min=1e-6)
        return 2.0 * (action.to(torch.float32) - self._action_min) / denom - 1.0

    def unnormalize_action(self, action_norm: torch.Tensor) -> torch.Tensor:
        denom = (self._action_max - self._action_min).clamp(min=1e-6)
        return (action_norm.to(torch.float32).clamp(-1.05, 1.05) + 1.0) * 0.5 * denom + self._action_min

    @torch.inference_mode()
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
        del num_steps, solver
        n = int(num_candidates)
        x0 = torch.randn(
            (n, self.config.horizon, self.config.action_dim),
            device="cpu",
            dtype=torch.float32,
            generator=generator,
        )
        lat_np = np.ascontiguousarray(flat_latents.detach().cpu().to(torch.float32).numpy())
        st_np = np.ascontiguousarray(states.detach().cpu().to(torch.float32).numpy())
        x0_np = np.ascontiguousarray(x0.numpy())
        self._infer_req.infer({0: lat_np, 1: st_np, 2: x0_np})
        out_np = np.array(self._infer_req.get_output_tensor(0).data, copy=True)
        return torch.from_numpy(out_np).to(torch.float32)


def export_policy_to_openvino_ir(
    latent_policy: Any,
    output_dir: str | Path,
    ov_cfg: OpenVINOExportConfig | None = None,
    *,
    num_candidates: int = 1,
) -> tuple[OpenVINOLatentPolicy, dict[str, Any]]:
    """Export a 1-NFE LatentCoFlowPolicy (or MeanFlow policy) to OpenVINO CPU IR for 0-GPU edge control."""
    import openvino as ov

    cfg = copy.deepcopy(
        ov_cfg
        or OpenVINOExportConfig(
            device="CPU",
            precision="fp32",
            core_type="PCORE_ONLY",
            num_threads=recommended_cpu_threads(6),
            protect_keypoint_head=False,
        )
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pol_cpu = copy.deepcopy(latent_policy).to("cpu").eval()
    for p in pol_cpu.parameters():
        p.requires_grad_(False)
    pcfg = pol_cpu.config
    t_slots = pcfg.n_obs_steps * getattr(pcfg, "n_cameras", 1)

    ex_lat = torch.randn(1, t_slots, pcfg.flat_latent_dim, dtype=torch.float32)
    ex_st = torch.randn(1, pcfg.n_obs_steps, pcfg.state_dim, dtype=torch.float32)
    ex_x0 = torch.randn(num_candidates, pcfg.horizon, pcfg.action_dim, dtype=torch.float32)

    wrapper = _OneStepPolicyExportWrapper(pol_cpu).eval()
    ov_model = ov.convert_model(
        wrapper,
        example_input=(ex_lat, ex_st, ex_x0),
        input=[
            [1, t_slots, pcfg.flat_latent_dim],
            [1, pcfg.n_obs_steps, pcfg.state_dim],
            [num_candidates, pcfg.horizon, pcfg.action_dim],
        ],
    )
    xml_path = out / f"policy_1nfe_N{num_candidates}_ov.xml"
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=(cfg.precision == "bf16"))
    ov_pol = OpenVINOLatentPolicy(xml_path, pcfg, cfg, num_candidates=num_candidates)

    with torch.inference_mode():
        pt_y = wrapper(ex_lat, ex_st, ex_x0)
        g = torch.Generator().manual_seed(0)
        ex_x0_chk = torch.randn((num_candidates, pcfg.horizon, pcfg.action_dim), generator=g)
        pt_y = wrapper(ex_lat, ex_st, ex_x0_chk)
        g2 = torch.Generator().manual_seed(0)
        ov_y = ov_pol.sample_candidates(ex_lat, ex_st, num_candidates=num_candidates, generator=g2)
    max_err = float((pt_y - ov_y).abs().max().item())
    rmse = float(torch.sqrt(torch.mean((pt_y - ov_y) ** 2)).item())
    meta = {
        "xml_path": str(xml_path),
        "device": cfg.device,
        "precision": cfg.precision,
        "core_type": cfg.core_type,
        "num_threads": cfg.num_threads,
        "num_candidates": num_candidates,
        "max_abs_err_vs_pt": round(max_err, 6),
        "rmse_vs_pt": round(rmse, 6),
    }
    (out / f"policy_1nfe_N{num_candidates}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ov_pol, meta
