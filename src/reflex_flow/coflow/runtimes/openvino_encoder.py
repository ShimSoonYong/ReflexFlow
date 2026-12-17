"""OpenVINO IR exporter and zero-copy visual encoder runtime (CPU, iGPU, NPU)."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from reflex_flow.coflow.codecs.wire import pack_flat_wire
from reflex_flow.coflow.compressors.deployed import DeployedCPUEncoder
from reflex_flow.coflow.compressors.learned import RepDWCPUEncoder
from reflex_flow.coflow.core.types import (
    CPUCompressorConfig,
    LatentPacket,
    PackedLatentWire,
    recommended_cpu_threads,
)
from reflex_flow.coflow.runtimes.openvino_common import (
    OpenVINOExportConfig,
    build_compile_config,
    collect_keypoint_ignored_scope,
)


class _FlatEncoderExportWrapper(nn.Module):
    """Static-shape export wrapper returning (B, flat_dim) with constant-folded coordinates."""

    def __init__(self, encoder: nn.Module, hw: tuple[int, int]) -> None:
        super().__init__()
        self.encoder = encoder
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
            f_fine_raw = enc.stage3_fine(enc.stage2(h1))
            f_coarse = enc.stage4_coarse(f_fine_raw)
            up = torch.nn.functional.interpolate(
                enc.fpn_lat(f_coarse), size=f_fine_raw.shape[-2:], mode="bilinear", align_corners=False
            )
            return enc.bottleneck(f_fine_raw + up, f_coarse).to_flat()
        return self.encoder(img).to_flat()


class OpenVINOCPUEncoder:
    """Zero-copy OpenVINO visual encoder implementing VisualEncoder with C++ async InferRequest."""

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
        self._compiled = self._core.compile_model(
            self._model, device_name=self.ov_cfg.device, config=build_compile_config(ov, self.ov_cfg)
        )
        self._infer_req = self._compiled.create_infer_request()
        self._async_req = self._compiled.create_infer_request()
        # Keep explicit references to ov.Tensor wrappers so NumPy `.data` views stay memory-safe.
        self._sync_in_tensor = self._infer_req.get_input_tensor(0)
        self._sync_out_tensor = self._infer_req.get_output_tensor(0)
        self._async_in_tensor = self._async_req.get_input_tensor(0)
        self._async_out_tensor = self._async_req.get_output_tensor(0)
        self._sync_in_data = self._sync_in_tensor.data
        self._sync_out_data = self._sync_out_tensor.data
        self._async_in_data = self._async_in_tensor.data
        self._async_out_data = self._async_out_tensor.data
        self._async_in_flight = False

    def _to_nchw_np(self, img_cpu: torch.Tensor) -> np.ndarray:
        x = img_cpu.detach().to(device="cpu", dtype=torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        return np.ascontiguousarray(x.numpy())

    def encode_flat(self, img_cpu: torch.Tensor) -> torch.Tensor:
        arr = self._to_nchw_np(img_cpu)
        if arr.shape[0] == 1:
            np.copyto(self._sync_in_data, arr)
            self._infer_req.infer()
            return torch.from_numpy(np.array(self._sync_out_data, copy=True)).to(torch.float32)
        outs = []
        for i in range(arr.shape[0]):
            np.copyto(self._sync_in_data, arr[i : i + 1])
            self._infer_req.infer()
            outs.append(np.array(self._sync_out_data, copy=True))
        return torch.from_numpy(np.concatenate(outs, axis=0)).to(torch.float32)

    def encode(self, img_cpu: torch.Tensor, *, apply_transport_quant: bool = True) -> LatentPacket:
        pkt = LatentPacket.from_flat(self.encode_flat(img_cpu), self.cfg)
        return pkt.quantize_roundtrip(self.cfg.latent_dtype) if apply_transport_quant else pkt

    def encode_wire(self, img_cpu: torch.Tensor, *, pin_memory: bool = False) -> PackedLatentWire:
        wire = pack_flat_wire(self.encode_flat(img_cpu), self.cfg.latent_dtype)
        return wire.pin_memory() if pin_memory else wire

    def start_async(self, img_cpu: torch.Tensor) -> None:
        np.copyto(self._async_in_data, self._to_nchw_np(img_cpu))
        self._async_req.start_async()
        self._async_in_flight = True

    def wait_async_flat(self) -> torch.Tensor:
        if not self._async_in_flight:
            raise RuntimeError("wait_async_flat called with no OpenVINO request in flight")
        self._async_req.wait()
        self._async_in_flight = False
        return torch.from_numpy(np.array(self._async_out_data, copy=True)).to(torch.float32)

    def wait_async_wire(self, *, pin_memory: bool = False) -> PackedLatentWire:
        wire = pack_flat_wire(self.wait_async_flat(), self.cfg.latent_dtype)
        return wire.pin_memory() if pin_memory else wire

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
        comp_cfg = CPUCompressorConfig.from_dict(json.loads((src / "compressor_config.json").read_text(encoding="utf-8")))
        ov_cfg = OpenVINOExportConfig.from_dict(json.loads((src / "openvino_config.json").read_text(encoding="utf-8")))
        if device is not None:
            ov_cfg.device = device
        if core_type is not None:
            ov_cfg.core_type = core_type
        if num_threads is not None:
            ov_cfg.num_threads = num_threads
        return cls(src / "encoder_ov.xml", comp_cfg, ov_cfg)


def export_to_openvino_ir(
    deployed_encoder: DeployedCPUEncoder,
    output_dir: str | Path,
    ov_cfg: OpenVINOExportConfig | None = None,
    *,
    calibration_images: Iterable[torch.Tensor | np.ndarray] | None = None,
) -> tuple[OpenVINOCPUEncoder, dict[str, Any]]:
    """Export a DeployedCPUEncoder to OpenVINO IR with optional NNCF INT8 quantization."""
    import openvino as ov

    cfg = copy.deepcopy(ov_cfg or OpenVINOExportConfig(num_threads=recommended_cpu_threads(6)))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    enc_copy = copy.deepcopy(deployed_encoder.encoder).to("cpu").eval()
    comp_cfg = copy.deepcopy(deployed_encoder.cfg)
    fuse_fn = getattr(enc_copy, "fuse_reparam", None)
    if callable(fuse_fn) and not getattr(enc_copy, "deploy", False):
        fuse_fn()
        comp_cfg.reparam_fused = True
    for p in enc_copy.parameters():
        p.requires_grad_(False)

    h, w = comp_cfg.image_size
    wrapper = _FlatEncoderExportWrapper(enc_copy, (h, w)).eval()
    ov_model = ov.convert_model(wrapper, example_input=torch.rand(1, 3, h, w), input=[1, 3, h, w])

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
            cal_list = [rng.random((1, 3, h, w), dtype=np.float32) for _ in range(min(32, cfg.calibration_samples))]

        cal_ds = nncf.Dataset(cal_list, lambda x: x)
        ignored_scope = (
            collect_keypoint_ignored_scope(ov_model, protect_bottleneck=cfg.protect_bottleneck_head)
            if cfg.protect_keypoint_head
            else None
        )
        preset = (
            nncf.QuantizationPreset.MIXED if cfg.quant_preset == "mixed" else nncf.QuantizationPreset.PERFORMANCE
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
    rng_v = torch.Generator().manual_seed(123)
    val_imgs = torch.rand(8, 3, h, w, generator=rng_v)
    with torch.inference_mode():
        pt_all = torch.cat([wrapper(val_imgs[i : i + 1]) for i in range(8)], dim=0)
        ov_all = torch.cat([ov_enc.encode_flat(val_imgs[i : i + 1]) for i in range(8)], dim=0)

    k2 = comp_cfg.num_kp * 2
    meta = {
        "xml_path": str(xml_path),
        "arch": comp_cfg.arch,
        "image_size": list(comp_cfg.image_size),
        "device": cfg.device,
        "precision": cfg.precision,
        "core_type": cfg.core_type,
        "num_threads": cfg.num_threads,
        "protect_keypoint_head": cfg.protect_keypoint_head,
        "cosine_sim_vs_pt": round(float(torch.nn.functional.cosine_similarity(pt_all, ov_all, dim=-1).mean().item()), 6),
        "kp_mae_vs_pt": round(float((pt_all[:, :k2] - ov_all[:, :k2]).abs().mean().item()), 6),
        "flat_rmse_vs_pt": round(float(torch.sqrt(torch.mean((pt_all - ov_all) ** 2)).item()), 6),
        "max_abs_err_vs_pt": round(float((pt_all - ov_all).abs().max().item()), 6),
    }
    (out / "openvino_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ov_enc, meta
