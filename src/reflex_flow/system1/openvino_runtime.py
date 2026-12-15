"""OpenVINO CPU runtime for System-1 OmniRepDW vision + 1-NFE ReflexFlow policy (0 MB dGPU VRAM)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from reflex_flow.coflow.compressors.deployed import DeployedCPUEncoder
from reflex_flow.coflow.core.types import recommended_cpu_threads
from reflex_flow.coflow.runtimes.openvino_common import (
    OpenVINOExportConfig,
    build_compile_config,
    is_openvino_available,
)
from reflex_flow.system1.policy import ReflexFlowConfig, ReflexFlowPolicy


class _ReflexFlowTraceWrapper(nn.Module):
    """Static-input wrapper tracing 1-NFE ReflexFlowPolicy into OpenVINO IR."""

    def __init__(self, policy: ReflexFlowPolicy) -> None:
        super().__init__()
        self.policy = policy.eval()

    def forward(
        self,
        flat_latents: torch.Tensor,
        states: torch.Tensor,
        s2_plan: torch.Tensor,
        plan_mask: torch.Tensor,
        delay_age: torch.Tensor,
    ) -> torch.Tensor:
        return self.policy.forward(flat_latents, states, s2_plan, plan_mask, delay_age)


class _EncoderTraceWrapper(nn.Module):
    """Traces raw OmniRepDWCPUEncoder forward pass into a flat (B, D_flat) tensor."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder.eval()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images).to_flat()


def export_reflexflow_bundle_to_openvino(
    cpu_encoder: DeployedCPUEncoder,
    policy: ReflexFlowPolicy,
    export_dir: str | Path,
    cfg: OpenVINOExportConfig | None = None,
) -> dict[str, Any]:
    """Export both visual compressor and ReflexFlow policy to OpenVINO FP32 IR."""
    if not is_openvino_available():
        raise RuntimeError("openvino is not installed in the current environment")
    import openvino as ov

    exp_cfg = cfg or OpenVINOExportConfig(
        device="CPU",
        precision="fp32",
        num_threads=recommended_cpu_threads(8),
    )
    out = Path(export_dir)
    out.mkdir(parents=True, exist_ok=True)
    enc_cfg = cpu_encoder.cfg
    pol_cfg = policy.config

    # 1. Export visual compressor with batch = n_cameras for single-shot multi-camera encoding
    h, w = enc_cfg.image_size
    enc_mod = cpu_encoder.encoder.to("cpu").eval()
    enc_wrap = _EncoderTraceWrapper(enc_mod).eval()
    ex_img = torch.zeros((pol_cfg.n_cameras, 3, h, w), dtype=torch.float32)
    with torch.no_grad():
        ov_enc = ov.convert_model(enc_wrap, example_input=ex_img)
    ov.save_model(ov_enc, str(out / "cpu_encoder.xml"), compress_to_fp16=False)

    # 2. Export ReflexFlow 1-NFE policy
    pol_mod = policy.to("cpu").eval()
    pol_wrap = _ReflexFlowTraceWrapper(pol_mod).eval()
    t_slots = pol_cfg.n_obs_steps * pol_cfg.n_cameras
    ex_inputs = (
        torch.zeros((1, t_slots, pol_cfg.flat_latent_dim), dtype=torch.float32),
        torch.zeros((1, pol_cfg.n_obs_steps, pol_cfg.state_dim), dtype=torch.float32),
        torch.zeros((1, pol_cfg.horizon, pol_cfg.action_dim), dtype=torch.float32),
        torch.ones((1, 1), dtype=torch.float32),
        torch.zeros((1, 1), dtype=torch.float32),
    )
    with torch.no_grad():
        ov_pol = ov.convert_model(pol_wrap, example_input=ex_inputs)
    ov.save_model(ov_pol, str(out / "reflex_policy.xml"), compress_to_fp16=False)

    policy.save_pretrained(out / "policy_pt")
    cpu_encoder.save_pretrained(out / "encoder_pt")

    return {
        "export_dir": str(out),
        "n_cameras": pol_cfg.n_cameras,
        "image_size": [h, w],
        "threads": exp_cfg.num_threads,
        "precision": exp_cfg.precision,
    }


class OpenVINOReflexFlowRuntime:
    """Zero-dGPU-VRAM OpenVINO CPU runtime executing OmniRepDW + 1-NFE ReflexFlow >=100 Hz."""

    def __init__(
        self,
        export_dir: str | Path,
        *,
        num_threads: int | None = None,
        device: str = "CPU",
    ) -> None:
        if not is_openvino_available():
            raise RuntimeError("openvino is not installed")
        import openvino as ov

        root = Path(export_dir)
        self.config = ReflexFlowConfig.from_dict(
            json.loads((root / "policy_pt" / "config.json").read_text(encoding="utf-8"))
        )
        threads = num_threads if num_threads is not None else 2
        core = ov.Core()
        ov_cfg = OpenVINOExportConfig(
            device=device,
            precision="fp32",
            num_threads=int(threads),
            core_type="ANY_CORE",
        )
        ov_props = build_compile_config(ov, ov_cfg)

        self.enc_compiled = core.compile_model(core.read_model(str(root / "cpu_encoder.xml")), device, ov_props)
        self.pol_compiled = core.compile_model(core.read_model(str(root / "reflex_policy.xml")), device, ov_props)
        self.enc_req = self.enc_compiled.create_infer_request()
        self.pol_req = self.pol_compiled.create_infer_request()
        self.enc_out_port = self.enc_compiled.output(0)
        self.pol_out_port = self.pol_compiled.output(0)

        # Warm up OpenVINO CPU kernels so step-0 meets the 100 Hz (<10 ms) real-time budget.
        h_in, w_in = (96, 96)
        enc_shape = self.enc_compiled.input(0).get_partial_shape()
        if (
            enc_shape.rank.is_static
            and enc_shape.rank.get_length() == 4
            and enc_shape[2].is_static
            and enc_shape[3].is_static
        ):
            h_in, w_in = int(enc_shape[2].get_length()), int(enc_shape[3].get_length())
        d_img = np.zeros((self.config.n_cameras, 3, h_in, w_in), dtype=np.float32)
        d_lat = np.zeros((1, self.config.n_obs_steps * self.config.n_cameras, self.config.flat_latent_dim), dtype=np.float32)
        d_st = np.zeros((1, self.config.n_obs_steps, self.config.state_dim), dtype=np.float32)
        d_s2 = np.zeros((1, self.config.horizon, self.config.action_dim), dtype=np.float32)
        for _ in range(3):
            self.step_profiled(d_img, d_lat, d_st, d_s2, 1.0, 0.5)

    def encode_cameras(self, imgs_bchw: np.ndarray) -> np.ndarray:
        """Encode (n_cameras, 3, H, W) float32 [0,1] on CPU -> (n_cameras, flat_latent_dim) float32."""
        arr = np.ascontiguousarray(imgs_bchw, dtype=np.float32)
        res = self.enc_req.infer({0: arr})
        return np.asarray(res[self.enc_out_port], dtype=np.float32)

    def infer_action_chunk(
        self,
        flat_latents: np.ndarray,
        states: np.ndarray,
        s2_plan: np.ndarray,
        plan_mask: float,
        delay_age_norm: float,
    ) -> np.ndarray:
        """Run 1-NFE ReflexFlow policy on CPU -> (horizon, action_dim) float32."""
        inputs = {
            0: np.ascontiguousarray(flat_latents, dtype=np.float32),
            1: np.ascontiguousarray(states, dtype=np.float32),
            2: np.ascontiguousarray(s2_plan, dtype=np.float32),
            3: np.array([[float(plan_mask)]], dtype=np.float32),
            4: np.array([[float(delay_age_norm)]], dtype=np.float32),
        }
        res = self.pol_req.infer(inputs)
        out = np.asarray(res[self.pol_out_port], dtype=np.float32)
        return out[0]

    def step_profiled(
        self,
        imgs_bchw: np.ndarray,
        lat_hist: np.ndarray,
        state_hist: np.ndarray,
        s2_plan: np.ndarray,
        plan_mask: float,
        delay_age_norm: float,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Encode current frame(s) and infer 1-NFE chunk, returning (chunk, enc_flat, vis_ms, pol_ms)."""
        t0 = time.perf_counter()
        enc_flat = self.encode_cameras(imgs_bchw)
        t1 = time.perf_counter()
        vis_ms = (t1 - t0) * 1000.0

        n_c = self.config.n_cameras
        updated_lat = np.concatenate([lat_hist[:, n_c:], enc_flat[None, :, :]], axis=1)
        chunk = self.infer_action_chunk(updated_lat, state_hist, s2_plan, plan_mask, delay_age_norm)
        pol_ms = (time.perf_counter() - t1) * 1000.0
        return chunk, enc_flat, vis_ms, pol_ms
