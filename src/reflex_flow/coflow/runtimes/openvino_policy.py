"""OpenVINO IR exporter and zero-copy runtime for 0-GPU CPU-edge latent policies."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from reflex_flow.coflow.core.types import recommended_cpu_threads
from reflex_flow.coflow.runtimes.openvino_common import OpenVINOExportConfig, build_compile_config


class _PolicyExportWrapper(nn.Module):
    """Static-graph export wrapper for 1-NFE or multi-step latent flow sampling."""

    def __init__(self, policy: nn.Module, *, num_steps: int = 1, solver: str = "euler") -> None:
        super().__init__()
        self.policy = policy
        self.num_steps = max(1, int(num_steps))
        self.solver = solver

    def forward(self, flat_latents: torch.Tensor, states: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        pol: Any = self.policy
        cond = pol.encode_observations(flat_latents, states, training=False).expand(x0.shape[0], -1, -1)
        use_mf = bool(getattr(pol.config, "use_meanflow", False))
        x = x0
        n_cand = x0.shape[0]
        dt = 1.0 / float(self.num_steps)
        dt_vec = torch.full((n_cand,), dt, device=x0.device, dtype=x0.dtype) if use_mf else None
        dt_zero = torch.zeros((n_cand,), device=x0.device, dtype=x0.dtype) if use_mf else None
        for i in range(self.num_steps):
            tc = torch.full((n_cand,), float(i) * dt, device=x0.device, dtype=x0.dtype)
            if self.solver == "midpoint":
                v1 = pol.predict_velocity(x, tc, cond, dt=dt_zero) if use_mf else pol.predict_velocity(x, tc, cond)
                tm = torch.full((n_cand,), (float(i) + 0.5) * dt, device=x0.device, dtype=x0.dtype)
                v2 = (
                    pol.predict_velocity(x + 0.5 * dt * v1, tm, cond, dt=dt_zero)
                    if use_mf
                    else pol.predict_velocity(x + 0.5 * dt * v1, tm, cond)
                )
                x = x + dt * v2
            else:
                v1 = pol.predict_velocity(x, tc, cond, dt=dt_vec) if use_mf else pol.predict_velocity(x, tc, cond)
                x = x + dt * v1
        return pol.unnormalize_action(x.to(torch.float32))


class OpenVINOLatentPolicy:
    """Zero-copy OpenVINO CPU-edge latent policy implementing ActionFlowPolicy."""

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
        self._compiled = self._core.compile_model(
            self._model, device_name=self.ov_cfg.device, config=build_compile_config(ov, self.ov_cfg)
        )
        self._infer_req = self._compiled.create_infer_request()
        # Keep explicit references to ov.Tensor wrappers so NumPy `.data` views stay memory-safe.
        self._in0_tensor = self._infer_req.get_input_tensor(0)
        self._in1_tensor = self._infer_req.get_input_tensor(1)
        self._in2_tensor = self._infer_req.get_input_tensor(2)
        self._out0_tensor = self._infer_req.get_output_tensor(0)
        self._in0 = self._in0_tensor.data
        self._in1 = self._in1_tensor.data
        self._in2 = self._in2_tensor.data
        self._out0 = self._out0_tensor.data
        self._dummy_param = nn.Parameter(torch.zeros(1), requires_grad=False)
        self._action_min = torch.tensor(self.config.action_min or [0.0] * self.config.action_dim, dtype=torch.float32)
        self._action_max = torch.tensor(self.config.action_max or [1.0] * self.config.action_dim, dtype=torch.float32)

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
        x0 = torch.randn(
            (int(num_candidates), self.config.horizon, self.config.action_dim),
            device="cpu",
            dtype=torch.float32,
            generator=generator,
        )
        np.copyto(self._in0, flat_latents.detach().cpu().to(torch.float32).numpy())
        np.copyto(self._in1, states.detach().cpu().to(torch.float32).numpy())
        np.copyto(self._in2, x0.numpy())
        self._infer_req.infer()
        return torch.from_numpy(np.array(self._out0, copy=True)).to(torch.float32)


def export_policy_to_openvino_ir(
    latent_policy: Any,
    output_dir: str | Path,
    ov_cfg: OpenVINOExportConfig | None = None,
    *,
    num_candidates: int = 1,
    num_steps: int = 1,
    solver: str = "euler",
) -> tuple[OpenVINOLatentPolicy, dict[str, Any]]:
    """Export a LatentCoFlowPolicy to OpenVINO IR for 0-GPU CPU-edge deployment."""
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

    wrapper = _PolicyExportWrapper(pol_cpu, num_steps=num_steps, solver=solver).eval()
    ov_model = ov.convert_model(
        wrapper,
        example_input=(ex_lat, ex_st, ex_x0),
        input=[
            [1, t_slots, pcfg.flat_latent_dim],
            [1, pcfg.n_obs_steps, pcfg.state_dim],
            [num_candidates, pcfg.horizon, pcfg.action_dim],
        ],
    )
    step_tag = f"{solver}{num_steps}" if (num_steps > 1 or solver != "euler") else "1nfe"
    xml_path = out / f"policy_{step_tag}_N{num_candidates}_ov.xml"
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=(cfg.precision == "bf16"))
    ov_pol = OpenVINOLatentPolicy(xml_path, pcfg, cfg, num_candidates=num_candidates)

    with torch.inference_mode():
        g1 = torch.Generator().manual_seed(0)
        ex_x0_chk = torch.randn((num_candidates, pcfg.horizon, pcfg.action_dim), generator=g1)
        pt_y = wrapper(ex_lat, ex_st, ex_x0_chk)
        g2 = torch.Generator().manual_seed(0)
        ov_y = ov_pol.sample_candidates(ex_lat, ex_st, num_candidates=num_candidates, generator=g2)

    meta = {
        "xml_path": str(xml_path),
        "device": cfg.device,
        "precision": cfg.precision,
        "core_type": cfg.core_type,
        "num_threads": cfg.num_threads,
        "num_candidates": num_candidates,
        "num_steps": num_steps,
        "solver": solver,
        "max_abs_err_vs_pt": round(float((pt_y - ov_y).abs().max().item()), 6),
        "rmse_vs_pt": round(float(torch.sqrt(torch.mean((pt_y - ov_y) ** 2)).item()), 6),
    }
    (out / f"policy_{step_tag}_N{num_candidates}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ov_pol, meta
