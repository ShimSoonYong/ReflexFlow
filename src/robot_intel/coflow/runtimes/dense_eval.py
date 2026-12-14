"""Unified closed-loop and 5-profile HIL evaluator for CoFlowDensePolicy + DenseRepViT."""

from __future__ import annotations

import gc
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robot_intel.coflow.compressors.dense_repvit import ste_quantize_hybrid_wire
from robot_intel.coflow.compressors.deployed import DeployedCPUEncoder
from robot_intel.coflow.inference import CoFlowInferConfig, select_coherent_chunk
from robot_intel.coflow.policies.dense_flow_dit import CoFlowDensePolicy
from robot_intel.coflow.runtimes.openvino_encoder import OpenVINOExportConfig, export_to_openvino_ir
from robot_intel.coflow.sim2real_bench import STRESS_PROFILES, Sim2RealStressConfig, _perturb_image
from robot_intel.env_paths import configure_local_env, project_root
from robot_intel.provenance import capture_provenance


def _make_env(suite: str):
    import gymnasium as gym

    if suite == "pusht":
        import gym_pusht  # noqa: F401

        return gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    if suite == "aloha_insertion":
        import gym_aloha  # noqa: F401

        return gym.make("gym_aloha/AlohaInsertion-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    if suite == "aloha_transfer":
        import gym_aloha  # noqa: F401

        return gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    raise ValueError(f"Unsupported single-env suite: {suite}")


def _extract_obs(obs: dict[str, Any], suite: str) -> tuple[torch.Tensor, torch.Tensor]:
    if suite == "pusht":
        img_np = np.asarray(obs["pixels"], dtype=np.float32) / 255.0
    else:
        pix = obs["pixels"]
        img_np = np.asarray(pix["top"] if isinstance(pix, dict) else pix, dtype=np.float32) / 255.0
    img_t = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).contiguous()
    st_t = torch.from_numpy(np.asarray(obs["agent_pos"], dtype=np.float32)).unsqueeze(0)
    return img_t, st_t


class DenseClosedLoopController:
    """Zero-vision-VRAM controller supporting PyTorch or OpenVINO CPU/iGPU/NPU encoder + CFG GPU policy."""

    def __init__(
        self,
        encoder: Any,
        policy: CoFlowDensePolicy,
        infer_cfg: CoFlowInferConfig,
        *,
        cfg_scale: float = 1.0,
        wire_dtype: str = "int8",
        consensus_mode: str = "da_tr",
    ) -> None:
        self.encoder = encoder
        self.policy = policy.eval()
        self.infer_cfg = infer_cfg
        self.cfg_scale = cfg_scale
        self.wire_dtype = wire_dtype
        self.consensus_mode = consensus_mode
        self.device = next(policy.parameters()).device
        self.kp_dim = policy.config.num_kp * 2
        self.t_obs = policy.config.n_obs_steps
        self.h_exec = infer_cfg.h_nom
        self.queue: deque[np.ndarray] = deque()
        self.lat_hist: deque[torch.Tensor] = deque(maxlen=self.t_obs)
        self.st_hist: deque[torch.Tensor] = deque(maxlen=self.t_obs)
        self.prev_tail_raw: torch.Tensor | None = None
        self.e2e_ms: list[float] = []
        self.enc_ms: list[float] = []

    def reset(self) -> None:
        self.queue.clear()
        self.lat_hist.clear()
        self.st_hist.clear()
        self.prev_tail_raw = None

    @torch.inference_mode()
    def select_action(self, img_cpu: torch.Tensor, state_cpu: torch.Tensor) -> np.ndarray:
        t0 = time.perf_counter()
        need_obs = len(self.queue) <= self.t_obs or len(self.lat_hist) < self.t_obs
        if need_obs:
            te0 = time.perf_counter()
            flat = self.encoder.encode(img_cpu, apply_transport_quant=False).to_flat()
            flat_q = ste_quantize_hybrid_wire(flat, self.kp_dim, grid_dtype=self.wire_dtype)
            self.enc_ms.append((time.perf_counter() - te0) * 1000.0)
            self.lat_hist.append(flat_q.to(self.device, non_blocking=True))
            self.st_hist.append(state_cpu.to(self.device, non_blocking=True))

        if not self.queue:
            while len(self.lat_hist) < self.t_obs:
                self.lat_hist.appendleft(self.lat_hist[0])
                self.st_hist.appendleft(self.st_hist[0])
            lat_seq = torch.stack(list(self.lat_hist), dim=1)
            st_seq = torch.stack(list(self.st_hist), dim=1)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                cands = self.policy.sample_candidates(
                    lat_seq,
                    st_seq,
                    num_candidates=self.infer_cfg.num_candidates,
                    num_steps=self.infer_cfg.num_steps,
                    solver=self.infer_cfg.solver,
                    cfg_scale=self.cfg_scale,
                )
            cands_f = cands.float()
            if self.consensus_mode == "mean" and cands_f.shape[0] > 1:
                chosen = cands_f.mean(dim=0)
                exec_h = self.h_exec
            else:
                # Re-anchor previous unexecuted tail into current chunk coordinate frame (exact for delta mode)
                prev_norm = (
                    self.policy.normalize_action(
                        self.policy.raw_to_target_action(self.prev_tail_raw.unsqueeze(0), st_seq)
                    )[0]
                    if self.prev_tail_raw is not None
                    else None
                )
                cands_norm = self.policy.normalize_action(
                    self.policy.raw_to_target_action(cands_f, st_seq.expand(cands_f.shape[0], -1, -1))
                )
                chosen_norm, exec_h, _ = select_coherent_chunk(cands_norm, prev_norm, self.infer_cfg)
                chosen = self.policy.target_to_raw_action(self.policy.unnormalize_action(chosen_norm.unsqueeze(0)), st_seq)[0]
            self.prev_tail_raw = chosen[exec_h:].detach() if exec_h < chosen.shape[0] else None
            act_np = chosen[:exec_h].cpu().numpy()
            for row in act_np:
                self.queue.append(row)

        act = self.queue.popleft()
        self.e2e_ms.append((time.perf_counter() - t0) * 1000.0)
        return act

    def telemetry(self) -> dict[str, float]:
        arr = np.asarray(self.e2e_ms, dtype=np.float64) if self.e2e_ms else np.array([0.0])
        enc = np.asarray(self.enc_ms, dtype=np.float64) if self.enc_ms else np.array([0.0])
        flat_d = self.policy.config.flat_latent_dim
        wire_bytes = self.kp_dim * 2 + (flat_d - self.kp_dim) * (1 if self.wire_dtype == "int8" else 2) + 2
        return {
            "e2e_mean_ms": round(float(np.mean(arr)), 3),
            "e2e_p50_ms": round(float(np.percentile(arr, 50)), 3),
            "e2e_p95_ms": round(float(np.percentile(arr, 95)), 3),
            "control_hz": round(float(1000.0 / max(1e-6, float(np.mean(arr)))), 2),
            "cpu_encode_mean_ms": round(float(np.mean(enc)), 3),
            "deadline_50hz_pct": round(float(np.mean(arr <= 20.0) * 100.0), 2),
            "deadline_100hz_pct": round(float(np.mean(arr <= 10.0) * 100.0), 2),
            "wire_bytes_per_frame": float(wire_bytes),
        }


def _build_runtime_encoder(enc_dir: Path, runtime: str, cache_dir: Path) -> Any:
    dep = DeployedCPUEncoder.from_pretrained(enc_dir, precision="fp32")
    if runtime == "pytorch":
        return dep
    target_map = {
        "ov_cpu_fp32": ("CPU", "fp32"),
        "ov_cpu_bf16": ("CPU", "bf16"),
        "ov_cpu_int8": ("CPU", "int8"),
        "ov_igpu": ("GPU.0", "fp16"),
        "ov_npu": ("NPU", "int8"),
        "full_ov": ("CPU", "bf16"),
    }
    ov_dev, ov_prec = target_map[runtime]
    exp_cfg = OpenVINOExportConfig(
        device=ov_dev,
        precision=ov_prec,
        core_type="PCORE_ONLY" if ov_dev == "CPU" else "ANY_CORE",
        cache_dir=str(cache_dir),
    )
    ov_enc, _ = export_to_openvino_ir(dep, cache_dir / f"{runtime}_ir", exp_cfg)
    return ov_enc


def evaluate_dense_checkpoint(
    *,
    suite: str,
    seed_dir: Path,
    eval_seed: int,
    n_episodes: int,
    runtime: str,
    codec: str,
    solver: str,
    num_steps: int,
    exec_horizon: int | None,
    num_candidates: int,
    cfg_scale: float,
    consensus_mode: str = "mean",
    stress_cfg: Sim2RealStressConfig | None = None,
) -> dict[str, Any]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pol_dir = (
        seed_dir / "meanflow_ex" / "ema_checkpoint"
        if (solver == "euler" and num_steps <= 2 and (seed_dir / "meanflow_ex" / "ema_checkpoint").exists())
        else seed_dir / "ema_checkpoint"
    )
    policy = CoFlowDensePolicy.from_pretrained(pol_dir, device=dev)
    encoder = _build_runtime_encoder(seed_dir / "cpu_encoder", runtime, seed_dir / "ov_cache")

    h_exec = exec_horizon or policy.config.n_action_steps
    infer_cfg = CoFlowInferConfig(
        num_candidates=num_candidates,
        num_steps=num_steps,
        solver=solver,
        h_nom=h_exec,
        h_min=h_exec,
        h_max=h_exec,
        blend_steps=0,
        trust_region_radius=(0.15 if suite == "pusht" else 0.45) if num_candidates > 1 else 0.0,
        adaptive_horizon=False,
        dispersion_adaptive=(num_candidates > 1),
    )
    wire_dtype = "fp16" if codec == "intra_fp16" else "int8"
    ctrl = DenseClosedLoopController(
        encoder, policy, infer_cfg, cfg_scale=cfg_scale, wire_dtype=wire_dtype, consensus_mode=consensus_mode
    )

    env = _make_env(suite)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    episodes: list[dict[str, Any]] = []
    max_steps = 300 if suite == "pusht" else 400
    rng = np.random.default_rng(eval_seed)
    try:
        for ep in range(n_episodes):
            obs, _ = env.reset(seed=eval_seed * 1000 + ep)
            ctrl.reset()
            obs_q: deque[tuple[torch.Tensor, torch.Tensor]] = deque()
            max_r = 0.0
            succ = False
            steps_taken = 0
            for _ in range(max_steps):
                img_t, st_t = _extract_obs(obs, suite)
                if stress_cfg is not None:
                    raw_hwc = img_t[0].permute(1, 2, 0).numpy()
                    pert_hwc = _perturb_image(raw_hwc, stress_cfg, rng)
                    img_t = torch.from_numpy(pert_hwc).permute(2, 0, 1).unsqueeze(0).contiguous()
                    if stress_cfg.state_noise_px > 0.0:
                        st_t = st_t + torch.from_numpy(
                            rng.normal(0.0, stress_cfg.state_noise_px, size=st_t.shape).astype(np.float32)
                        )
                    obs_q.append((img_t, st_t))
                    while len(obs_q) <= stress_cfg.obs_delay_steps:
                        obs_q.append((img_t, st_t))
                    img_t, st_t = obs_q.popleft()
                act = ctrl.select_action(img_t, st_t)
                if stress_cfg is not None and stress_cfg.action_noise_px > 0.0:
                    act = act + rng.normal(0.0, stress_cfg.action_noise_px, size=act.shape).astype(np.float32)
                obs, reward, terminated, truncated, info = env.step(act)
                max_r = max(max_r, float(reward))
                steps_taken += 1
                if bool(info.get("is_success", False)) or (suite == "pusht" and float(reward) >= 1.0 - 1e-6) or (suite != "pusht" and float(reward) >= 4.0 - 1e-6):
                    succ = True
                if terminated or truncated:
                    break
            episodes.append(
                {"episode_idx": ep, "seed": eval_seed * 1000 + ep, "success": succ, "max_reward": round(max_r, 4), "steps": steps_taken}
            )
    finally:
        env.close()

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / 1e6) if dev.type == "cuda" else 0.0
    tel = ctrl.telemetry()
    policy.cpu()
    del ctrl, policy, encoder
    if dev.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
    return {
        "seed": eval_seed,
        "suite": suite,
        "runtime": runtime,
        "n_episodes": len(episodes),
        "success_rate": float(np.mean([1.0 if e["success"] else 0.0 for e in episodes])),
        "mean_max_reward": float(np.mean([e["max_reward"] for e in episodes])),
        "peak_gpu_vram_mb": round(peak_vram_mb, 2),
        "telemetry": tel,
        "episodes": episodes,
    }


def run_dense_suite_eval(
    *,
    suite: str,
    ckpt_root: Path,
    out_dir: Path,
    seeds: list[int],
    n_episodes: int = 50,
    runtime: str = "ov_cpu_bf16",
    codec: str = "intra_int8",
    solver: str = "midpoint",
    num_steps: int = 2,
    exec_horizon: int | None = None,
    num_candidates: int = 4,
    cfg_scale: float = 1.0,
    consensus_mode: str = "mean",
    run_hil: bool = False,
) -> dict[str, Any]:
    configure_local_env(project_root())
    out_dir.mkdir(parents=True, exist_ok=True)
    if suite == "metaworld_mt10":
        from robot_intel.benchmarks.metaworld_suite import evaluate_dense_metaworld_mt10

        return evaluate_dense_metaworld_mt10(
            ckpt_root=ckpt_root,
            out_dir=out_dir,
            seeds=seeds,
            episodes_per_task=max(5, n_episodes // 10),
            runtime=runtime,
            solver=solver,
            num_steps=num_steps,
            num_candidates=num_candidates,
            cfg_scale=cfg_scale,
        )

    profiles = STRESS_PROFILES if run_hil else [None]
    all_summaries: dict[str, Any] = {}
    for prof in profiles:
        prof_name = prof.name if prof is not None else "clean"
        seed_rows = []
        for s in seeds:
            s_dir = ckpt_root / f"seed_{s}"
            row = evaluate_dense_checkpoint(
                suite=suite,
                seed_dir=s_dir,
                eval_seed=s,
                n_episodes=n_episodes,
                runtime=runtime,
                codec=codec,
                solver=solver,
                num_steps=num_steps,
                exec_horizon=exec_horizon,
                num_candidates=num_candidates,
                cfg_scale=cfg_scale,
                consensus_mode=consensus_mode,
                stress_cfg=prof,
            )
            seed_rows.append(row)
            fname = f"seed_{s}.json" if not run_hil else f"{prof_name}__seed_{s}.json"
            (out_dir / fname).write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")

        all_eps = [e for r in seed_rows for e in r["episodes"]]
        tel_agg = {
            k: round(float(np.mean([r["telemetry"][k] for r in seed_rows])), 3)
            for k in seed_rows[0]["telemetry"]
        }
        sr_mean = float(np.mean([r["success_rate"] for r in seed_rows]))
        sr_std = float(np.std([r["success_rate"] for r in seed_rows]))
        rew_mean = float(np.mean([r["mean_max_reward"] for r in seed_rows]))
        vram_max = float(np.max([r["peak_gpu_vram_mb"] for r in seed_rows]))
        agg = {
            "suite": suite,
            "profile": prof_name,
            "runtime": runtime,
            "seeds": seeds,
            "n_episodes": len(all_eps),
            "success_rate": sr_mean,
            "success_rate_std": sr_std,
            "mean_max_reward": rew_mean,
            "peak_gpu_vram_mb": vram_max,
            "telemetry": tel_agg,
            "episodes": all_eps,
            "provenance": capture_provenance(),
        }
        agg_name = "aggregate.json" if not run_hil else f"hil__{prof_name}.json"
        (out_dir / agg_name).write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
        all_summaries[prof_name] = {
            "sr_pct": round(sr_mean * 100.0, 2),
            "sr_std_pct": round(sr_std * 100.0, 2),
            "max_reward": round(rew_mean, 4),
            "hz": tel_agg["control_hz"],
            "p95_ms": tel_agg["e2e_p95_ms"],
            "vram_mb": vram_max,
        }
    return all_summaries
