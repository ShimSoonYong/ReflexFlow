"""Heterogeneous Sync & Async Pipelined CPU->GPU Runtime for CoFlow-Zip.

Evaluates CPU-side visual compression paired with GPU LatentCoFlowPolicy in closed-loop
control on PushT-v0 and AlohaInsertion-v0 (native 480x640), plus Sim-to-Real HIL stress
profiling (visual sensor noise, camera jitter, control delay, and 50Hz/100Hz deadlines).
"""

from __future__ import annotations

import datetime as dt
import queue
import threading
import time
from collections import deque
from dataclasses import asdict
from typing import Any

import cv2
import numpy as np
import torch

from robot_intel.coflow.cpu_compressor import (
    DeployedCPUEncoder,
    PackedLatentWire,
    PredictiveDeltaWireCodec,
    recommended_cpu_threads,
    unpack_wire_sequence_to_device,
)
from robot_intel.coflow.inference import CoFlowInferConfig, select_coherent_chunk
from robot_intel.coflow.latent_policy import LatentCoFlowPolicy
from robot_intel.coflow.sim2real_bench import Sim2RealStressConfig, _perturb_image
from robot_intel.coflow.train import _extract_success
from robot_intel.provenance import capture_provenance


class HeterogeneousCoFlowController:
    """Closed-loop controller coupling DeployedCPUEncoder (CPU) -> LatentCoFlowPolicy (GPU/CPU).

    Supports:
      - `sync_cpu_gpu`: CPU compresses RGB -> tiny fp16/int8 packet -> PCIe -> GPU flow sampling.
      - `async_pipelined`: Dedicated CPU worker thread overlaps frame compression with env/GPU work.
      - `cpu_only`: Both compressor and latent flow policy execute strictly on CPU (0 GPU VRAM).
    """

    def __init__(
        self,
        cpu_encoder: DeployedCPUEncoder,
        latent_policy: LatentCoFlowPolicy,
        infer_cfg: CoFlowInferConfig,
        *,
        mode: str = "sync_cpu_gpu",
        cpu_threads: int | None = None,
        lazy_encode: bool = True,
        delta_codec: PredictiveDeltaWireCodec | None = None,
    ) -> None:
        self.cpu_encoder = cpu_encoder
        self.policy = latent_policy
        self.infer_cfg = infer_cfg
        self.mode = mode
        self.cpu_threads = cpu_threads if cpu_threads is not None else recommended_cpu_threads()
        self.lazy_encode = lazy_encode
        self.delta_codec = delta_codec
        self.policy_device = next(latent_policy.parameters()).device

        self._t_obs = latent_policy.config.n_obs_steps
        self._n_cams = getattr(latent_policy.config, "n_cameras", 1)
        self._hist_slots = self._t_obs * self._n_cams
        self._latent_hist: deque[PackedLatentWire] = deque(maxlen=self._hist_slots)
        self._decoded_hist: deque[torch.Tensor] = deque(maxlen=self._hist_slots)
        self._state_hist: deque[torch.Tensor] = deque(maxlen=self._t_obs)
        self._action_queue: deque[torch.Tensor] = deque()
        # Overlap tail is ALWAYS stored in normalized [-1, 1] action coordinates for scale-invariant DA scoring
        self._prev_tail_norm: torch.Tensor | None = None

        # Telemetry
        self.cpu_encode_ms: list[float] = []
        self.h2d_ms: list[float] = []
        self.gpu_flow_ms: list[float] = []
        self.e2e_ms: list[float] = []
        self.overlaps: list[float] = []
        self.jerks: list[float] = []
        self.wire_bytes_sent: list[int] = []
        self.cpu_encode_calls: int = 0

        self._use_native_ov_async = (
            self.mode == "async_pipelined"
            and self._n_cams == 1
            and self.delta_codec is None
            and hasattr(self.cpu_encoder, "start_async")
            and hasattr(self.cpu_encoder, "wait_async_wire")
        )
        self._ov_async_t0: float = 0.0

        # Async worker state (for mode == "async_pipelined" when not using native OpenVINO C++ async)
        self._req_q: queue.Queue[list[torch.Tensor] | None] = queue.Queue(maxsize=2)
        self._res_q: queue.Queue[tuple[list[PackedLatentWire], float]] = queue.Queue(maxsize=2)
        self._worker: threading.Thread | None = None
        self._pending_async = False
        if self.mode == "async_pipelined" and not self._use_native_ov_async:
            self._start_worker()

    def _encode_frames_to_wires(self, frames: list[torch.Tensor]) -> tuple[list[PackedLatentWire], float]:
        t0 = time.perf_counter()
        pin = self.policy_device.type == "cuda"
        if self.delta_codec is not None:
            wires = []
            for f in frames:
                if self.delta_codec.can_static_skip(f):
                    wires.append(self.delta_codec.make_skip_wire(pin_memory=pin))
                else:
                    if hasattr(self.cpu_encoder, "encode_flat"):
                        flat_z = self.cpu_encoder.encode_flat(f)  # type: ignore[attr-defined]
                    else:
                        flat_z = self.cpu_encoder.encode(f, apply_transport_quant=False).to_flat()
                    wires.append(self.delta_codec.encode_latent(flat_z, img_cpu=f, pin_memory=pin))
        else:
            wires = [self.cpu_encoder.encode_wire(f, pin_memory=pin) for f in frames]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return wires, dt_ms

    def _start_worker(self) -> None:
        def _loop() -> None:
            torch.set_num_threads(self.cpu_threads)
            while True:
                item = self._req_q.get()
                if item is None:
                    self._req_q.task_done()
                    break
                wires, dt_ms = self._encode_frames_to_wires(item)
                self._res_q.put((wires, dt_ms))
                self._req_q.task_done()

        self._worker = threading.Thread(target=_loop, daemon=True)
        self._worker.start()

    def close(self) -> None:
        if self._use_native_ov_async and hasattr(self.cpu_encoder, "cancel_async"):
            self.cpu_encoder.cancel_async()
        if self._worker is not None:
            self._req_q.put(None)
            self._worker.join(timeout=2.0)
            self._worker = None

    def reset(self) -> None:
        self._latent_hist.clear()
        self._decoded_hist.clear()
        self._state_hist.clear()
        self._action_queue.clear()
        self._prev_tail_norm = None
        if self.delta_codec is not None:
            self.delta_codec.reset()
        if self._use_native_ov_async and hasattr(self.cpu_encoder, "cancel_async"):
            self.cpu_encoder.cancel_async()
        # Drain any stale async items
        while not self._res_q.empty():
            try:
                self._res_q.get_nowait()
            except queue.Empty:
                break
        self._pending_async = False

    def clear_telemetry(self) -> None:
        self.cpu_encode_ms.clear()
        self.h2d_ms.clear()
        self.gpu_flow_ms.clear()
        self.e2e_ms.clear()
        self.overlaps.clear()
        self.jerks.clear()
        self.wire_bytes_sent.clear()
        self.cpu_encode_calls = 0
        if self.delta_codec is not None:
            self.delta_codec.clear_telemetry()

    def needs_encode_next_step(self) -> bool:
        """Return True iff the next step's frame is needed in the upcoming replanning window."""
        if not self.lazy_encode:
            return True
        if len(self._latent_hist) < self._hist_slots:
            return True
        return len(self._action_queue) <= self._t_obs

    def submit_async_frame(self, img_cpu: torch.Tensor | list[torch.Tensor]) -> None:
        """Prefetch/compress next camera frame(s) on background CPU/OpenVINO worker."""
        if self.mode == "async_pipelined" and not self._pending_async and self.needs_encode_next_step():
            frames = img_cpu if isinstance(img_cpu, list) else [img_cpu]
            if self._use_native_ov_async:
                self._ov_async_t0 = time.perf_counter()
                self.cpu_encoder.start_async(frames[0])  # type: ignore[attr-defined]
            else:
                self._req_q.put(frames)
            self._pending_async = True

    @torch.inference_mode()
    def select_action(
        self,
        img_cpu: torch.Tensor | list[torch.Tensor],
        state_cpu: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Run one closed-loop control step: lazy/async CPU compress -> packed PCIe -> GPU latent flow."""
        t_step0 = time.perf_counter()
        frames = img_cpu if isinstance(img_cpu, list) else [img_cpu]

        # 1. CPU visual compression (zero GPU VRAM!) — skipped on mid-chunk steps when lazy_encode=True
        must_encode = (
            (not self.lazy_encode)
            or (len(self._latent_hist) < self._hist_slots)
            or (len(self._action_queue) < self._t_obs)
            or self._pending_async
        )
        if must_encode:
            if self.mode == "async_pipelined":
                if self._use_native_ov_async:
                    if not self._pending_async:
                        self._ov_async_t0 = time.perf_counter()
                        self.cpu_encoder.start_async(frames[0])  # type: ignore[attr-defined]
                        self._pending_async = True
                    pin = self.policy_device.type == "cuda"
                    wire = self.cpu_encoder.wait_async_wire(pin_memory=pin)  # type: ignore[attr-defined]
                    enc_ms = (time.perf_counter() - self._ov_async_t0) * 1000.0
                    wires = [wire]
                    self._pending_async = False
                else:
                    if not self._pending_async:
                        self._req_q.put(frames)
                        self._pending_async = True
                    wires, enc_ms = self._res_q.get()
                    self._pending_async = False
            else:
                wires, enc_ms = self._encode_frames_to_wires(frames)
            self.cpu_encode_ms.append(enc_ms)
            self.cpu_encode_calls += 1

            # Maintain compressed history strictly in genuine packed wire buffers
            if len(self._latent_hist) == 0:
                if self.delta_codec is not None:
                    dec_list = [
                        self.delta_codec.decode_wire_to_device(w, self.policy_device, non_blocking=True)
                        for w in wires
                    ]
                    for _ in range(self._t_obs):
                        for w, dz in zip(wires, dec_list, strict=True):
                            self._latent_hist.append(w)
                            self._decoded_hist.append(dz)
                        self._state_hist.append(state_cpu)
                else:
                    for _ in range(self._t_obs):
                        for w in wires:
                            self._latent_hist.append(w)
                        self._state_hist.append(state_cpu)
            else:
                for w in wires:
                    self._latent_hist.append(w)
                    if self.delta_codec is not None:
                        self._decoded_hist.append(
                            self.delta_codec.decode_wire_to_device(w, self.policy_device, non_blocking=True)
                        )
                self._state_hist.append(state_cpu)
        else:
            self.cpu_encode_ms.append(0.0)
            self._state_hist.append(state_cpu)

        # 2. If action chunk queue is empty, transfer genuine packed wire packets & sample on GPU
        if not self._action_queue:
            t_h2d0 = time.perf_counter()
            hist_wires = list(self._latent_hist)
            self.wire_bytes_sent.append(sum(w.wire_bytes() for w in hist_wires))
            if self.delta_codec is not None:
                lat_seq = torch.stack(list(self._decoded_hist), dim=1)
            else:
                lat_seq = unpack_wire_sequence_to_device(
                    hist_wires,
                    device=self.policy_device,
                    non_blocking=True,
                )
            st_seq = torch.stack(list(self._state_hist), dim=1).to(
                device=self.policy_device, dtype=torch.float32, non_blocking=True
            )
            if self.policy_device.type == "cuda":
                torch.cuda.synchronize()
            self.h2d_ms.append((time.perf_counter() - t_h2d0) * 1000.0)

            t_gpu0 = time.perf_counter()
            with torch.autocast(
                device_type=self.policy_device.type,
                dtype=torch.bfloat16,
                enabled=(self.policy_device.type == "cuda"),
            ):
                candidates = self.policy.sample_candidates(
                    lat_seq,
                    st_seq,
                    num_candidates=self.infer_cfg.num_candidates,
                    num_steps=self.infer_cfg.num_steps,
                    solver=self.infer_cfg.solver,
                    generator=generator,
                )
            if self.policy_device.type == "cuda":
                torch.cuda.synchronize()
            self.gpu_flow_ms.append((time.perf_counter() - t_gpu0) * 1000.0)

            # DA-CoFlow-Infer coherence selection strictly in normalized [-1, 1] space!
            cand_norm = self.policy.normalize_action(candidates.to(torch.float32))
            best_norm, h_exec, sel_diag = select_coherent_chunk(
                cand_norm,
                self._prev_tail_norm,
                self.infer_cfg,
            )
            self.overlaps.append(float(sel_diag.get("overlap_rms", 0.0)))
            self.jerks.append(float(sel_diag.get("jerk_rms", 0.0)))

            best_chunk = self.policy.unnormalize_action(best_norm)
            h_exec = min(h_exec, best_chunk.shape[0])
            for k in range(h_exec):
                self._action_queue.append(best_chunk[k : k + 1].to("cpu", dtype=torch.float32))
            if h_exec < best_norm.shape[0]:
                self._prev_tail_norm = best_norm[h_exec:].detach()
            else:
                self._prev_tail_norm = None
        else:
            self.h2d_ms.append(0.0)
            self.gpu_flow_ms.append(0.0)

        act = self._action_queue.popleft()
        self.e2e_ms.append((time.perf_counter() - t_step0) * 1000.0)
        return act

    def telemetry_summary(self) -> dict[str, float]:
        e2e = np.asarray(self.e2e_ms, dtype=np.float64) if self.e2e_ms else np.array([0.0])
        enc = np.asarray(self.cpu_encode_ms, dtype=np.float64) if self.cpu_encode_ms else np.array([0.0])
        enc_active = enc[enc > 0.0] if np.any(enc > 0.0) else np.array([0.0])
        h2d = np.asarray(self.h2d_ms, dtype=np.float64) if self.h2d_ms else np.array([0.0])
        gpu = np.asarray(self.gpu_flow_ms, dtype=np.float64) if self.gpu_flow_ms else np.array([0.0])
        gpu_active = gpu[gpu > 0.0] if np.any(gpu > 0.0) else np.array([0.0])
        mean_e2e = float(np.mean(e2e))
        mean_ov = round(float(np.mean(self.overlaps)) if self.overlaps else 0.0, 5)
        wire_per_frame = (
            float(np.mean(self.wire_bytes_sent)) / max(1, self._hist_slots)
            if self.wire_bytes_sent
            else float(self.cpu_encoder.cfg.packet_bytes())
        )
        out_tel: dict[str, Any] = {
            "e2e_mean_ms": round(mean_e2e, 3),
            "e2e_p50_ms": round(float(np.percentile(e2e, 50)), 3),
            "e2e_p95_ms": round(float(np.percentile(e2e, 95)), 3),
            "control_hz": round(1000.0 / max(1e-6, mean_e2e), 1),
            "cpu_encode_mean_ms": round(float(np.mean(enc)), 3),
            "cpu_encode_active_mean_ms": round(float(np.mean(enc_active)), 3),
            "cpu_encode_p95_ms": round(float(np.percentile(enc, 95)), 3),
            "cpu_encode_calls": int(self.cpu_encode_calls),
            "h2d_mean_ms": round(float(np.mean(h2d)), 4),
            "gpu_flow_active_mean_ms": round(float(np.mean(gpu_active)), 3),
            "deadline_50hz_pct": round(float(np.mean(e2e <= 20.0) * 100.0), 2),
            "deadline_100hz_pct": round(float(np.mean(e2e <= 10.0) * 100.0), 2),
            "mean_overlap_rms": mean_ov,
            "mean_overlap_mse": mean_ov,  # Legacy alias for older analysis scripts
            "mean_boundary_jerk": round(float(np.mean(self.jerks)) if self.jerks else 0.0, 5),
            "packet_bytes": int(self.cpu_encoder.cfg.packet_bytes()),
            "wire_bytes_per_frame": int(round(wire_per_frame)),
            "raw_frame_bytes": int(self.cpu_encoder.cfg.raw_frame_bytes()),
            "compression_ratio": round(
                float(self.cpu_encoder.cfg.raw_frame_bytes()) / max(1.0, wire_per_frame), 2
            ),
        }
        if self.delta_codec is not None:
            d_stats = self.delta_codec.stats()
            out_tel["delta_codec"] = d_stats
            out_tel["wire_bytes_per_frame"] = int(round(float(d_stats["mean_wire_bytes"])))
            out_tel["compression_ratio"] = round(
                float(self.cpu_encoder.cfg.raw_frame_bytes()) / max(1.0, float(d_stats["mean_wire_bytes"])), 2
            )
        return out_tel


def _extract_raw_img_and_state(
    obs: dict[str, Any], resize_hw: tuple[int, int] | None
) -> tuple[np.ndarray, np.ndarray]:
    if "observation.image" in obs:
        raw_img = obs["observation.image"][0]
    elif "observation.images.top" in obs:
        raw_img = obs["observation.images.top"][0]
    elif "pixels" in obs:
        px = obs["pixels"]
        raw_img = px["top"][0] if isinstance(px, dict) else px[0]
    else:
        raise KeyError(f"Unexpected obs keys: {list(obs.keys())}")

    if raw_img.ndim == 3 and raw_img.shape[0] == 3 and raw_img.shape[2] != 3:
        raw_hwc = np.transpose(raw_img, (1, 2, 0))
    else:
        raw_hwc = raw_img

    if resize_hw is not None and (raw_hwc.shape[0] != resize_hw[0] or raw_hwc.shape[1] != resize_hw[1]):
        raw_hwc = cv2.resize(raw_hwc, (resize_hw[1], resize_hw[0]), interpolation=cv2.INTER_AREA)

    raw_state = obs.get("observation.state", obs.get("agent_pos"))
    state_np = np.asarray(raw_state[0], dtype=np.float32)
    return raw_hwc, state_np


@torch.inference_mode()
def evaluate_heterogeneous_env(
    cpu_encoder: DeployedCPUEncoder,
    latent_policy: LatentCoFlowPolicy,
    infer_cfg: CoFlowInferConfig,
    *,
    env_type: str,
    env_task: str,
    experiment_name: str,
    seeds: list[int],
    n_episodes: int,
    resize_hw: tuple[int, int] | None = None,
    mode: str = "sync_cpu_gpu",
    cpu_threads: int = 8,
    stress_cfg: Sim2RealStressConfig | None = None,
    delta_codec: PredictiveDeltaWireCodec | None = None,
) -> list[dict[str, Any]]:
    """Closed-loop multi-seed eval for CPU-Compressed + GPU LatentCoFlowPolicy."""
    from lerobot.envs import close_envs, make_env, make_env_config
    from lerobot.utils.random_utils import set_seed

    torch.set_num_threads(cpu_threads)
    dev = next(latent_policy.parameters()).device
    if hasattr(latent_policy, "eval"):
        latent_policy.eval()

    env_cfg = make_env_config(env_type, task=env_task)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    _, group = next(iter(envs.items()))
    _, env = next(iter(group.items()))
    max_steps = int(env.call("_max_episode_steps")[0])

    controller = HeterogeneousCoFlowController(
        cpu_encoder,
        latent_policy,
        infer_cfg,
        mode=mode,
        cpu_threads=cpu_threads,
        delta_codec=delta_codec,
    )
    results: list[dict[str, Any]] = []
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M%S")

    try:
        for seed in seeds:
            set_seed(seed)
            rng = np.random.default_rng(seed + 777)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            controller.clear_telemetry()

            ep_results: list[dict[str, Any]] = []
            t0 = time.perf_counter()

            for ep_i in range(n_episodes):
                ep_seed = seed + ep_i
                controller.reset()
                obs, _ = env.reset(seed=[ep_seed])
                delay_buf: deque[tuple[torch.Tensor, torch.Tensor]] = deque()
                done, step, sum_r, max_r, succ = False, 0, 0.0, float("-inf"), False

                # In async_pipelined mode, submit initial frame immediately so worker starts overlapping!
                def _prep_obs_tensors(
                    r_hwc: np.ndarray,
                    s_np: np.ndarray,
                    *,
                    ep_rng: np.random.Generator = rng,
                    ep_delay: deque[tuple[torch.Tensor, torch.Tensor]] = delay_buf,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    if stress_cfg is not None:
                        img_f = _perturb_image(r_hwc, stress_cfg, ep_rng)
                        if stress_cfg.state_noise_px > 0.0:
                            s_np = s_np + ep_rng.normal(
                                0.0, stress_cfg.state_noise_px, size=s_np.shape
                            ).astype(np.float32)
                    else:
                        img_f = r_hwc.astype(np.float32)
                        if img_f.max() > 1.5:
                            img_f = img_f / 255.0
                    ic = torch.from_numpy(np.ascontiguousarray(img_f)).permute(2, 0, 1).unsqueeze(0)
                    sc = torch.from_numpy(np.ascontiguousarray(s_np)).unsqueeze(0)
                    if stress_cfg is not None and stress_cfg.obs_delay_steps > 0:
                        ep_delay.append((ic, sc))
                        if len(ep_delay) > stress_cfg.obs_delay_steps:
                            return ep_delay.popleft()
                        return ep_delay[0]
                    return ic, sc

                raw_hwc, state_np = _extract_raw_img_and_state(obs, resize_hw)
                next_pair: tuple[torch.Tensor, torch.Tensor] | None = _prep_obs_tensors(raw_hwc, state_np)
                if mode == "async_pipelined":
                    controller.submit_async_frame(next_pair[0])

                while not done and step < max_steps:
                    assert next_pair is not None
                    img_use, st_use = next_pair

                    act_t = controller.select_action(img_use, st_use)
                    act_np = act_t.numpy()
                    if stress_cfg is not None and stress_cfg.action_noise_px > 0.0:
                        act_np = act_np + rng.normal(0.0, stress_cfg.action_noise_px, size=act_np.shape).astype(np.float32)

                    obs, reward, terminated, truncated, info = env.step(act_np)
                    rv = float(reward[0])
                    sum_r += rv
                    max_r = max(max_r, rv)
                    if _extract_success(info):
                        succ = True
                    done = bool(terminated[0] or truncated[0])
                    step += 1

                    if not done and step < max_steps:
                        raw_hwc, state_np = _extract_raw_img_and_state(obs, resize_hw)
                        next_pair = _prep_obs_tensors(raw_hwc, state_np)
                        # Overlap next frame's CPU compression while simulator/post-step settles (clean + HIL!)
                        if mode == "async_pipelined":
                            controller.submit_async_frame(next_pair[0])

                ep_results.append(
                    {
                        "episode_idx": ep_i,
                        "seed": ep_seed,
                        "success": succ,
                        "sum_reward": round(sum_r, 4),
                        "max_reward": round(0.0 if max_r == float("-inf") else max_r, 4),
                        "steps": step,
                    }
                )

            wall = time.perf_counter() - t0
            peak_gpu_mb = float(torch.cuda.max_memory_allocated() / 1e6) if dev.type == "cuda" else 0.0
            tel = controller.telemetry_summary()
            sr = float(np.mean([1.0 if e["success"] else 0.0 for e in ep_results]))
            mean_mr = float(np.mean([e["max_reward"] for e in ep_results]))

            payload = {
                "run_id": f"{experiment_name}_s{seed}_{stamp}",
                "experiment_name": experiment_name,
                "arch": cpu_encoder.cfg.arch,
                "mode": mode,
                "env_type": env_type,
                "env_task": env_task,
                "stress_profile": stress_cfg.name if stress_cfg else "clean_nominal",
                "seed": seed,
                "n_episodes": len(ep_results),
                "success_rate": sr,
                "mean_max_reward": mean_mr,
                "peak_gpu_vram_mb": round(peak_gpu_mb, 2),
                "eval_wall_seconds": round(wall, 2),
                "telemetry": tel,
                "provenance": capture_provenance(
                    config_obj={
                        "compressor": cpu_encoder.cfg.to_dict(),
                        "policy": latent_policy.config.to_dict(),
                        "infer": asdict(infer_cfg),
                        "mode": mode,
                        "stress": stress_cfg.name if stress_cfg else "clean_nominal",
                    }
                ),
                "episodes": ep_results,
            }
            print(
                f"  [{experiment_name} s={seed} {mode}] SR={sr*100:.1f}% MaxR={mean_mr:.3f} "
                f"e2e_p50={tel['e2e_p50_ms']:.2f}ms enc={tel['cpu_encode_mean_ms']:.2f}ms "
                f"Hz={tel['control_hz']:.1f} GPU_VRAM={peak_gpu_mb:.1f}MB "
                f"zip={tel['compression_ratio']:.0f}x ({tel['packet_bytes']}B)",
                flush=True,
            )
            results.append(payload)
    finally:
        controller.close()
        close_envs(envs)

    return results
