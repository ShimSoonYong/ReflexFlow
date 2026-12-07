"""Sim-to-Real Hardware-in-the-Loop (HIL) Stress & Real-Time Edge Deadline Benchmark (Item 4).

Evaluates real-world deployment resilience without requiring a physically attached robot arm:
  1. Control-loop observation/actuation delay (delta in {0, 1, 2} control steps).
  2. Visual camera perturbations (photometric brightness/contrast drift, Gaussian sensor noise,
     and +-3px camera-mount vibration jitter).
  3. Proprioceptive encoder noise + actuator execution noise.
  4. Strict real-time deadline compliance (% of control steps <= 20ms [50Hz] and <= 10ms [100Hz])
     plus CPU-only edge deployment latency profiling.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from robot_intel.coflow.inference import CoFlowInferConfig, CoFlowWrapper
from robot_intel.coflow.model import CoFlowPolicy
from robot_intel.coflow.train import _extract_success


@dataclass
class Sim2RealStressConfig:
    name: str
    obs_delay_steps: int = 0
    img_noise_std: float = 0.0
    brightness_jitter: float = 0.0
    cam_jitter_px: int = 0
    state_noise_px: float = 0.0
    action_noise_px: float = 0.0


STRESS_PROFILES: list[Sim2RealStressConfig] = [
    Sim2RealStressConfig(name="clean_nominal"),
    Sim2RealStressConfig(name="delay_1step", obs_delay_steps=1),
    Sim2RealStressConfig(name="delay_2step", obs_delay_steps=2),
    Sim2RealStressConfig(
        name="visual_sensor_noise",
        img_noise_std=0.04,
        brightness_jitter=0.12,
        cam_jitter_px=3,
    ),
    Sim2RealStressConfig(
        name="combined_hil_stress",
        obs_delay_steps=1,
        img_noise_std=0.03,
        brightness_jitter=0.08,
        cam_jitter_px=2,
        state_noise_px=3.0,
        action_noise_px=3.0,
    ),
]


def _perturb_image(raw_hwc: np.ndarray, cfg: Sim2RealStressConfig, rng: np.random.Generator) -> np.ndarray:
    img = raw_hwc.astype(np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    if cfg.cam_jitter_px > 0:
        dy = int(rng.integers(-cfg.cam_jitter_px, cfg.cam_jitter_px + 1))
        dx = int(rng.integers(-cfg.cam_jitter_px, cfg.cam_jitter_px + 1))
        img = np.roll(np.roll(img, dy, axis=0), dx, axis=1)
    if cfg.brightness_jitter > 0.0:
        gain = float(1.0 + rng.uniform(-cfg.brightness_jitter, cfg.brightness_jitter))
        bias = float(rng.uniform(-cfg.brightness_jitter * 0.5, cfg.brightness_jitter * 0.5))
        img = img * gain + bias
    if cfg.img_noise_std > 0.0:
        img = img + rng.normal(0.0, cfg.img_noise_std, size=img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


@torch.inference_mode()
def evaluate_sim2real_stress(
    policy: CoFlowPolicy,
    infer_cfg: CoFlowInferConfig,
    stress_cfg: Sim2RealStressConfig,
    *,
    seeds: list[int],
    n_episodes: int = 30,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Run closed-loop PushT stress benchmark measuring SR, MaxR, overlap/jerk, and deadline compliance."""
    from lerobot.envs import close_envs, make_env, make_env_config
    from lerobot.utils.random_utils import set_seed

    if device_override is not None:
        policy = policy.to(device_override)
    device = next(policy.parameters()).device
    if device.type == "cpu":
        torch.set_num_threads(8)
    policy.eval()

    env_cfg = make_env_config("pusht", task="PushT-v0")
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    _, group = next(iter(envs.items()))
    _, env = next(iter(group.items()))
    max_steps = int(env.call("_max_episode_steps")[0])

    controller = CoFlowWrapper(policy, infer_cfg)
    seed_summaries: list[dict[str, Any]] = []

    try:
        for seed in seeds:
            set_seed(seed)
            rng = np.random.default_rng(seed + 777)
            controller.clear_diagnostics()
            step_times_ms: list[float] = []
            ep_succ: list[float] = []
            ep_maxr: list[float] = []

            for ep_i in range(n_episodes):
                ep_seed = seed + ep_i
                controller.reset()
                obs, _ = env.reset(seed=[ep_seed])
                delay_buf: deque[tuple[torch.Tensor, torch.Tensor]] = deque()
                done = False
                step = 0
                max_r = 0.0
                succ = False

                while not done and step < max_steps:
                    raw_img = obs["observation.image"][0] if "observation.image" in obs else obs["pixels"][0]
                    if raw_img.ndim == 3 and raw_img.shape[0] == 3 and raw_img.shape[2] != 3:
                        raw_img = np.transpose(raw_img, (1, 2, 0))
                    img_f = _perturb_image(raw_img, stress_cfg, rng)
                    img_t = torch.from_numpy(np.ascontiguousarray(img_f)).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32)

                    raw_st = np.asarray(obs.get("observation.state", obs.get("agent_pos"))[0], dtype=np.float32).copy()
                    if stress_cfg.state_noise_px > 0.0:
                        raw_st = np.clip(raw_st + rng.normal(0.0, stress_cfg.state_noise_px, size=raw_st.shape).astype(np.float32), 0.0, 512.0)
                    st_t = torch.from_numpy(raw_st).unsqueeze(0).to(device)

                    # Apply realistic observation/camera pipeline delay ring buffer
                    delay_buf.append((img_t, st_t))
                    if len(delay_buf) > stress_cfg.obs_delay_steps + 1:
                        delay_buf.popleft()
                    obs_img_use, obs_st_use = delay_buf[0]

                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        act_t = controller.select_action(obs_img_use, state=obs_st_use)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    step_times_ms.append((time.perf_counter() - t0) * 1000.0)

                    act_np = act_t.to("cpu", dtype=torch.float32).numpy()
                    if stress_cfg.action_noise_px > 0.0:
                        act_np = np.clip(act_np + rng.normal(0.0, stress_cfg.action_noise_px, size=act_np.shape).astype(np.float32), 0.0, 512.0)

                    obs, reward, terminated, truncated, info = env.step(act_np)
                    rv = float(reward[0])
                    if rv > max_r:
                        max_r = rv
                    if _extract_success(info):
                        succ = True
                    done = bool(terminated[0] or truncated[0])
                    step += 1

                ep_succ.append(1.0 if succ else 0.0)
                ep_maxr.append(max_r)

            st_arr = np.array(step_times_ms, dtype=float)
            diag = controller.diagnostics_summary()
            seed_summaries.append(
                {
                    "seed": seed,
                    "sr": float(np.mean(ep_succ) * 100.0),
                    "maxr": float(np.mean(ep_maxr)),
                    "p50_ms": float(np.percentile(st_arr, 50)),
                    "p95_ms": float(np.percentile(st_arr, 95)),
                    "p99_ms": float(np.percentile(st_arr, 99)),
                    "hz": float(1000.0 / max(np.mean(st_arr), 1e-6)),
                    "deadline_50hz_pct": float((st_arr <= 20.0).mean() * 100.0),
                    "deadline_100hz_pct": float((st_arr <= 10.0).mean() * 100.0),
                    "diag": diag,
                }
            )
    finally:
        close_envs(envs)

    return {
        "stress": asdict(stress_cfg),
        "device": str(device),
        "n_episodes_per_seed": n_episodes,
        "sr_mean": float(np.mean([s["sr"] for s in seed_summaries])),
        "sr_std": float(np.std([s["sr"] for s in seed_summaries])),
        "maxr_mean": float(np.mean([s["maxr"] for s in seed_summaries])),
        "p95_ms_mean": float(np.mean([s["p95_ms"] for s in seed_summaries])),
        "p99_ms_mean": float(np.mean([s["p99_ms"] for s in seed_summaries])),
        "hz_mean": float(np.mean([s["hz"] for s in seed_summaries])),
        "deadline_50hz_pct": float(np.mean([s["deadline_50hz_pct"] for s in seed_summaries])),
        "deadline_100hz_pct": float(np.mean([s["deadline_100hz_pct"] for s in seed_summaries])),
        "overlap_rms_mean": float(np.mean([s["diag"].get("mean_overlap_rms", 0.0) for s in seed_summaries])),
        "jerk_rms_mean": float(np.mean([s["diag"].get("mean_jerk_rms", 0.0) for s in seed_summaries])),
        "seeds": seed_summaries,
    }
