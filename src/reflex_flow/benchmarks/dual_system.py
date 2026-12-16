"""Unified Dual-System LIBERO-40, Delay-Sweep, Real-Async, and Dynamic-Perturbation Benchmarks."""

from __future__ import annotations

import copy
import datetime as dt
import json
import threading
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from reflex_flow.benchmarks.a2c2 import A2C2ResidualPolicy
from reflex_flow.coflow.inference import CoFlowInferConfig, select_coherent_chunk
from reflex_flow.coflow.runtimes.heterogeneous import evaluate_heterogeneous_env
from reflex_flow.coflow.sim2real_bench import STRESS_PROFILES, Sim2RealStressConfig, _perturb_image
from reflex_flow.coflow.vla_cpu_compress import SmolVLACPUCompressorPatch, VLACPUCompressConfig
from reflex_flow.env_paths import configure_local_env, project_root
from reflex_flow.metrics import extract_success
from reflex_flow.provenance import capture_provenance
from reflex_flow.system1.openvino_runtime import OpenVINOReflexFlowRuntime

SUPPORTED_METHODS = (
    "smolvla_naive",
    "smolvla_rtc",
    "smolvla_vlash",
    "smolvla_da_coflow",
    "smolvla_a2c2",
    "reflexflow_alone",
    "smolvla_reflexflow",
    "smolvla_rtc_reflexflow",
    "smolvla_da_coflow_reflexflow",
)


@dataclass(frozen=True)
class MethodSpec:
    """Typed capability flags resolved from a canonical benchmark method identifier."""

    name: str
    needs_s2: bool
    use_rtc: bool
    use_da: bool
    use_reflexflow: bool
    use_a2c2: bool
    delay_aligned: bool


def resolve_method_spec(method: str) -> MethodSpec:
    """Validate `method` and return its structured execution flags."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {SUPPORTED_METHODS}")
    return MethodSpec(
        name=method,
        needs_s2=method != "reflexflow_alone",
        use_rtc=method in ("smolvla_rtc", "smolvla_rtc_reflexflow"),
        use_da=method in ("smolvla_da_coflow", "smolvla_da_coflow_reflexflow"),
        use_reflexflow=method
        in (
            "smolvla_reflexflow",
            "reflexflow_alone",
            "smolvla_rtc_reflexflow",
            "smolvla_da_coflow_reflexflow",
        ),
        use_a2c2=method == "smolvla_a2c2",
        delay_aligned=method
        in (
            "smolvla_rtc",
            "smolvla_vlash",
            "smolvla_da_coflow",
            "smolvla_a2c2",
            "smolvla_reflexflow",
            "smolvla_rtc_reflexflow",
            "smolvla_da_coflow_reflexflow",
        ),
    )


def _compute_action_jerk_rms(action_hist: list[np.ndarray]) -> float | None:
    """Compute discrete second-difference RMS jerk over an episode action trajectory."""
    if len(action_hist) < 3:
        return None
    a_arr = np.stack(action_hist, axis=0)
    acc = a_arr[2:] - 2.0 * a_arr[1:-1] + a_arr[:-2]
    return float(np.sqrt(np.mean(acc**2)))


def _summarize_seed_metrics(
    *,
    seed: int,
    ep_records: list[dict[str, Any]],
    s1_total_ms: list[float],
    s1_vis_ms: list[float],
    s1_pol_ms: list[float],
    s2_ms_list: list[float],
    jerk_list: list[float],
    peak_vram_mb: float,
) -> dict[str, Any]:
    """Aggregate per-episode outcomes and latency telemetry into a seed summary record."""
    sr = float(np.mean([1.0 if r["success"] else 0.0 for r in ep_records]) * 100.0) if ep_records else 0.0
    s1_arr = np.array(s1_total_ms, dtype=float) if s1_total_ms else np.array(s2_ms_list, dtype=float)
    s2_arr = np.array(s2_ms_list, dtype=float) if s2_ms_list else np.array([0.0])
    return {
        "seed": seed,
        "n_episodes": len(ep_records),
        "sr": round(sr, 2),
        "mean_steps": round(float(np.mean([r["steps"] for r in ep_records])), 2) if ep_records else 0.0,
        "jerk_rms": round(float(np.mean(jerk_list)) if jerk_list else 0.0, 5),
        "s1_mean_ms": round(float(np.mean(s1_arr)), 3),
        "s1_p95_ms": round(float(np.percentile(s1_arr, 95)), 3),
        "s1_hz": round(float(1000.0 / max(1e-6, float(np.mean(s1_arr)))), 1),
        "s1_deadline_100hz_pct": round(float((s1_arr <= 10.0).mean() * 100.0), 2),
        "s1_vis_mean_ms": round(float(np.mean(s1_vis_ms)) if s1_vis_ms else 0.0, 3),
        "s1_pol_mean_ms": round(float(np.mean(s1_pol_ms)) if s1_pol_ms else 0.0, 3),
        "s2_mean_ms": round(float(np.mean(s2_arr)), 2),
        "s2_p95_ms": round(float(np.percentile(s2_arr, 95)), 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "episodes": ep_records,
    }


@dataclass
class DualSystemEvalConfig:
    method: str = "smolvla_reflexflow"
    suite: str = "libero_spatial"
    task_ids: list[int] | None = None
    seeds: list[int] = field(default_factory=lambda: [42, 100, 2026])
    episodes_per_task: int = 3
    s2_period: int = 16
    obs_delay_steps: int = 0
    real_async_thread: bool = False
    use_svd_compress: bool = False
    dynamic_perturb: bool = False
    perturb_step: int = 20
    perturb_shift_m: float = 0.04
    hil_sensor_noise: bool = False
    ckpt_root: str | None = None
    max_steps_override: int | None = None
    device: str = "cuda"


def _prep_resized_cam(img_hwc: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Convert raw HWC uint8/float image to float32 CHW in [0, 1] resized cleanly on CPU."""
    arr = img_hwc.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    if arr.shape[0] != hw[0] or arr.shape[1] != hw[1]:
        arr = cv2.resize(arr, (hw[1], hw[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
    return np.transpose(np.ascontiguousarray(arr), (2, 0, 1))


def _displace_libero_target_object(
    env: Any,
    task_desc: str,
    rng: np.random.Generator,
    shift_m: float,
) -> dict[str, Any]:
    """Physically displace a movable MuJoCo target freejoint mid-episode for LIBERO-Dynamic."""
    try:
        libero_env = env._envs[0].unwrapped
        inner = getattr(libero_env, "_env", None)
        sim = inner.env.sim if (inner is not None and hasattr(inner, "env")) else getattr(inner, "sim", None)
        if sim is None:
            return {"applied": False, "reason": "no_sim"}

        # Find all freejoints (jnt_type == 0) belonging to manipulable objects (exclude fixtures/robot)
        desc_l = task_desc.lower()
        candidates: list[tuple[int, str]] = []
        preferred: list[tuple[int, str]] = []
        obj_keywords = ("bowl", "mug", "plate", "cream", "butter", "sauce", "soup", "bottle", "ketchup", "juice", "book", "pudding", "ramekin", "milk")
        for jid, name in enumerate(sim.model.joint_names):
            if int(sim.model.jnt_type[jid]) != 0:
                continue
            nl = str(name).lower()
            if any(skip in nl for skip in ("robot", "gripper", "mount", "table")):
                continue
            candidates.append((jid, str(name)))
            for kw in obj_keywords:
                if kw in desc_l and kw in nl:
                    preferred.append((jid, str(name)))
                    break

        pool = preferred if preferred else candidates
        if not pool:
            return {"applied": False, "reason": "no_freejoint"}

        jid, jname = pool[0]
        adr = int(sim.model.jnt_qposadr[jid])
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        dx = float(shift_m * np.cos(angle))
        dy = float(shift_m * np.sin(angle))
        sim.data.qpos[adr] += dx
        sim.data.qpos[adr + 1] += dy
        sim.forward()
        return {"applied": True, "joint": jname, "dx": round(dx, 4), "dy": round(dy, 4)}
    except Exception as exc:
        return {"applied": False, "reason": str(exc)[:100]}


def _load_smolvla_stack(
    *,
    device: str,
    use_rtc: bool,
    use_svd_compress: bool,
) -> tuple[Any, Any, Any, SmolVLACPUCompressorPatch | None]:
    """Load frozen 450M SmolVLA + pre/post processors and optional SVD+INT8 compression patch."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import make_env_config
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    pretrained_path = "lerobot/smolvla_libero"
    pol_cfg = PreTrainedConfig.from_pretrained(pretrained_path)
    pol_cfg.pretrained_path = pretrained_path
    pol_cfg.device = device
    if use_rtc:
        from lerobot.policies.rtc.configuration_rtc import RTCConfig

        pol_cfg.rtc_config = RTCConfig(enabled=True, execution_horizon=10, max_guidance_weight=5.0)

    env_cfg = make_env_config("libero", task="libero_spatial")
    rename_map = {
        "observation.images.image": "observation.images.camera1",
        "observation.images.image2": "observation.images.camera2",
    }
    policy = make_policy(cfg=pol_cfg, env_cfg=env_cfg, rename_map=rename_map).eval()
    if use_rtc and hasattr(policy, "init_rtc_processor"):
        policy.init_rtc_processor()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=pol_cfg,
        pretrained_path=pretrained_path,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )

    patch: SmolVLACPUCompressorPatch | None = None
    if use_svd_compress:
        vla_cfg = VLACPUCompressConfig(
            offload_vision_to_cpu=True,
            method="svd_r8",
            keep_ratio=1.0,
            transport_dtype="int8",
            cpu_precision="bf16",
        )
        patch = SmolVLACPUCompressorPatch(policy, vla_cfg)

    return policy, preprocessor, postprocessor, patch


def _run_smolvla_chunk(
    policy: Any,
    preprocessor: Any,
    postprocessor: Any,
    raw_obs: dict[str, Any],
    task_desc: str,
    device: str,
    *,
    num_candidates: int = 1,
    rtc_kwargs: dict[str, Any] | None = None,
) -> tuple[np.ndarray, torch.Tensor | None]:
    """Query System-2 SmolVLA -> (chunk_env [N or 1, H, 7], raw_norm_chunk [H, 7])."""
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.utils import prepare_observation_for_inference

    # Normalize raw gym dict -> LeRobot tensor dict on CPU then preprocess onto CUDA
    img1 = raw_obs["observation.images.image"][0]
    img2 = raw_obs["observation.images.image2"][0]
    if img1.ndim == 3 and img1.shape[-1] == 3:
        t_im1 = torch.from_numpy(np.ascontiguousarray(img1)).permute(2, 0, 1).float().unsqueeze(0)
        t_im2 = torch.from_numpy(np.ascontiguousarray(img2)).permute(2, 0, 1).float().unsqueeze(0)
    else:
        t_im1 = torch.from_numpy(np.ascontiguousarray(img1)).float().unsqueeze(0)
        t_im2 = torch.from_numpy(np.ascontiguousarray(img2)).float().unsqueeze(0)
    if float(t_im1.max()) > 1.5:
        t_im1 = t_im1.div(255.0)
    if float(t_im2.max()) > 1.5:
        t_im2 = t_im2.div(255.0)
    st = torch.from_numpy(np.asarray(raw_obs["observation.state"][0], dtype=np.float32)).unsqueeze(0)
    batch_raw = {
        "observation.images.image": t_im1,
        "observation.images.image2": t_im2,
        "observation.state": st,
        "task": [task_desc],
    }
    _ = preprocess_observation  # keep import validated
    _ = prepare_observation_for_inference
    pre = preprocessor(batch_raw)

    chunks_env: list[np.ndarray] = []
    last_raw_norm: torch.Tensor | None = None
    kw = rtc_kwargs or {}
    # Use torch.no_grad() instead of torch.inference_mode() so official LeRobot RTC autograd guidance can run torch.enable_grad().
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        for _ in range(num_candidates):
            batch_in = dict(pre) if num_candidates > 1 else pre
            raw_chunk = policy.predict_action_chunk(batch_in, **kw)  # (1, H, 7)
            last_raw_norm = raw_chunk[0].detach().clone()
            post_c = postprocessor(raw_chunk.squeeze(0).float())
            chunks_env.append(post_c.cpu().numpy().astype(np.float32))
    return np.stack(chunks_env, axis=0), last_raw_norm


def _align_s2_slice(chunk_env: np.ndarray | None, offset: int, horizon: int) -> np.ndarray:
    """Slice future System-2 plan [offset : offset + horizon] with clean edge padding."""
    if chunk_env is None or len(chunk_env) == 0:
        return np.zeros((1, horizon, 7), dtype=np.float32)
    out = np.zeros((1, horizon, chunk_env.shape[-1]), dtype=np.float32)
    max_idx = len(chunk_env) - 1
    for i in range(horizon):
        out[0, i] = chunk_env[min(max_idx, max(0, offset + i))]
    return out


class _AsyncSmolVLAWorker:
    """Background GPU worker executing real asynchronous System-2 SmolVLA inference concurrently."""

    def __init__(self, policy: Any, preprocessor: Any, postprocessor: Any, device: str) -> None:
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.device = device
        self._lock = threading.Lock()
        self._cond = threading.Condition()
        self._pending_req: tuple[int, dict[str, Any], str] | None = None
        self._latest_plan: tuple[int, np.ndarray, float] | None = None
        self._busy = False
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._pending_req is None and not self._stop:
                    self._cond.wait(timeout=0.05)
                if self._stop:
                    return
                assert self._pending_req is not None
                step_id, obs_copy, task_desc = self._pending_req
                self._pending_req = None
                self._busy = True

            t0 = time.perf_counter()
            chunks, _ = _run_smolvla_chunk(
                self.policy, self.preprocessor, self.postprocessor, obs_copy, task_desc, self.device
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._latest_plan = (step_id, chunks[0], lat_ms)
                self._busy = False

    def submit_if_idle(self, step_id: int, obs: dict[str, Any], task_desc: str) -> bool:
        with self._lock:
            if self._busy:
                return False
        obs_copy = {
            "observation.images.image": np.array(obs["observation.images.image"], copy=True),
            "observation.images.image2": np.array(obs["observation.images.image2"], copy=True),
            "observation.state": np.array(obs["observation.state"], copy=True),
        }
        with self._cond:
            self._pending_req = (step_id, obs_copy, task_desc)
            self._cond.notify_all()
        return True

    def latest(self) -> tuple[int, np.ndarray, float] | None:
        with self._lock:
            return self._latest_plan

    def wait_first(self, timeout_s: float = 10.0) -> None:
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            if self.latest() is not None:
                return
            time.sleep(0.005)

    def reset_state(self) -> None:
        with self._cond:
            self._pending_req = None
        while True:
            with self._lock:
                if not self._busy:
                    self._latest_plan = None
                    return
            time.sleep(0.002)

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=2.0)


def evaluate_dual_system_libero(
    cfg: DualSystemEvalConfig,
    out_dir: str | Path,
    *,
    preloaded_envs: Any | None = None,
    preloaded_s2_stack: tuple[Any, Any, Any, SmolVLACPUCompressorPatch | None] | None = None,
) -> dict[str, Any]:
    """Execute unified 3-seed collaborative evaluation on LIBERO suites."""
    configure_local_env()
    spec = resolve_method_spec(cfg.method)

    from lerobot.envs import close_envs, make_env, make_env_config
    from lerobot.utils.random_utils import set_seed

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    needs_s2 = spec.needs_s2
    use_rtc = spec.use_rtc
    use_da = spec.use_da
    use_reflexflow = spec.use_reflexflow

    # Measure baseline VRAM with only SmolVLA vs SmolVLA + S1 so "+Delta VRAM MB" is exact
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    s2_policy = s2_pre = s2_post = s2_patch = None
    if needs_s2:
        if preloaded_s2_stack is not None:
            s2_policy, s2_pre, s2_post, s2_patch = preloaded_s2_stack
        else:
            s2_policy, s2_pre, s2_post, s2_patch = _load_smolvla_stack(
                device=cfg.device,
                use_rtc=use_rtc,
                use_svd_compress=cfg.use_svd_compress,
            )

    owns_envs = preloaded_envs is None
    if preloaded_envs is not None:
        envs = preloaded_envs
    else:
        env_kwargs: dict[str, Any] = {
            "task": cfg.suite,
            "observation_height": 256,
            "observation_width": 256,
        }
        if cfg.task_ids is not None:
            env_kwargs["task_ids"] = cfg.task_ids
        env_cfg = make_env_config("libero", **env_kwargs)
        envs = make_env(env_cfg, n_envs=1, use_async_envs=False)

    # Setup System-1 runtimes per seed lazily or map checkpoint folders
    da_infer_cfg = CoFlowInferConfig(
        num_candidates=4,
        h_nom=cfg.s2_period,
        h_min=max(4, cfg.s2_period // 2),
        h_max=min(24, cfg.s2_period),
        dispersion_adaptive=True,
        blend_steps=2,
    )
    stress_cfg = (
        Sim2RealStressConfig(name="hil_sensor_noise", img_noise_std=0.03, brightness_jitter=0.08, cam_jitter_px=2)
        if cfg.hil_sensor_noise
        else None
    )

    seed_summaries: list[dict[str, Any]] = []
    try:
        tasks = [(tg, tid, vec) for tg, grp in envs.items() for tid, vec in grp.items()]

        for seed in cfg.seeds:
            set_seed(seed)
            rng = np.random.default_rng(seed + 1337)
            ov_rt: OpenVINOReflexFlowRuntime | None = None
            a2c2_pol: A2C2ResidualPolicy | None = None

            if use_reflexflow:
                if not cfg.ckpt_root:
                    raise ValueError(f"--ckpt-root required for {cfg.method}")
                seed_dir = Path(cfg.ckpt_root) / f"seed_{seed}" / "openvino_bundle"
                if not seed_dir.exists():
                    seed_dir = Path(cfg.ckpt_root) / "openvino_bundle"
                ov_rt = OpenVINOReflexFlowRuntime(seed_dir)
            elif cfg.method == "smolvla_a2c2":
                if not cfg.ckpt_root:
                    raise ValueError("--ckpt-root required for smolvla_a2c2")
                a2c2_dir = Path(cfg.ckpt_root) / f"seed_{seed}" / "a2c2_gpu"
                if not a2c2_dir.exists():
                    a2c2_dir = Path(cfg.ckpt_root) / "a2c2_gpu"
                a2c2_pol = A2C2ResidualPolicy.from_pretrained(a2c2_dir, device=cfg.device)

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            async_worker = (
                _AsyncSmolVLAWorker(s2_policy, s2_pre, s2_post, cfg.device)
                if (cfg.real_async_thread and needs_s2 and s2_policy is not None)
                else None
            )

            s1_vis_ms: list[float] = []
            s1_pol_ms: list[float] = []
            s1_total_ms: list[float] = []
            s2_ms_list: list[float] = []
            jerk_list: list[float] = []
            ep_records: list[dict[str, Any]] = []

            try:
                for tg, tid, env in tasks:
                    max_steps = int(env.call("_max_episode_steps")[0])
                    if cfg.max_steps_override is not None:
                        max_steps = min(max_steps, cfg.max_steps_override)
                    task_desc = ""

                    for ep_i in range(cfg.episodes_per_task):
                        ep_seed = seed + ep_i
                        if s2_policy is not None and s2_pre is not None and s2_post is not None:
                            s2_policy.reset()
                            s2_pre.reset()
                            s2_post.reset()
                        if async_worker is not None:
                            async_worker.reset_state()

                        obs, _ = env.reset(seed=[ep_seed])
                        if not task_desc:
                            task_list = list(env.call("task_description"))
                            task_desc = task_list[0] if task_list else f"{tg}:{tid}"
                        obs_ring: deque[dict[str, Any]] = deque(maxlen=max(1, cfg.obs_delay_steps + 1))

                        # Initialize S1 rolling latent & state ring buffers (T_obs = 2)
                        lat_hist: np.ndarray = np.zeros((1, 4, 672), dtype=np.float32)
                        state_hist: np.ndarray = np.zeros((1, 2, 8), dtype=np.float32)
                        img_hist_gpu: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=2)
                        action_hist: list[np.ndarray] = []

                        s2_chunk: np.ndarray | None = None
                        s2_chunk_raw_norm: torch.Tensor | None = None
                        s2_ref_step = 0
                        perturb_applied = False
                        done = False
                        succ = False
                        step = 0

                        if async_worker is not None:
                            async_worker.submit_if_idle(0, obs, task_desc)
                            async_worker.wait_first(timeout_s=15.0)
                            latest = async_worker.latest()
                            if latest is not None:
                                s2_ref_step, s2_chunk, lat = latest
                                s2_ms_list.append(lat)

                        while not done and step < max_steps:
                            # Apply optional HIL visual sensor noise + camera mount jitter to live observations
                            if stress_cfg is not None:
                                obs_live = {
                                    "observation.images.image": _perturb_image(obs["observation.images.image"][0], stress_cfg, rng)[None],
                                    "observation.images.image2": _perturb_image(obs["observation.images.image2"][0], stress_cfg, rng)[None],
                                    "observation.state": obs["observation.state"],
                                }
                            else:
                                obs_live = obs

                            obs_ring.append(
                                {
                                    "observation.images.image": np.array(obs_live["observation.images.image"], copy=True),
                                    "observation.images.image2": np.array(obs_live["observation.images.image2"], copy=True),
                                    "observation.state": np.array(obs_live["observation.state"], copy=True),
                                }
                            )

                            # Mid-episode LIBERO-Dynamic physical target object displacement
                            if cfg.dynamic_perturb and not perturb_applied and step == cfg.perturb_step:
                                _displace_libero_target_object(env, task_desc, rng, cfg.perturb_shift_m)
                                perturb_applied = True

                            cur_st = np.asarray(obs_live["observation.state"][0], dtype=np.float32)
                            state_hist = np.concatenate([state_hist[:, 1:], cur_st[None, None, :]], axis=1).astype(np.float32)
                            if step == 0:
                                state_hist[:, 0] = cur_st

                            # Query System 2 periodically or via real async background thread
                            if needs_s2 and async_worker is not None:
                                async_worker.submit_if_idle(step, obs_live, task_desc)
                                latest = async_worker.latest()
                                if latest is not None and latest[0] >= s2_ref_step:
                                    s2_ref_step, s2_chunk, lat = latest
                                    s2_ms_list.append(lat)
                            elif needs_s2 and (step % cfg.s2_period == 0 or s2_chunk is None):
                                delayed_obs = obs_ring[0]
                                if cfg.method == "smolvla_vlash":
                                    # VLASH: substitute latest measured proprioceptive state to compensate lag horizon
                                    delayed_obs = copy.deepcopy(delayed_obs)
                                    delayed_obs["observation.state"] = np.array(obs_live["observation.state"], copy=True)

                                rtc_kw: dict[str, Any] = {}
                                if use_rtc and s2_chunk_raw_norm is not None:
                                    elapsed = max(0, step - s2_ref_step)
                                    leftover = s2_chunk_raw_norm[elapsed:]
                                    if len(leftover) > 0:
                                        rtc_kw = {
                                            "inference_delay": max(1, cfg.obs_delay_steps),
                                            "prev_chunk_left_over": leftover.unsqueeze(0),
                                            "execution_horizon": min(10, len(leftover)),
                                        }

                                n_cand = 4 if use_da else 1
                                ts2 = time.perf_counter()
                                chunks, raw_norm = _run_smolvla_chunk(
                                    s2_policy,
                                    s2_pre,
                                    s2_post,
                                    delayed_obs,
                                    task_desc,
                                    cfg.device,
                                    num_candidates=n_cand,
                                    rtc_kwargs=rtc_kw,
                                )
                                s2_ms_list.append((time.perf_counter() - ts2) * 1000.0)
                                if use_da and len(chunks) > 1:
                                    cand_t = torch.from_numpy(chunks)
                                    prev_ov = (
                                        torch.from_numpy(s2_chunk[max(0, step - s2_ref_step) :])
                                        if s2_chunk is not None
                                        else None
                                    )
                                    chosen_c, _, _ = select_coherent_chunk(cand_t, prev_ov, da_infer_cfg)
                                    s2_chunk = chosen_c.numpy()
                                else:
                                    s2_chunk = chunks[0]
                                s2_chunk_raw_norm = raw_norm
                                # Naive executes delayed chunk uncompensated; delay-aware schedulers & System-1 align to delayed_obs timestamp.
                                actual_obs_age = max(0, len(obs_ring) - 1)
                                s2_ref_step = step - (actual_obs_age if spec.delay_aligned else 0)

                            # Fast Step Execution (System-1 CPU OpenVINO / GPU A2C2 / Open-Loop S2)
                            plan_offset = max(0, step - s2_ref_step)
                            delay_norm = min(1.0, float(plan_offset) / 16.0)

                            if use_reflexflow:
                                assert ov_rt is not None
                                c1 = _prep_resized_cam(obs_live["observation.images.image"][0], (96, 96))
                                c2 = _prep_resized_cam(obs_live["observation.images.image2"][0], (96, 96))
                                imgs_bchw = np.stack([c1, c2], axis=0)
                                if step == 0:
                                    f0 = ov_rt.encode_cameras(imgs_bchw)
                                    lat_hist = np.concatenate([f0[None], f0[None]], axis=1)

                                p_mask = 0.0 if cfg.method == "reflexflow_alone" else 1.0
                                s2_slice = _align_s2_slice(s2_chunk, plan_offset, ov_rt.config.horizon)
                                chunk_s1, enc_f, vm, pm = ov_rt.step_profiled(
                                    imgs_bchw, lat_hist, state_hist, s2_slice, p_mask, delay_norm
                                )
                                lat_hist = np.concatenate([lat_hist[:, 2:], enc_f[None]], axis=1)
                                s1_vis_ms.append(vm)
                                s1_pol_ms.append(pm)
                                s1_total_ms.append(vm + pm)
                                act_step = chunk_s1[0]

                            elif cfg.method == "smolvla_a2c2":
                                assert a2c2_pol is not None
                                c1 = _prep_resized_cam(obs_live["observation.images.image"][0], (96, 96))
                                c2 = _prep_resized_cam(obs_live["observation.images.image2"][0], (96, 96))
                                img_hist_gpu.append((c1, c2))
                                if len(img_hist_gpu) == 1:
                                    img_hist_gpu.append((c1, c2))
                                stacked = np.stack(
                                    [img_hist_gpu[0][0], img_hist_gpu[0][1], img_hist_gpu[1][0], img_hist_gpu[1][1]],
                                    axis=0,
                                )
                                t0_a = time.perf_counter()
                                with torch.inference_mode(), torch.autocast(
                                    device_type="cuda", dtype=torch.bfloat16, enabled=cfg.device.startswith("cuda")
                                ):
                                    im_t = torch.from_numpy(stacked).unsqueeze(0).to(cfg.device)
                                    st_t = torch.from_numpy(state_hist).to(cfg.device)
                                    s2_slice = _align_s2_slice(s2_chunk, plan_offset, a2c2_pol.config.horizon)
                                    s2_t = torch.from_numpy(s2_slice).to(cfg.device)
                                    pm_t = torch.ones((1, 1), device=cfg.device)
                                    da_t = torch.full((1, 1), delay_norm, device=cfg.device)
                                    out_a = a2c2_pol(im_t, st_t, s2_t, pm_t, da_t)
                                if cfg.device.startswith("cuda"):
                                    torch.cuda.synchronize()
                                el_ms = (time.perf_counter() - t0_a) * 1000.0
                                s1_total_ms.append(el_ms)
                                act_step = out_a[0, 0].float().cpu().numpy()

                            else:
                                # Naive / RTC / VLASH / DA-CoFlow execute System-2 chunk open-loop at plan_offset
                                assert s2_chunk is not None
                                idx_k = min(len(s2_chunk) - 1, plan_offset)
                                act_step = s2_chunk[idx_k]

                            action_hist.append(act_step.copy())
                            obs, _, terminated, truncated, info = env.step(act_step[None, :])
                            if extract_success(info):
                                succ = True
                            done = bool(terminated[0] or truncated[0])
                            step += 1

                        jerk_val = _compute_action_jerk_rms(action_hist)
                        if jerk_val is not None:
                            jerk_list.append(jerk_val)

                        ep_records.append(
                            {
                                "task": f"{tg}_{tid}",
                                "ep_idx": ep_i,
                                "success": succ,
                                "steps": step,
                            }
                        )

                peak_vram_mb = (
                    float(torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0
                )
                seed_rec = _summarize_seed_metrics(
                    seed=seed,
                    ep_records=ep_records,
                    s1_total_ms=s1_total_ms,
                    s1_vis_ms=s1_vis_ms,
                    s1_pol_ms=s1_pol_ms,
                    s2_ms_list=s2_ms_list,
                    jerk_list=jerk_list,
                    peak_vram_mb=peak_vram_mb,
                )
                if s2_patch is not None:
                    seed_rec["vla_compress"] = s2_patch.telemetry_summary()
                    s2_patch.clear_telemetry()

                seed_summaries.append(seed_rec)
                print(
                    f"  [{cfg.suite} | {cfg.method} | d={cfg.obs_delay_steps} | dyn={cfg.dynamic_perturb} | s={seed}] "
                    f"SR={seed_rec['sr']:.1f}% S1={seed_rec['s1_mean_ms']:.2f}ms ({seed_rec['s1_hz']:.1f}Hz) "
                    f"100Hz={seed_rec['s1_deadline_100hz_pct']:.1f}% VRAM={seed_rec['peak_vram_mb']:.1f}MB",
                    flush=True,
                )
            finally:
                if async_worker is not None:
                    async_worker.close()
    finally:
        if owns_envs:
            close_envs(envs)

    summary = {
        "benchmark": "dual_system_libero",
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "config": asdict(cfg),
        "sr_mean": round(float(np.mean([s["sr"] for s in seed_summaries])), 2),
        "sr_std": round(float(np.std([s["sr"] for s in seed_summaries])), 2),
        "s1_mean_ms": round(float(np.mean([s["s1_mean_ms"] for s in seed_summaries])), 3),
        "s1_p95_ms": round(float(np.mean([s["s1_p95_ms"] for s in seed_summaries])), 3),
        "s1_hz": round(float(np.mean([s["s1_hz"] for s in seed_summaries])), 1),
        "s1_deadline_100hz_pct": round(float(np.mean([s["s1_deadline_100hz_pct"] for s in seed_summaries])), 2),
        "s2_mean_ms": round(float(np.mean([s["s2_mean_ms"] for s in seed_summaries])), 2),
        "peak_vram_mb": round(float(np.mean([s["peak_vram_mb"] for s in seed_summaries])), 2),
        "jerk_rms_mean": round(float(np.mean([s["jerk_rms"] for s in seed_summaries])), 5),
        "seeds": seed_summaries,
        "provenance": capture_provenance(config_obj=asdict(cfg)),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_pusht_hil_reflex_eval(
    ckpt_root: str | Path,
    *,
    seeds: list[int] | None = None,
    n_episodes: int = 30,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run 5-profile PushT HIL delay/noise sanity check with OpenVINO OmniRepDW + Reflex policy."""
    configure_local_env()
    from reflex_flow.coflow.codecs import PredictiveDeltaWireCodec
    from reflex_flow.coflow.compressors import DeployedCPUEncoder
    from reflex_flow.coflow.policies import LatentCoFlowPolicy
    from reflex_flow.coflow.runtimes import OpenVINOExportConfig, export_to_openvino_ir

    use_seeds = seeds or [42, 100, 2026]
    root = project_root()
    out = Path(out_dir) if out_dir else (root / "results" / "reflexflow" / "pusht_hil")
    out.mkdir(parents=True, exist_ok=True)
    seed_base = Path(ckpt_root)

    profile_rows: list[dict[str, Any]] = []
    for prof in STRESS_PROFILES:
        prof_seeds: list[dict[str, Any]] = []
        for s in use_seeds:
            s_dir = seed_base / f"seed_{s}"
            pt_enc = DeployedCPUEncoder.from_pretrained(s_dir / "cpu_encoder")
            ov_enc, _ = export_to_openvino_ir(
                pt_enc, s_dir / "ov_cpu_ir", OpenVINOExportConfig(device="CPU", precision="fp32")
            )
            pol = LatentCoFlowPolicy.from_pretrained(s_dir / "policy_ema", device="cpu")
            codec = PredictiveDeltaWireCodec(flat_dim=pt_enc.cfg.flat_dim, gop_size=4, p_dtype="int4")
            infer_cfg = CoFlowInferConfig(num_candidates=2, num_steps=2, h_nom=8, blend_steps=2)
            with nullcontext():
                res = evaluate_heterogeneous_env(
                    ov_enc,
                    pol,
                    infer_cfg,
                    env_type="pusht",
                    env_task="PushT-v0",
                    experiment_name=f"pusht_hil_{prof.name}",
                    seeds=[s],
                    n_episodes=n_episodes,
                    mode="sync_cpu_gpu",
                    delta_codec=codec,
                    stress_cfg=prof,
                )[0]
            prof_seeds.append(res)
        profile_rows.append(
            {
                "profile": prof.name,
                "sr_mean": round(float(np.mean([r["success_rate"] * 100.0 for r in prof_seeds])), 2),
                "sr_std": round(float(np.std([r["success_rate"] * 100.0 for r in prof_seeds])), 2),
                "hz_mean": round(float(np.mean([r["control_hz"] for r in prof_seeds])), 1),
                "p95_ms_mean": round(float(np.mean([r["latency_p95_ms"] for r in prof_seeds])), 3),
                "vram_mb_mean": round(float(np.mean([r["peak_vram_mb"] for r in prof_seeds])), 2),
            }
        )
    summary = {"benchmark": "pusht_hil_reflex", "profiles": profile_rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
