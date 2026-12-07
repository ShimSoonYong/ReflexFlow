"""Drop-in zero-retraining evaluation of CoFlow-Infer on pretrained DiffusionPolicy and SmolVLAPolicy."""

from __future__ import annotations

import datetime as dt
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robot_intel.coflow.inference import CoFlowInferConfig, CoFlowWrapper
from robot_intel.config import ExperimentConfig
from robot_intel.metrics import (
    EpisodeResult,
    InferenceProfiler,
    SeedEvalMetrics,
    aggregate_seed_metrics,
)


def _extract_success(info: dict[str, Any]) -> bool:
    if "final_info" in info:
        fi = info["final_info"]
        if isinstance(fi, dict):
            v = fi.get("is_success", False)
            if hasattr(v, "tolist"):
                v = v.tolist()
            return bool(v[0]) if isinstance(v, list) else bool(v)
        if isinstance(fi, (list, tuple, np.ndarray)) and len(fi) > 0 and isinstance(fi[0], dict):
            return bool(fi[0].get("is_success", False))
    if "is_success" in info:
        v = info["is_success"]
        if hasattr(v, "tolist"):
            v = v.tolist()
        return bool(v[0]) if isinstance(v, list) else bool(v)
    return False


def _get_task_list(env: Any) -> list[str]:
    try:
        return list(env.call("task_description"))
    except (AttributeError, NotImplementedError):
        try:
            return list(env.call("task"))
        except (AttributeError, NotImplementedError):
            return [""] * env.num_envs


def evaluate_plugin_coflow_infer(
    cfg: ExperimentConfig,
    infer_cfg: CoFlowInferConfig,
    *,
    seeds: list[int],
    n_episodes: int,
    experiment_name: str,
    env_task_override: str | None = None,
    policy_config_overrides: dict[str, Any] | None = None,
    task_ids: list[int] | None = None,
    output_dir: Path | None = None,
    max_failure_videos: int = 3,
    save_success_videos: int = 1,
    vla_compress_cfg: Any = None,
) -> tuple[list[SeedEvalMetrics], dict[str, Any]]:
    """Run closed-loop multi-seed eval wrapping a pretrained LeRobot policy with CoFlow-Infer."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import (
        close_envs,
        make_env,
        make_env_config,
        make_env_pre_post_processors,
        preprocess_observation,
    )
    from lerobot.envs.utils import prepare_canonical_observation
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.processor import (
        bind_relative_anchor,
        policy_output_to_transition,
        transition_to_policy_action,
    )
    from lerobot.utils.constants import ACTION
    from lerobot.utils.device_utils import get_safe_torch_device
    from lerobot.utils.io_utils import write_video
    from lerobot.utils.random_utils import set_seed

    if env_task_override is not None:
        cfg.env.task = env_task_override

    pretrained_path = cfg.policy.pretrained_path
    assert pretrained_path is not None

    device = get_safe_torch_device(cfg.policy.device, log=False)
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)

    env_kwargs: dict[str, Any] = {"task": cfg.env.task}
    if cfg.env.episode_length is not None:
        env_kwargs["episode_length"] = cfg.env.episode_length
    if cfg.env.fps is not None:
        env_kwargs["fps"] = cfg.env.fps
    if task_ids is not None:
        env_kwargs["task_ids"] = task_ids
    env_cfg = make_env_config(cfg.env.type, **env_kwargs)

    policy_cfg = PreTrainedConfig.from_pretrained(pretrained_path)
    policy_cfg.pretrained_path = pretrained_path
    policy_cfg.device = str(device)
    if policy_config_overrides:
        for k, v in policy_config_overrides.items():
            setattr(policy_cfg, k, v)

    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy_cfg
    )
    rename_map = dict(cfg.policy.rename_map) if cfg.policy.rename_map else None
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map=rename_map)
    policy.eval()

    vla_patch = None
    if vla_compress_cfg is not None:
        from robot_intel.coflow.vla_cpu_compress import SmolVLACPUCompressorPatch

        vla_patch = SmolVLACPUCompressorPatch(policy, vla_compress_cfg)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    pre_overrides: dict[str, Any] = {"device_processor": {"device": str(policy.config.device)}}
    if rename_map:
        pre_overrides["rename_observations_processor"] = {"rename_map": rename_map}
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=pretrained_path,
        preprocessor_overrides=pre_overrides,
    )

    controller = CoFlowWrapper(policy, infer_cfg)
    use_autocast = device.type == "cuda" and cfg.policy.dtype == "bfloat16"
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_autocast else nullcontext()
    )

    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    seed_runs: list[SeedEvalMetrics] = []

    try:
        tasks = [(tg, tid, vec) for tg, group in envs.items() for tid, vec in group.items()]
        per_seed_eps: dict[int, list[EpisodeResult]] = {s: [] for s in seeds}
        per_seed_tasks: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in seeds}
        per_seed_prof: dict[int, InferenceProfiler] = {}
        per_seed_wall: dict[int, float] = {s: 0.0 for s in seeds}
        per_seed_diag: dict[int, list[dict[str, float]]] = {s: [] for s in seeds}
        per_seed_cnt: dict[int, dict[str, int]] = {
            s: {"fail": 0, "succ": 0, "ep": 0} for s in seeds
        }

        for s in seeds:
            p = InferenceProfiler(device=str(device))
            p.reset_peak_memory()
            per_seed_prof[s] = p

        for task_group, task_id, env in tasks:
            try:
                prepare_obs = (
                    prepare_canonical_observation
                    if env.metadata.get("canonical_observations", False)
                    else preprocess_observation
                )
                fps = int(env.unwrapped.metadata.get("render_fps", env_cfg.fps or 10))
                max_steps = int(env.call("_max_episode_steps")[0])

                for seed in seeds:
                    set_seed(seed)
                    t0 = time.perf_counter()
                    profiler = per_seed_prof[seed]
                    cnt = per_seed_cnt[seed]
                    task_eps: list[EpisodeResult] = []
                    task_desc = ""

                    for local_ep in range(n_episodes):
                        ep_seed = seed + local_ep
                        controller.reset()
                        controller.clear_diagnostics()
                        preprocessor.reset()
                        postprocessor.reset()
                        bind_relative_anchor(policy, preprocessor)

                        obs, _ = env.reset(seed=[ep_seed])
                        if not task_desc:
                            tl = _get_task_list(env)
                            task_desc = tl[0] if tl else f"{task_group}:{task_id}"

                        frames: list[np.ndarray] = []
                        capture = output_dir is not None and (
                            cnt["fail"] < max_failure_videos or cnt["succ"] < save_success_videos
                        )
                        if capture:
                            fr = env.call("render")[0]
                            if fr is not None:
                                frames.append(fr)

                        done = False
                        step = 0
                        sum_r = 0.0
                        max_r = float("-inf")
                        succ = False

                        while not done and step < max_steps:
                            prepared = prepare_obs(obs)
                            prepared["task"] = _get_task_list(env)
                            prepared = env_preprocessor(prepared)

                            with torch.inference_mode(), autocast_ctx:
                                with profiler:
                                    pre_obs = preprocessor(prepared)
                                    raw_act = controller.select_action(pre_obs)
                                    action = transition_to_policy_action(
                                        policy_output_to_transition(raw_act)
                                    )
                                    action = postprocessor(action)

                            action_np = env_postprocessor({ACTION: action})[ACTION].to("cpu").numpy()
                            obs, reward, terminated, truncated, info = env.step(action_np)
                            if capture:
                                fr = env.call("render")[0]
                                if fr is not None:
                                    frames.append(fr)

                            rv = float(reward[0])
                            sum_r += rv
                            if rv > max_r:
                                max_r = rv
                            if _extract_success(info):
                                succ = True
                            done = bool(terminated[0] or truncated[0])
                            step += 1

                        if max_r == float("-inf"):
                            max_r = 0.0

                        diag_ep = controller.diagnostics_summary()
                        if diag_ep:
                            per_seed_diag[seed].append(diag_ep)

                        vpath_str: str | None = None
                        if output_dir is not None and frames:
                            if not succ and cnt["fail"] < max_failure_videos:
                                vd = output_dir / f"seed_{seed}" / "videos" / "failures"
                                vd.mkdir(parents=True, exist_ok=True)
                                vp = vd / f"{task_group}_t{task_id}_ep{local_ep:03d}_s{ep_seed}.mp4"
                                write_video(str(vp), np.stack(frames, axis=0), fps)
                                vpath_str = str(vp)
                                cnt["fail"] += 1
                            elif succ and cnt["succ"] < save_success_videos:
                                vd = output_dir / f"seed_{seed}" / "videos" / "success"
                                vd.mkdir(parents=True, exist_ok=True)
                                vp = vd / f"{task_group}_t{task_id}_ep{local_ep:03d}_s{ep_seed}.mp4"
                                write_video(str(vp), np.stack(frames, axis=0), fps)
                                vpath_str = str(vp)
                                cnt["succ"] += 1

                        er = EpisodeResult(
                            episode_idx=cnt["ep"],
                            seed=ep_seed,
                            success=succ,
                            sum_reward=sum_r,
                            max_reward=max_r,
                            steps=step,
                            video_path=vpath_str,
                        )
                        task_eps.append(er)
                        per_seed_eps[seed].append(er)
                        cnt["ep"] += 1
                        print(
                            f"  [{experiment_name} s={seed} {task_group}:{task_id} "
                            f"ep {local_ep+1}/{n_episodes}] success={succ} max_reward={max_r:.3f} steps={step}",
                            flush=True,
                        )

                    per_seed_wall[seed] += time.perf_counter() - t0
                    per_seed_tasks[seed][f"{task_group}_{task_id}"] = {
                        "task_group": task_group,
                        "task_id": task_id,
                        "description": task_desc,
                        "n_episodes": len(task_eps),
                        "success_rate": float(np.mean([1.0 if e.success else 0.0 for e in task_eps])),
                        "mean_max_reward": float(np.mean([e.max_reward for e in task_eps])),
                        "mean_steps": float(np.mean([e.steps for e in task_eps])),
                    }
            finally:
                env.close()

        for seed in seeds:
            eps = per_seed_eps[seed]
            lat = per_seed_prof[seed].summarize()
            peak_vram = per_seed_prof[seed].peak_vram_mb()
            d_list = per_seed_diag[seed]
            mean_diag = (
                {k: float(np.mean([d[k] for d in d_list])) for k in d_list[0]}
                if d_list
                else {}
            )
            sm = SeedEvalMetrics(
                run_id=f"{experiment_name}_s{seed}_{stamp}",
                experiment_name=experiment_name,
                tier=cfg.tier,
                policy_family=f"{cfg.policy_family}+coflow_infer",
                policy_source=pretrained_path,
                env_type=cfg.env.type,
                env_task=cfg.env.task,
                mode="benchmark",
                seed=seed,
                data_fraction=1.0,
                n_episodes=len(eps),
                success_rate=float(np.mean([1.0 if e.success else 0.0 for e in eps])),
                mean_max_reward=float(np.mean([e.max_reward for e in eps])),
                std_max_reward=float(np.std([e.max_reward for e in eps])),
                mean_sum_reward=float(np.mean([e.sum_reward for e in eps])),
                mean_episode_steps=float(np.mean([e.steps for e in eps])),
                latency_mean_ms=lat.mean_ms,
                latency_p50_ms=lat.p50_ms,
                latency_p95_ms=lat.p95_ms,
                control_hz=lat.control_hz,
                peak_vram_mb=peak_vram,
                device_name=device_name,
                eval_wall_seconds=per_seed_wall[seed],
                timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                failure_episodes=[e.episode_idx for e in eps if not e.success],
                episodes=eps,
                per_task_metrics=per_seed_tasks[seed],
                policy_overrides={
                    **(policy_config_overrides or {}),
                    "coflow_num_candidates": infer_cfg.num_candidates,
                    "coflow_h_nom": infer_cfg.h_nom,
                    "coflow_h_min": infer_cfg.h_min,
                    "coflow_h_max": infer_cfg.h_max,
                    "coflow_blend_steps": infer_cfg.blend_steps,
                    "coflow_adaptive_horizon": infer_cfg.adaptive_horizon,
                    **mean_diag,
                    **({"vla_cpu_compress": vla_patch.telemetry_summary()} if vla_patch is not None else {}),
                },
            )
            seed_runs.append(sm)
    finally:
        close_envs(envs)

    return seed_runs, aggregate_seed_metrics(seed_runs)
