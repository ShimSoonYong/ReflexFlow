from __future__ import annotations

import datetime as dt
import logging
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robot_intel.config import EvalMode, ExperimentConfig, save_config
from robot_intel.metrics import (
    EpisodeResult,
    InferenceProfiler,
    SeedEvalMetrics,
    aggregate_seed_metrics,
)
from robot_intel.reporting import (
    append_summary_csv,
    log_tensorboard_eval,
    render_markdown_summary,
    write_aggregate_metrics,
    write_run_metrics,
)

logger = logging.getLogger(__name__)


def _extract_success(info: dict[str, Any]) -> bool:
    if "final_info" in info:
        final_info = info["final_info"]
        if isinstance(final_info, dict):
            val = final_info.get("is_success", False)
            if hasattr(val, "tolist"):
                val = val.tolist()
            return bool(val[0]) if isinstance(val, list) else bool(val)
        if isinstance(final_info, (list, tuple, np.ndarray)) and len(final_info) > 0:
            item = final_info[0]
            if isinstance(item, dict) and "is_success" in item:
                return bool(item["is_success"])
    if "is_success" in info:
        val = info["is_success"]
        if hasattr(val, "tolist"):
            val = val.tolist()
        return bool(val[0]) if isinstance(val, list) else bool(val)
    return False


def _get_task_list(env: Any) -> list[str]:
    try:
        return list(env.call("task_description"))
    except (AttributeError, NotImplementedError):
        try:
            return list(env.call("task"))
        except (AttributeError, NotImplementedError):
            return [""] * env.num_envs


def _maybe_log_wandb(cfg: ExperimentConfig, metrics: SeedEvalMetrics) -> None:
    if not cfg.tracking.wandb_enabled:
        return
    try:
        import wandb
    except ImportError:
        logger.warning("wandb requested but not installed. Install with `uv sync --extra wandb`.")
        return

    run = wandb.init(
        project=cfg.tracking.wandb_project,
        name=metrics.run_id,
        config=cfg.to_dict(),
        reinit="finish_previous",
    )
    wandb.log(
        {
            "eval/success_rate": metrics.success_rate,
            "eval/mean_max_reward": metrics.mean_max_reward,
            "eval/mean_sum_reward": metrics.mean_sum_reward,
            "eval/latency_p50_ms": metrics.latency_p50_ms,
            "eval/latency_p95_ms": metrics.latency_p95_ms,
            "eval/control_hz": metrics.control_hz,
            "eval/peak_vram_mb": metrics.peak_vram_mb,
        }
    )
    run.finish()


def evaluate_experiment(
    cfg: ExperimentConfig,
    mode: EvalMode = "fast",
    *,
    policy_path_override: str | None = None,
    n_episodes_override: int | None = None,
    seeds_override: list[int] | None = None,
    data_fraction_override: float | None = None,
    wandb_override: bool | None = None,
    policy_config_overrides: dict[str, Any] | None = None,
    task_ids: list[int] | None = None,
    experiment_name_override: str | None = None,
    env_task_override: str | None = None,
) -> tuple[list[SeedEvalMetrics], dict[str, Any], Path]:
    """Run closed-loop LeRobot evaluation across seeds with latency, VRAM, and video logging."""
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

    if experiment_name_override is not None:
        cfg.name = experiment_name_override
    if env_task_override is not None:
        cfg.env.task = env_task_override
    if policy_path_override is not None:
        cfg.policy.pretrained_path = policy_path_override
    if data_fraction_override is not None:
        cfg.dataset.data_fraction = data_fraction_override
    if wandb_override is not None:
        cfg.tracking.wandb_enabled = wandb_override

    pretrained_path = cfg.policy.pretrained_path
    if not pretrained_path:
        raise ValueError(
            f"Experiment '{cfg.name}' has no policy.pretrained_path set. "
            "Pass --policy-path <hub_repo_or_local_checkpoint> or train a checkpoint first."
        )

    n_episodes = (
        n_episodes_override
        if n_episodes_override is not None
        else cfg.protocol.episodes_for(mode)
    )
    seeds = seeds_override if seeds_override is not None else cfg.protocol.seeds_for(mode)

    device = get_safe_torch_device(cfg.policy.device, log=False)
    device_name = (
        torch.cuda.get_device_name(0)
        if device.type == "cuda" and torch.cuda.is_available()
        else str(device)
    )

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
    applied_overrides: dict[str, Any] = {}
    if policy_config_overrides:
        for key, value in policy_config_overrides.items():
            if not hasattr(policy_cfg, key):
                raise ValueError(
                    f"Policy config {type(policy_cfg).__name__} has no field {key!r}"
                )
            setattr(policy_cfg, key, value)
            applied_overrides[key] = value

    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy_cfg
    )
    rename_map = dict(cfg.policy.rename_map) if cfg.policy.rename_map else None
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map=rename_map)
    policy.eval()

    preprocessor_overrides: dict[str, Any] = {
        "device_processor": {"device": str(policy.config.device)},
    }
    if rename_map:
        preprocessor_overrides["rename_observations_processor"] = {"rename_map": rename_map}
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=pretrained_path,
        preprocessor_overrides=preprocessor_overrides,
    )

    use_autocast = device.type == "cuda" and cfg.policy.dtype == "bfloat16"
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_autocast
        else nullcontext()
    )

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    group_dir = Path(cfg.tracking.output_root) / f"{cfg.name}_{mode}_{stamp}"
    group_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, group_dir / "config_resolved.yaml")

    seed_runs: list[SeedEvalMetrics] = []
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)

    try:
        tasks = [(tg, tid, vec) for tg, group in envs.items() for tid, vec in group.items()]

        # Per-seed accumulators so we only keep ONE task simulator alive at a time.
        per_seed_episodes: dict[int, list[EpisodeResult]] = {s: [] for s in seeds}
        per_seed_tasks: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in seeds}
        per_seed_profilers: dict[int, InferenceProfiler] = {}
        per_seed_saved: dict[int, dict[str, int]] = {
            s: {"failures": 0, "successes": 0, "ep_counter": 0} for s in seeds
        }
        per_seed_wall: dict[int, float] = {s: 0.0 for s in seeds}

        for seed in seeds:
            prof = InferenceProfiler(device=str(device))
            prof.reset_peak_memory()
            per_seed_profilers[seed] = prof
            (group_dir / f"seed_{seed}").mkdir(parents=True, exist_ok=True)

        for task_group, task_id, env in tasks:
            try:
                prepare_obs = (
                    prepare_canonical_observation
                    if env.metadata.get("canonical_observations", False)
                    else preprocess_observation
                )
                fps = int(env.unwrapped.metadata.get("render_fps", env_cfg.fps or 10))
                max_steps = int(env.call("_max_episode_steps")[0])
                if cfg.env.episode_length is not None:
                    max_steps = min(max_steps, cfg.env.episode_length)

                for seed in seeds:
                    set_seed(seed)
                    t0 = time.perf_counter()
                    run_dir = group_dir / f"seed_{seed}"
                    fail_vid_dir = run_dir / "videos" / "failures"
                    succ_vid_dir = run_dir / "videos" / "success"
                    profiler = per_seed_profilers[seed]
                    counters = per_seed_saved[seed]
                    task_eps: list[EpisodeResult] = []
                    task_desc = ""

                    for local_ep in range(n_episodes):
                        ep_seed = seed + local_ep
                        policy.reset()
                        preprocessor.reset()
                        postprocessor.reset()
                        bind_relative_anchor(policy, preprocessor)

                        obs, _ = env.reset(seed=[ep_seed])
                        if not task_desc:
                            task_list = _get_task_list(env)
                            task_desc = task_list[0] if task_list else f"{task_group}:{task_id}"

                        frames: list[np.ndarray] = []
                        should_capture = (
                            cfg.protocol.save_failure_videos
                            and counters["failures"] < cfg.protocol.max_failure_videos
                        ) or (counters["successes"] < cfg.protocol.save_success_videos)

                        if should_capture:
                            rendered = env.call("render")[0]
                            if rendered is not None:
                                frames.append(rendered)

                        done = False
                        step = 0
                        sum_reward = 0.0
                        max_reward = float("-inf")
                        ep_success = False

                        while not done and step < max_steps:
                            prepared = prepare_obs(obs)
                            prepared["task"] = _get_task_list(env)
                            prepared = env_preprocessor(prepared)

                            with torch.inference_mode(), autocast_ctx:
                                with profiler:
                                    pre_obs = preprocessor(prepared)
                                    action = transition_to_policy_action(
                                        policy_output_to_transition(
                                            policy.select_action(pre_obs)
                                        )
                                    )
                                    action = postprocessor(action)

                            action_transition = env_postprocessor({ACTION: action})
                            action_np = action_transition[ACTION].to("cpu").numpy()

                            obs, reward, terminated, truncated, info = env.step(action_np)
                            if should_capture:
                                rendered = env.call("render")[0]
                                if rendered is not None:
                                    frames.append(rendered)

                            r_val = float(reward[0])
                            sum_reward += r_val
                            if r_val > max_reward:
                                max_reward = r_val
                            if _extract_success(info):
                                ep_success = True

                            done = bool(terminated[0] or truncated[0])
                            step += 1

                        if max_reward == float("-inf"):
                            max_reward = 0.0

                        video_path_str: str | None = None
                        if frames:
                            if (
                                not ep_success
                                and cfg.protocol.save_failure_videos
                                and counters["failures"] < cfg.protocol.max_failure_videos
                            ):
                                fail_vid_dir.mkdir(parents=True, exist_ok=True)
                                vpath = (
                                    fail_vid_dir
                                    / f"{task_group}_t{task_id}_ep{local_ep:03d}_s{ep_seed}.mp4"
                                )
                                write_video(str(vpath), np.stack(frames, axis=0), fps)
                                video_path_str = str(vpath)
                                counters["failures"] += 1
                            elif (
                                ep_success
                                and counters["successes"] < cfg.protocol.save_success_videos
                            ):
                                succ_vid_dir.mkdir(parents=True, exist_ok=True)
                                vpath = (
                                    succ_vid_dir
                                    / f"{task_group}_t{task_id}_ep{local_ep:03d}_s{ep_seed}.mp4"
                                )
                                write_video(str(vpath), np.stack(frames, axis=0), fps)
                                video_path_str = str(vpath)
                                counters["successes"] += 1

                        ep_res = EpisodeResult(
                            episode_idx=counters["ep_counter"],
                            seed=ep_seed,
                            success=ep_success,
                            sum_reward=sum_reward,
                            max_reward=max_reward,
                            steps=step,
                            video_path=video_path_str,
                        )
                        task_eps.append(ep_res)
                        per_seed_episodes[seed].append(ep_res)
                        print(
                            f"  [{cfg.name} s={seed} {task_group}:{task_id} "
                            f"ep {local_ep + 1}/{n_episodes}] "
                            f"success={ep_success} max_reward={max_reward:.3f} steps={step}",
                            flush=True,
                        )
                        counters["ep_counter"] += 1

                    per_seed_wall[seed] += time.perf_counter() - t0
                    t_key = f"{task_group}_{task_id}"
                    per_seed_tasks[seed][t_key] = {
                        "task_group": task_group,
                        "task_id": task_id,
                        "description": task_desc,
                        "n_episodes": len(task_eps),
                        "success_rate": float(np.mean([1.0 if e.success else 0.0 for e in task_eps]))
                        if task_eps
                        else 0.0,
                        "mean_max_reward": float(np.mean([e.max_reward for e in task_eps]))
                        if task_eps
                        else 0.0,
                        "mean_steps": float(np.mean([e.steps for e in task_eps]))
                        if task_eps
                        else 0.0,
                    }
            finally:
                env.close()

        for seed in seeds:
            run_id = f"{cfg.name}_{mode}_s{seed}_{stamp}"
            run_dir = group_dir / f"seed_{seed}"
            episode_results = per_seed_episodes[seed]
            profiler = per_seed_profilers[seed]
            wall_s = per_seed_wall[seed]
            lat = profiler.summarize()
            peak_vram = profiler.peak_vram_mb()

            max_rewards = [e.max_reward for e in episode_results]
            sum_rewards = [e.sum_reward for e in episode_results]
            steps_list = [e.steps for e in episode_results]
            successes = [1.0 if e.success else 0.0 for e in episode_results]
            failures = [e.episode_idx for e in episode_results if not e.success]

            seed_metrics = SeedEvalMetrics(
                run_id=run_id,
                experiment_name=cfg.name,
                tier=cfg.tier,
                policy_family=cfg.policy_family,
                policy_source=pretrained_path,
                env_type=cfg.env.type,
                env_task=cfg.env.task,
                mode=mode,
                seed=seed,
                data_fraction=cfg.dataset.data_fraction,
                n_episodes=len(episode_results),
                success_rate=float(np.mean(successes)) if successes else 0.0,
                mean_max_reward=float(np.mean(max_rewards)) if max_rewards else 0.0,
                std_max_reward=float(np.std(max_rewards)) if max_rewards else 0.0,
                mean_sum_reward=float(np.mean(sum_rewards)) if sum_rewards else 0.0,
                mean_episode_steps=float(np.mean(steps_list)) if steps_list else 0.0,
                latency_mean_ms=lat.mean_ms,
                latency_p50_ms=lat.p50_ms,
                latency_p95_ms=lat.p95_ms,
                control_hz=lat.control_hz,
                peak_vram_mb=peak_vram,
                device_name=device_name,
                eval_wall_seconds=wall_s,
                timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                failure_episodes=failures,
                episodes=episode_results,
                per_task_metrics=per_seed_tasks[seed],
                policy_overrides=applied_overrides,
            )

            write_run_metrics(run_dir, seed_metrics)
            if cfg.tracking.tensorboard:
                log_tensorboard_eval(run_dir, seed_metrics)
            _maybe_log_wandb(cfg, seed_metrics)

            csv_path = Path(cfg.tracking.summary_csv)
            append_summary_csv(csv_path, seed_metrics)
            render_markdown_summary(csv_path, csv_path.with_suffix(".md"))

            seed_runs.append(seed_metrics)
    finally:
        close_envs(envs)

    aggregate = aggregate_seed_metrics(seed_runs)
    write_aggregate_metrics(group_dir, aggregate)
    return seed_runs, aggregate, group_dir
