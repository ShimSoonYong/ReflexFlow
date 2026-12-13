"""Meta-World MT10 RGB visuomotor benchmark suite (10 3D Sawyer manipulation tasks).

Uses strictly visual RGB observations (128x128) plus robot end-effector proprioception (obs[:4])
and a 10-dim one-hot task identifier (zero privileged object coordinates).
"""

from __future__ import annotations

import gc
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robot_intel.env_paths import configure_local_env, project_root
from robot_intel.provenance import capture_provenance

MT10_TASKS: list[tuple[str, str]] = [
    ("reach-v3", "SawyerReachV3Policy"),
    ("push-v3", "SawyerPushV3Policy"),
    ("pick-place-v3", "SawyerPickPlaceV3Policy"),
    ("door-open-v3", "SawyerDoorOpenV3Policy"),
    ("drawer-open-v3", "SawyerDrawerOpenV3Policy"),
    ("drawer-close-v3", "SawyerDrawerCloseV3Policy"),
    ("button-press-topdown-v3", "SawyerButtonPressTopdownV3Policy"),
    ("peg-insert-side-v3", "SawyerPegInsertionSideV3Policy"),
    ("window-open-v3", "SawyerWindowOpenV3Policy"),
    ("window-close-v3", "SawyerWindowCloseV3Policy"),
]


def make_metaworld_env(task_name: str, *, hw: int = 128, camera_name: str = "corner2"):
    import gymnasium as gym
    import metaworld  # noqa: F401

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return gym.make(
            "Meta-World/MT1",
            env_name=task_name,
            render_mode="rgb_array",
            camera_name=camera_name,
            width=hw,
            height=hw,
        )


def build_proprio_task_state(obs: np.ndarray, task_idx: int, num_tasks: int = 10) -> np.ndarray:
    """Return 14-d state = [hand_xyz (3), gripper (1), task_onehot (10)] with zero oracle object pose."""
    proprio = np.asarray(obs[:4], dtype=np.float32)
    onehot = np.zeros(num_tasks, dtype=np.float32)
    onehot[task_idx] = 1.0
    return np.concatenate([proprio, onehot], axis=0)


def load_or_collect_metaworld_mt10(
    *,
    root: Path | None = None,
    demos_per_task: int = 20,
    hw: int = 128,
    max_steps_per_ep: int = 150,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """Load cached Meta-World MT10 RGB dataset or collect verified expert demonstrations."""
    base = (root or project_root()).resolve()
    configure_local_env(base)
    cache_path = base / ".cache" / f"metaworld_mt10_n{demos_per_task}_hw{hw}.pt"
    if cache_path.exists():
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        return data["imgs_u8"], data["states"], data["actions"], data["ep_ids"]

    import metaworld.policies as mw_policies

    all_imgs: list[np.ndarray] = []
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_ep_ids: list[int] = []
    ep_counter = 0

    for t_idx, (task_name, policy_cls_name) in enumerate(MT10_TASKS):
        expert = getattr(mw_policies, policy_cls_name)()
        env = make_metaworld_env(task_name, hw=hw)
        collected = 0
        attempt = 0
        try:
            while collected < demos_per_task and attempt < demos_per_task * 4:
                ep_seed = seed * 1000 + t_idx * 100 + attempt
                attempt += 1
                obs, _ = env.reset(seed=ep_seed)
                ep_imgs: list[np.ndarray] = []
                ep_states: list[np.ndarray] = []
                ep_acts: list[np.ndarray] = []
                succ = False
                for _ in range(max_steps_per_ep):
                    frame = env.render()
                    st = build_proprio_task_state(obs, t_idx, len(MT10_TASKS))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        act = np.clip(np.asarray(expert.get_action(obs), dtype=np.float32), -1.0, 1.0)
                    ep_imgs.append(np.ascontiguousarray(frame, dtype=np.uint8).transpose(2, 0, 1))
                    ep_states.append(st)
                    ep_acts.append(act)
                    obs, _, term, trunc, info = env.step(act)
                    if float(info.get("success", 0.0)) >= 1.0:
                        succ = True
                        # Hold 4 steps after success for smooth terminal settling
                        for _ in range(4):
                            ep_imgs.append(np.ascontiguousarray(env.render(), dtype=np.uint8).transpose(2, 0, 1))
                            ep_states.append(build_proprio_task_state(obs, t_idx, len(MT10_TASKS)))
                            ep_acts.append(np.array([0.0, 0.0, 0.0, act[3]], dtype=np.float32))
                        break
                    if term or trunc:
                        break
                if succ:
                    all_imgs.extend(ep_imgs)
                    all_states.extend(ep_states)
                    all_actions.extend(ep_acts)
                    all_ep_ids.extend([ep_counter] * len(ep_imgs))
                    ep_counter += 1
                    collected += 1
        finally:
            env.close()
        print(f"  [MetaWorld MT10] {task_name}: collected {collected}/{demos_per_task} expert demos (attempts={attempt})", flush=True)

    imgs_u8 = torch.from_numpy(np.stack(all_imgs, axis=0))  # (N, 3, H, W) uint8
    states_t = torch.from_numpy(np.stack(all_states, axis=0))
    actions_t = torch.from_numpy(np.stack(all_actions, axis=0))
    ep_ids = np.asarray(all_ep_ids, dtype=np.int64)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"imgs_u8": imgs_u8, "states": states_t, "actions": actions_t, "ep_ids": ep_ids}, cache_path)
    print(f"[MetaWorld MT10] Saved {ep_counter} demos ({len(ep_ids)} frames) to {cache_path}", flush=True)
    return imgs_u8, states_t, actions_t, ep_ids


def evaluate_policy_on_metaworld_mt10(
    make_controller_fn,
    *,
    eval_seed: int,
    episodes_per_task: int = 10,
    hw: int = 128,
    max_steps: int = 180,
) -> dict[str, Any]:
    """Generic evaluator for any controller exposing reset() and select_action(img_t, state_t)."""
    ctrl = make_controller_fn()
    per_task: dict[str, float] = {}
    episodes: list[dict[str, Any]] = []
    ep_idx = 0
    for t_idx, (task_name, _) in enumerate(MT10_TASKS):
        env = make_metaworld_env(task_name, hw=hw)
        task_succs: list[float] = []
        try:
            for k in range(episodes_per_task):
                obs, _ = env.reset(seed=eval_seed * 10000 + t_idx * 100 + 50 + k)
                ctrl.reset()
                succ = False
                max_r = 0.0
                steps_taken = 0
                for _ in range(max_steps):
                    frame = np.ascontiguousarray(env.render(), dtype=np.float32) / 255.0
                    img_t = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).contiguous()
                    st_t = torch.from_numpy(build_proprio_task_state(obs, t_idx, len(MT10_TASKS))).unsqueeze(0)
                    act = np.clip(np.asarray(ctrl.select_action(img_t, st_t), dtype=np.float32), -1.0, 1.0)
                    obs, r, term, trunc, info = env.step(act)
                    max_r = max(max_r, float(r))
                    steps_taken += 1
                    if float(info.get("success", 0.0)) >= 1.0:
                        succ = True
                        break
                    if term or trunc:
                        break
                task_succs.append(1.0 if succ else 0.0)
                episodes.append(
                    {
                        "episode_idx": ep_idx,
                        "task": task_name,
                        "seed": eval_seed * 10000 + t_idx * 100 + 50 + k,
                        "success": succ,
                        "max_reward": round(max_r, 4),
                        "steps": steps_taken,
                    }
                )
                ep_idx += 1
        finally:
            env.close()
        per_task[task_name] = round(float(np.mean(task_succs) * 100.0), 1)
    tel = ctrl.telemetry() if hasattr(ctrl, "telemetry") else {}
    return {
        "seed": eval_seed,
        "suite": "metaworld_mt10",
        "n_episodes": len(episodes),
        "success_rate": float(np.mean([1.0 if e["success"] else 0.0 for e in episodes])),
        "mean_max_reward": float(np.mean([e["max_reward"] for e in episodes])),
        "per_task_sr_pct": per_task,
        "telemetry": tel,
        "episodes": episodes,
    }


def evaluate_dense_metaworld_mt10(
    *,
    ckpt_root: Path,
    out_dir: Path,
    seeds: list[int],
    episodes_per_task: int = 10,
    runtime: str = "ov_cpu_bf16",
    solver: str = "midpoint",
    num_steps: int = 2,
    num_candidates: int = 4,
    cfg_scale: float = 1.0,
) -> dict[str, Any]:
    from robot_intel.coflow.inference import CoFlowInferConfig
    from robot_intel.coflow.policies.dense_flow_dit import CoFlowDensePolicy
    from robot_intel.coflow.runtimes.dense_eval import DenseClosedLoopController, _build_runtime_encoder

    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_rows = []
    for s in seeds:
        s_dir = ckpt_root / f"seed_{s}"
        pol = CoFlowDensePolicy.from_pretrained(s_dir / "ema_checkpoint", device=dev)
        enc = _build_runtime_encoder(s_dir / "cpu_encoder", runtime, s_dir / "ov_cache")
        h_exec = pol.config.n_action_steps
        infer_cfg = CoFlowInferConfig(
            num_candidates=num_candidates,
            num_steps=num_steps,
            solver=solver,
            h_nom=h_exec,
            h_min=h_exec,
            h_max=h_exec,
            adaptive_horizon=False,
            dispersion_adaptive=True,
        )
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        row = evaluate_policy_on_metaworld_mt10(
            lambda enc=enc, pol=pol, infer_cfg=infer_cfg: DenseClosedLoopController(
                enc, pol, infer_cfg, cfg_scale=cfg_scale, consensus_mode="mean"
            ),
            eval_seed=s,
            episodes_per_task=episodes_per_task,
        )
        row["peak_gpu_vram_mb"] = round(float(torch.cuda.max_memory_allocated() / 1e6), 2) if dev.type == "cuda" else 0.0
        seed_rows.append(row)
        (out_dir / f"seed_{s}.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        pol.cpu()
        del pol, enc
        if dev.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    all_eps = [e for r in seed_rows for e in r["episodes"]]
    macro_per_task = {
        t: round(float(np.mean([r["per_task_sr_pct"][t] for r in seed_rows])), 1)
        for t, _ in MT10_TASKS
    }
    agg = {
        "suite": "metaworld_mt10",
        "runtime": runtime,
        "seeds": seeds,
        "n_episodes": len(all_eps),
        "success_rate": float(np.mean([r["success_rate"] for r in seed_rows])),
        "success_rate_std": float(np.std([r["success_rate"] for r in seed_rows])),
        "mean_max_reward": float(np.mean([r["mean_max_reward"] for r in seed_rows])),
        "peak_gpu_vram_mb": float(np.max([r["peak_gpu_vram_mb"] for r in seed_rows])),
        "per_task_sr_pct": macro_per_task,
        "telemetry": {
            k: round(float(np.mean([r["telemetry"][k] for r in seed_rows])), 3)
            for k in seed_rows[0]["telemetry"]
        },
        "episodes": all_eps,
        "provenance": capture_provenance(),
    }
    (out_dir / "aggregate.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    return {
        "sr_pct": round(agg["success_rate"] * 100.0, 2),
        "sr_std_pct": round(agg["success_rate_std"] * 100.0, 2),
        "per_task_sr_pct": macro_per_task,
        "hz": agg["telemetry"].get("control_hz", 0.0),
        "vram_mb": agg["peak_gpu_vram_mb"],
    }
