"""Orchestrated single-session LIBERO dual-system evaluation runner (reuses envs and SmolVLA)."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

import torch

import reflex_flow  # noqa: F401 - pins local caches
from reflex_flow.benchmarks.dual_system import (
    DualSystemEvalConfig,
    _load_smolvla_stack,
    evaluate_dual_system_libero,
)
from reflex_flow.env_paths import configure_local_env, project_root


def _eval_cached(
    cfg: DualSystemEvalConfig,
    out_dir: Path,
    envs: object,
    s2_stack: tuple[object, object, object, object] | None,
    *,
    mirror_from: Path | None = None,
) -> dict[str, object]:
    summary_p = out_dir / "summary.json"
    if summary_p.exists():
        return json.loads(summary_p.read_text(encoding="utf-8"))
    if mirror_from is not None and (mirror_from / "summary.json").exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mirror_from / "summary.json", summary_p)
        return json.loads(summary_p.read_text(encoding="utf-8"))
    return evaluate_dual_system_libero(
        cfg,
        out_dir,
        preloaded_envs=envs,
        preloaded_s2_stack=s2_stack,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run full ReflexFlow collaborative LIBERO evaluation suite.")
    parser.add_argument("--ckpt-root", default=None, help="Directory with seed_<id> checkpoints.")
    parser.add_argument("--seeds", default="42,100,2026")
    parser.add_argument("--episodes-per-task", type=int, default=1)
    parser.add_argument("--delays", default="0,4,8,12,16")
    parser.add_argument(
        "--suites",
        default="libero_spatial,libero_object,libero_goal,libero_10",
        help="Comma-separated LIBERO suites to evaluate.",
    )
    parser.add_argument(
        "--parts",
        default="delay,l40,rtc,svd",
        help="Comma-separated benchmark parts (delay,l40,rtc,svd).",
    )
    parser.add_argument(
        "--methods",
        default="",
        help="Optional comma-separated method filter for delay/l40 parts.",
    )
    args = parser.parse_args(argv)

    configure_local_env()
    from lerobot.envs import close_envs, make_env, make_env_config

    root = project_root()
    ckpt = args.ckpt_root or str(root / "outputs" / "reflexflow" / "libero")
    rf = root / "results" / "reflexflow"
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    delays = [int(d.strip()) for d in args.delays.split(",") if d.strip()]
    req_suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    parts = {p.strip() for p in args.parts.split(",") if p.strip()}
    req_methods = {m.strip() for m in args.methods.split(",") if m.strip()}

    # Load base SmolVLA stack once (no RTC), RTC stack, and SVD+INT8 stack sequentially as needed
    if parts & {"delay", "l40"}:
        s2_base = _load_smolvla_stack(device="cuda", use_rtc=False, use_svd_compress=False)
    else:
        s2_base = None

    # 1. Delay Sweep + Real Async Thread + Dynamic Perturbations on Spatial & LIBERO-10 (all 7 methods)
    non_rtc_methods = (
        "smolvla_naive",
        "smolvla_vlash",
        "smolvla_da_coflow",
        "smolvla_a2c2",
        "reflexflow_alone",
        "smolvla_reflexflow",
    )
    if "delay" in parts and s2_base is not None:
        delay_methods = [m for m in non_rtc_methods if not req_methods or m in req_methods]
        for su in [s for s in ("libero_spatial", "libero_10") if s in req_suites]:
            env_cfg = make_env_config("libero", task=su, observation_height=256, observation_width=256)
            envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
            try:
                for m in delay_methods:
                    s2_use = None if m == "reflexflow_alone" else s2_base
                    d_list = [0] if m == "reflexflow_alone" else delays
                    for d in d_list:
                        _eval_cached(
                            DualSystemEvalConfig(
                                method=m,
                                suite=su,
                                seeds=seeds,
                                episodes_per_task=args.episodes_per_task,
                                obs_delay_steps=d,
                                ckpt_root=ckpt,
                            ),
                            rf / su / f"{m}_d{d}" / su,
                            envs,
                            s2_use,
                        )
                    if m in ("smolvla_naive", "smolvla_a2c2", "smolvla_reflexflow"):
                        _eval_cached(
                            DualSystemEvalConfig(
                                method=m,
                                suite=su,
                                seeds=seeds,
                                episodes_per_task=args.episodes_per_task,
                                obs_delay_steps=0,
                                real_async_thread=True,
                                ckpt_root=ckpt,
                            ),
                            rf / su / f"{m}_d0_async" / su,
                            envs,
                            s2_use,
                        )
                    _eval_cached(
                        DualSystemEvalConfig(
                            method=m,
                            suite=su,
                            seeds=seeds,
                            episodes_per_task=args.episodes_per_task,
                            obs_delay_steps=8,
                            dynamic_perturb=True,
                            hil_sensor_noise=True,
                            ckpt_root=ckpt,
                        ),
                        rf / su / f"{m}_d8_dyn" / su,
                        envs,
                        s2_use,
                    )
            finally:
                close_envs(envs)

    # 2. High-Level LIBERO-40 (Object + Goal suites; Spatial & 10 reused from d=0 where available)
    if "l40" in parts and s2_base is not None:
        for su in [s for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10") if s in req_suites]:
            l40_methods = ("smolvla_naive", "smolvla_da_coflow", "reflexflow_alone", "smolvla_a2c2", "smolvla_reflexflow")
            # Mirror already-evaluated d=0 results without re-creating environments
            all_cached = True
            for m in l40_methods:
                dst = rf / "libero_40" / f"{m}_d0" / su
                src = rf / su / f"{m}_d0" / su
                if not (dst / "summary.json").exists() and (src / "summary.json").exists():
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src / "summary.json", dst / "summary.json")
                if not (dst / "summary.json").exists():
                    all_cached = False
            if all_cached:
                continue
            env_cfg = make_env_config("libero", task=su, observation_height=256, observation_width=256)
            envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
            try:
                for m in l40_methods:
                    s2_use = None if m == "reflexflow_alone" else s2_base
                    _eval_cached(
                        DualSystemEvalConfig(
                            method=m,
                            suite=su,
                            seeds=seeds,
                            episodes_per_task=args.episodes_per_task,
                            obs_delay_steps=0,
                            ckpt_root=ckpt,
                        ),
                        rf / "libero_40" / f"{m}_d0" / su,
                        envs,
                        s2_use,
                        mirror_from=rf / su / f"{m}_d0" / su,
                    )
            finally:
                close_envs(envs)

    if s2_base is not None:
        del s2_base
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Official LeRobot RTC Baseline across Delay Sweep + Dynamic on Spatial & LIBERO-10
    if "rtc" in parts:
        rtc_suites = [s for s in ("libero_spatial", "libero_10") if s in req_suites]
        if rtc_suites:
            s2_rtc = _load_smolvla_stack(device="cuda", use_rtc=True, use_svd_compress=False)
            for su in rtc_suites:
                env_cfg = make_env_config("libero", task=su, observation_height=256, observation_width=256)
                envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
                try:
                    for d in delays:
                        _eval_cached(
                            DualSystemEvalConfig(
                                method="smolvla_rtc",
                                suite=su,
                                seeds=seeds,
                                episodes_per_task=args.episodes_per_task,
                                obs_delay_steps=d,
                                ckpt_root=ckpt,
                            ),
                            rf / su / f"smolvla_rtc_d{d}" / su,
                            envs,
                            s2_rtc,
                        )
                    _eval_cached(
                        DualSystemEvalConfig(
                            method="smolvla_rtc",
                            suite=su,
                            seeds=seeds,
                            episodes_per_task=args.episodes_per_task,
                            obs_delay_steps=8,
                            dynamic_perturb=True,
                            hil_sensor_noise=True,
                            ckpt_root=ckpt,
                        ),
                        rf / su / "smolvla_rtc_d8_dyn" / su,
                        envs,
                        s2_rtc,
                    )
                finally:
                    close_envs(envs)

            del s2_rtc
            gc.collect()
            torch.cuda.empty_cache()

    # 4. System-2 Training-Free SVD-r8+INT8 Compression + ReflexFlow CPU Co-Execution on LIBERO-40
    if "svd" in parts:
        svd_suites = [s for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10") if s in req_suites]
        if svd_suites:
            s2_svd = _load_smolvla_stack(device="cuda", use_rtc=False, use_svd_compress=True)
            for su in svd_suites:
                env_cfg = make_env_config("libero", task=su, observation_height=256, observation_width=256)
                envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
                try:
                    for m, out_name in (
                        ("smolvla_naive", "smolvla_naive_d0_svd"),
                        ("smolvla_reflexflow", "smolvla_reflexflow_d0_svd"),
                    ):
                        _eval_cached(
                            DualSystemEvalConfig(
                                method=m,
                                suite=su,
                                seeds=seeds,
                                episodes_per_task=args.episodes_per_task,
                                obs_delay_steps=0,
                                use_svd_compress=True,
                                ckpt_root=ckpt,
                            ),
                            rf / "libero_40" / out_name / su,
                            envs,
                            s2_svd,
                        )
                finally:
                    close_envs(envs)

            del s2_svd
            gc.collect()
            torch.cuda.empty_cache()

    print("Completed requested Dual-System LIBERO evaluation suite.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
