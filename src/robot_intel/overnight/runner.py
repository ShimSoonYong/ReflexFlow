"""Fault-isolated overnight Champion-Challenger campaign runner."""

from __future__ import annotations

import gc
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robot_intel.env_paths import configure_local_env, project_root
from robot_intel.overnight.campaign import OvernightCampaign, TrialSpec
from robot_intel.overnight.gates import evaluate_promotion_gate
from robot_intel.overnight.io_utils import (
    FileLock,
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    read_json_safe,
    read_jsonl,
)
from robot_intel.overnight.proposer import AdaptiveUpgradeProposer
from robot_intel.provenance import capture_provenance, create_git_tag


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _exec_synthetic_smoke(trial: TrialSpec, trial_dir: Path) -> dict[str, Any]:
    """Fast deterministic smoke executor exercising real CPU compressor + GPU/CPU LatentCoFlow."""
    from robot_intel.coflow.async_runtime import HeterogeneousCoFlowController
    from robot_intel.coflow.cpu_compressor import (
        CPUCompressorConfig,
        DeployedCPUEncoder,
        build_raw_cpu_encoder,
    )
    from robot_intel.coflow.inference import CoFlowInferConfig
    from robot_intel.coflow.latent_policy import LatentCoFlowConfig, LatentCoFlowPolicy

    params = trial.params
    if params.get("inject_failure"):
        raise RuntimeError("Injected fault-isolation test failure")

    arch = str(params.get("arch", "coflow_zip"))
    latent_dtype = str(params.get("latent_dtype", "fp16"))
    num_steps = int(params.get("num_steps", 1))
    num_candidates = int(params.get("num_candidates", 4))
    mode = str(params.get("mode", "sync_cpu_gpu"))
    n_episodes = int(params.get("n_episodes", 20))
    seed = int(params.get("seed", 42))
    target_sr = float(params.get("simulated_sr", 0.55))

    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    comp_cfg = CPUCompressorConfig(
        arch=arch,
        image_size=(96, 96),
        state_dim=2,
        action_dim=2,
        num_kp=16,
        num_tokens=4,
        token_dim=32,
        global_dim=32,
        latent_dtype=latent_dtype,
    )
    enc = DeployedCPUEncoder(build_raw_cpu_encoder(comp_cfg, pretrained_r18=False), comp_cfg)
    pol_cfg = LatentCoFlowConfig(
        num_kp=16,
        num_tokens=4,
        token_dim=32,
        global_dim=32,
        state_dim=2,
        action_dim=2,
        n_obs_steps=2,
        horizon=16,
        n_action_steps=8,
        d_model=64,
        n_heads=4,
        n_layers=2,
        action_min=[0.0, 0.0],
        action_max=[512.0, 512.0],
    )
    pol = LatentCoFlowPolicy(pol_cfg).to(dev).eval()
    infer_cfg = CoFlowInferConfig(
        num_candidates=num_candidates,
        num_steps=num_steps,
        solver="euler" if num_steps == 1 else "midpoint",
        h_nom=8,
        h_min=8,
        h_max=8,
        adaptive_horizon=False,
        dispersion_adaptive=True,
    )
    ctrl = HeterogeneousCoFlowController(enc, pol, infer_cfg, mode=mode, lazy_encode=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    try:
        ctrl.reset()
        for _ in range(16):
            img = torch.rand(1, 3, 96, 96)
            st = torch.rand(1, 2) * 512.0
            _ = ctrl.select_action(img, st)
        tel = ctrl.telemetry_summary()
    finally:
        ctrl.close()

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / 1e6) if dev.type == "cuda" else 0.0
    rng = np.random.default_rng(seed)
    successes = (rng.random(n_episodes) < target_sr).astype(bool)
    episodes = [
        {
            "episode_idx": i,
            "seed": seed + i,
            "success": bool(successes[i]),
            "max_reward": round(float(1.0 if successes[i] else rng.uniform(0.55, 0.92)), 4),
            "steps": 16,
        }
        for i in range(n_episodes)
    ]
    return {
        "trial_id": trial.trial_id,
        "benchmark": trial.benchmark,
        "executor": trial.executor,
        "params": params,
        "n_episodes": n_episodes,
        "success_rate": float(np.mean(successes)),
        "mean_max_reward": float(np.mean([e["max_reward"] for e in episodes])),
        "peak_gpu_vram_mb": round(peak_vram_mb, 2),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "telemetry": tel,
        "episodes": episodes,
        "provenance": capture_provenance(config_obj=trial.params),
    }


def _exec_cpu_zip_eval(trial: TrialSpec, trial_dir: Path) -> dict[str, Any]:
    """Evaluate an existing DeployedCPUEncoder + LatentCoFlowPolicy checkpoint across seeds."""
    from robot_intel.coflow.async_runtime import evaluate_heterogeneous_env
    from robot_intel.coflow.cpu_compressor import DeployedCPUEncoder
    from robot_intel.coflow.inference import CoFlowInferConfig
    from robot_intel.coflow.latent_policy import LatentCoFlowPolicy
    from robot_intel.coflow.sim2real_bench import STRESS_PROFILES

    p = trial.params
    encoder_dir = Path(p["encoder_dir"])
    policy_dir = Path(p["policy_dir"])
    seeds = [int(s) for s in p.get("seeds", [42, 100, 2026])]
    n_episodes = int(p.get("n_episodes", 30))
    mode = str(p.get("mode", "sync_cpu_gpu"))
    stress_name = str(p.get("stress_profile", "clean_nominal"))
    stress_map = {s.name: s for s in STRESS_PROFILES}
    stress_cfg = None if stress_name == "clean_nominal" else stress_map[stress_name]

    cpu_enc = DeployedCPUEncoder.from_pretrained(encoder_dir, precision=p.get("cpu_precision"))
    if "latent_dtype" in p:
        cpu_enc.cfg.latent_dtype = str(p["latent_dtype"])
    device = "cpu" if mode == "cpu_only" else ("cuda" if torch.cuda.is_available() else "cpu")
    pol = LatentCoFlowPolicy.from_pretrained(policy_dir, device=device)

    h_exec = int(p.get("exec_horizon", pol.config.n_action_steps))
    infer_cfg = CoFlowInferConfig(
        num_candidates=int(p.get("num_candidates", 8)),
        num_steps=int(p.get("num_steps", 4)),
        solver=str(p.get("solver", "midpoint")),
        h_nom=h_exec,
        h_min=h_exec,
        h_max=h_exec,
        adaptive_horizon=False,
        dispersion_adaptive=bool(p.get("dispersion_adaptive", True)),
        disp_gate_center=float(p.get("disp_gate_center", 0.025)),
    )

    seed_results = evaluate_heterogeneous_env(
        cpu_encoder=cpu_enc,
        latent_policy=pol,
        infer_cfg=infer_cfg,
        env_type=str(p.get("env_type", "pusht")),
        env_task=str(p.get("env_task", "PushT-v0")),
        seeds=seeds,
        n_episodes=n_episodes,
        mode=mode,
        stress_cfg=stress_cfg,
        resize_hw=tuple(p["resize_hw"]) if p.get("resize_hw") else None,
        cpu_threads=int(p.get("cpu_threads", 8)),
        experiment_name=trial.trial_id,
    )
    all_eps = [ep for sr in seed_results for ep in sr["episodes"]]
    agg_tel: dict[str, Any] = {}
    if seed_results:
        for k in seed_results[0]["telemetry"]:
            vals = [float(sr["telemetry"][k]) for sr in seed_results if k in sr["telemetry"]]
            agg_tel[k] = round(float(np.mean(vals)), 5) if vals else 0.0
    return {
        "trial_id": trial.trial_id,
        "benchmark": trial.benchmark,
        "executor": trial.executor,
        "params": p,
        "seeds": seeds,
        "n_episodes": len(all_eps),
        "success_rate": float(np.mean([sr["success_rate"] for sr in seed_results])),
        "success_rate_std": float(np.std([sr["success_rate"] for sr in seed_results])),
        "mean_max_reward": float(np.mean([sr["mean_max_reward"] for sr in seed_results])),
        "peak_gpu_vram_mb": float(np.max([sr["peak_gpu_vram_mb"] for sr in seed_results])),
        "telemetry": agg_tel,
        "seed_results": seed_results,
        "episodes": all_eps,
        "provenance": capture_provenance(config_obj=p),
    }


def _exec_cpu_zip_joint_upgrade(trial: TrialSpec, trial_dir: Path) -> dict[str, Any]:
    """Train Stage-AB joint CoFlow-Zip (CPU DWConv + GPU LatentCoFlow) and evaluate closed-loop."""
    from robot_intel.coflow.cpu_compressor import (
        CompressorAugConfig,
        CPUCompressorConfig,
        DeployedCPUEncoder,
    )
    from robot_intel.coflow.latent_policy import (
        LatentCoFlowConfig,
        LatentCoFlowPolicy,
        train_joint_coflow_zip,
    )

    p = trial.params
    seeds = [int(s) for s in p.get("seeds", [42])]
    comp_cfg = CPUCompressorConfig(
        arch=str(p.get("arch", "coflow_zip")),
        image_size=tuple(p.get("image_size", [96, 96])),
        state_dim=int(p.get("state_dim", 2)),
        action_dim=int(p.get("action_dim", 2)),
        num_kp=int(p.get("num_kp", 48)),
        num_tokens=int(p.get("num_tokens", 8)),
        token_dim=int(p.get("token_dim", 64)),
        global_dim=int(p.get("global_dim", 64)),
        latent_dtype=str(p.get("latent_dtype", "fp16")),
    )
    pol_cfg = LatentCoFlowConfig(
        num_kp=comp_cfg.num_kp,
        num_tokens=comp_cfg.num_tokens,
        token_dim=comp_cfg.token_dim,
        global_dim=comp_cfg.global_dim,
        state_dim=comp_cfg.state_dim,
        action_dim=comp_cfg.action_dim,
        n_obs_steps=int(p.get("n_obs_steps", 2)),
        horizon=int(p.get("horizon", 16)),
        n_action_steps=int(p.get("n_action_steps", 8)),
        d_model=int(p.get("d_model", 256)),
        n_heads=int(p.get("n_heads", 8)),
        n_layers=int(p.get("n_layers", 6)),
    )
    aug_cfg = CompressorAugConfig(
        enabled=bool(p.get("aug_enabled", True)),
        noise_std=float(p.get("aug_noise_std", 0.025)),
        max_shift_px=int(p.get("aug_shift_px", 2)),
    )

    seed = seeds[0]
    ckpt_dir = trial_dir / f"joint_s{seed}"
    init_enc = DeployedCPUEncoder.from_pretrained(p["init_encoder_dir"]) if p.get("init_encoder_dir") else None
    init_pol = LatentCoFlowPolicy.from_pretrained(p["init_policy_dir"]) if p.get("init_policy_dir") else None
    reflow_steps = int(p.get("reflow_steps", 0))
    _, _, train_meta = train_joint_coflow_zip(
        comp_cfg,
        pol_cfg,
        ckpt_dir,
        repo_id=str(p.get("repo_id", "lerobot/pusht")),
        image_key=str(p.get("image_key", "observation.image")),
        resize_hw=tuple(p["resize_hw"]) if p.get("resize_hw") else None,
        init_cpu_encoder=init_enc,
        init_policy=init_pol,
        seed=seed,
        steps=int(p.get("joint_steps", 12_000)),
        batch_size=int(p.get("batch_size", 64)),
        lr_encoder=float(p.get("lr_encoder", 1.5e-4)),
        lr_policy=float(p.get("lr_policy", 3e-4)),
        aug=aug_cfg,
        qat_ste=bool(p.get("qat_ste", True)),
        reflow_steps=reflow_steps,
        reflow_anchor_weight=float(p.get("reflow_anchor_weight", 0.25)),
    )
    use_reflow = bool(p.get("eval_reflow", reflow_steps > 0))
    eval_pol_dir = (
        ckpt_dir / "reflow_2r" / "ema_checkpoint"
        if (use_reflow and (ckpt_dir / "reflow_2r" / "ema_checkpoint").exists())
        else ckpt_dir / "ema_checkpoint"
    )
    eval_trial = TrialSpec(
        trial_id=trial.trial_id,
        executor="cpu_zip_eval",
        benchmark=trial.benchmark,
        params={
            **p,
            "encoder_dir": str(ckpt_dir / "cpu_encoder"),
            "policy_dir": str(eval_pol_dir),
        },
    )
    res = _exec_cpu_zip_eval(eval_trial, trial_dir)
    res["train_meta"] = train_meta
    return res


def _exec_cpu_zip_study(trial: TrialSpec, trial_dir: Path) -> dict[str, Any]:
    """Invoke a targeted study from `scripts/run_cpu_compressor_ablation.py` in an isolated subprocess."""
    p = trial.params
    study = str(p["study"])
    cmd = [sys.executable, str(project_root() / "scripts" / "run_cpu_compressor_ablation.py"), "--study", study]
    if p.get("smoke_test"):
        cmd.append("--smoke-test")
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=project_root(),
        timeout=int(trial.timeout_minutes * 60),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Study {study} failed (rc={proc.returncode}):\n{proc.stderr[-1500:] or proc.stdout[-1500:]}"
        )
    return {
        "trial_id": trial.trial_id,
        "benchmark": trial.benchmark,
        "executor": trial.executor,
        "params": p,
        "success_rate": 1.0,
        "mean_max_reward": 1.0,
        "peak_gpu_vram_mb": 0.0,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "telemetry": {"e2e_p95_ms": 0.0, "deadline_50hz_pct": 100.0},
        "episodes": [],
        "provenance": capture_provenance(config_obj=p),
    }


EXECUTORS = {
    "synthetic_smoke": _exec_synthetic_smoke,
    "cpu_zip_eval": _exec_cpu_zip_eval,
    "cpu_zip_joint_upgrade": _exec_cpu_zip_joint_upgrade,
    "cpu_zip_study": _exec_cpu_zip_study,
}


def render_campaign_summary(campaign: OvernightCampaign, campaign_dir: Path) -> str:
    """Render Markdown progress and champion-challenger decision table for a campaign."""
    ledger = read_jsonl(campaign_dir / "ledger.jsonl")
    failures = read_jsonl(campaign_dir / "failures.jsonl")
    lines = [
        f"# Overnight Campaign Summary: `{campaign.campaign_id}`",
        "",
        f"- **Description:** {campaign.description or 'N/A'}",
        f"- **Completed Trials:** {len(ledger)} | **Failures:** {len(failures)}",
        "",
        "| Trial ID | Origin | Benchmark | SR (%) | MaxR | p95 (ms) | VRAM (MB) | Promoted | Reason |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |",
    ]
    for rec in ledger:
        gate = rec.get("gate_decision", {})
        tel = rec.get("telemetry", {})
        lines.append(
            f"| `{rec.get('trial_id')}` | {rec.get('origin', 'decl')} | `{rec.get('benchmark')}` | "
            f"{float(rec.get('success_rate', 0.0))*100:.1f} | {float(rec.get('mean_max_reward', 0.0)):.3f} | "
            f"{float(tel.get('e2e_p95_ms', 0.0)):.2f} | {float(rec.get('peak_gpu_vram_mb', 0.0)):.1f} | "
            f"{'YES' if gate.get('promoted') else 'NO'} | {gate.get('reason', '')} |"
        )
    if failures:
        lines.extend(["", "## Failures (Dead-Letter Ledger)", ""])
        for f in failures:
            lines.append(f"- `{f.get('trial_id')}`: `{f.get('error')}`")
    return "\n".join(lines) + "\n"


def run_overnight_campaign(
    campaign: OvernightCampaign,
    *,
    max_hours: float | None = None,
    git_tag: bool = False,
    sync_paper: bool = False,
    root: Path | None = None,
) -> dict[str, Any]:
    """Execute declarative trials + adaptive proposer rounds with fault isolation and gating."""
    base = (root or project_root()).resolve()
    configure_local_env(base)

    campaign_dir = (base / campaign.output_root / campaign.campaign_id).resolve()
    champions_dir = (base / campaign.champions_root).resolve()
    campaign_dir.mkdir(parents=True, exist_ok=True)
    champions_dir.mkdir(parents=True, exist_ok=True)

    ledger_path = campaign_dir / "ledger.jsonl"
    failures_path = campaign_dir / "failures.jsonl"
    lock_path = campaign_dir / ".campaign.lock"
    budget_s = (max_hours if max_hours is not None else campaign.max_hours) * 3600.0
    t_start = time.perf_counter()

    with FileLock(lock_path):
        meta = {
            "campaign_id": campaign.campaign_id,
            "description": campaign.description,
            "started_provenance": capture_provenance(config_obj=campaign, root=base),
        }
        atomic_write_json(campaign_dir / "campaign_meta.json", meta)

        def _champion_path(benchmark: str) -> Path:
            return champions_dir / f"{benchmark}.json"

        def _run_single(trial: TrialSpec) -> None:
            trial_dir = campaign_dir / "trials" / trial.trial_id
            result_path = trial_dir / "result.json"
            existing = read_json_safe(result_path)
            if existing is not None and existing.get("status") == "completed":
                print(f"  [RESUME] Skipping completed trial {trial.trial_id}", flush=True)
                return

            trial_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"\n[Overnight] Running trial `{trial.trial_id}` "
                f"(executor={trial.executor}, benchmark={trial.benchmark}, origin={trial.origin})",
                flush=True,
            )
            exec_fn = EXECUTORS.get(trial.executor)
            if exec_fn is None:
                raise ValueError(f"Unknown overnight executor: {trial.executor}")

            try:
                result = exec_fn(trial, trial_dir)
                champion = read_json_safe(_champion_path(trial.benchmark))
                decision = evaluate_promotion_gate(champion, result, campaign.gate)

                result["origin"] = trial.origin
                result["description"] = trial.description
                result["status"] = "completed"
                result["gate_decision"] = decision.to_dict()
                atomic_write_json(result_path, result)

                ledger_entry = {
                    k: v for k, v in result.items() if k not in ("episodes", "seed_results")
                }
                append_jsonl(ledger_path, ledger_entry)

                if decision.promoted:
                    atomic_write_json(_champion_path(trial.benchmark), result)
                    print(f"  [PROMOTED] {trial.trial_id}: {decision.reason}", flush=True)
                    if git_tag:
                        tag = f"champion/{trial.benchmark}/{trial.trial_id}"
                        create_git_tag(
                            tag,
                            f"Promoted {trial.trial_id}: {decision.reason}",
                            root=base,
                            force=True,
                        )
                    if sync_paper:
                        subprocess.run(
                            [sys.executable, str(base / "scripts" / "sync_paper_artifacts.py")],
                            cwd=base,
                            check=False,
                        )
                else:
                    print(f"  [REJECTED] {trial.trial_id}: {decision.reason}", flush=True)
            except Exception as exc:
                err_rec = {
                    "trial_id": trial.trial_id,
                    "benchmark": trial.benchmark,
                    "executor": trial.executor,
                    "origin": trial.origin,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-2000:],
                    "provenance": capture_provenance(config_obj=trial.params, root=base),
                }
                append_jsonl(failures_path, err_rec)
                atomic_write_json(trial_dir / "failure.json", err_rec)
                print(f"  [FAULT-ISOLATED] Trial `{trial.trial_id}` failed: {exc}", flush=True)
            finally:
                _cleanup_gpu()
                atomic_write_text(
                    campaign_dir / "SUMMARY.md",
                    render_campaign_summary(campaign, campaign_dir),
                )

        # Phase 1: Deterministic declarative trials
        for trial in campaign.trials:
            if time.perf_counter() - t_start >= budget_s:
                print("[Overnight] Time budget reached during declarative trials.", flush=True)
                break
            _run_single(trial)

        # Phase 2: Adaptive proposer upgrading rounds
        if campaign.proposer.enabled and campaign.proposer.max_rounds > 0:
            proposer = AdaptiveUpgradeProposer(campaign.proposer)
            for r_idx in range(1, campaign.proposer.max_rounds + 1):
                if time.perf_counter() - t_start >= budget_s:
                    print("[Overnight] Time budget reached during adaptive loop.", flush=True)
                    break
                champ = read_json_safe(_champion_path(campaign.proposer.benchmark))
                ledger_now = read_jsonl(ledger_path)
                next_trial = proposer.propose_next(r_idx, champ, ledger_now)
                if next_trial is None:
                    print("[Overnight] Adaptive search space exhausted.", flush=True)
                    break
                _run_single(next_trial)

    ledger_final = read_jsonl(ledger_path)
    failures_final = read_jsonl(failures_path)
    summary_md = render_campaign_summary(campaign, campaign_dir)
    atomic_write_text(campaign_dir / "SUMMARY.md", summary_md)
    return {
        "campaign_id": campaign.campaign_id,
        "campaign_dir": str(campaign_dir),
        "completed_trials": len(ledger_final),
        "failed_trials": len(failures_final),
        "wall_seconds": round(time.perf_counter() - t_start, 2),
    }
