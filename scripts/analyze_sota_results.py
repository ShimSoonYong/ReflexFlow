#!/usr/bin/env python3
"""Aggregate all SOTA v1, SOTA v2, and baseline multi-seed metrics with statistical tests into ieee_master_stats.json."""

from __future__ import annotations

import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _bootstrap_diff_pvalue(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> dict[str, float]:
    """Two-sided nonparametric permutation / bootstrap test for mean(a) - mean(b)."""
    rng = np.random.default_rng(seed)
    obs_diff = float(np.mean(a) - np.mean(b))
    idx_a = rng.integers(0, len(a), size=(n_boot, len(a)))
    idx_b = rng.integers(0, len(b), size=(n_boot, len(b)))
    diffs = a[idx_a].mean(axis=1) - b[idx_b].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    pooled = np.concatenate([a, b])
    na = len(a)
    perm_ge = 0
    for _ in range(n_boot):
        perm = rng.permutation(pooled)
        d = float(perm[:na].mean() - perm[na:].mean())
        if abs(d) >= abs(obs_diff) - 1e-12:
            perm_ge += 1
    p_val = float((perm_ge + 1) / (n_boot + 1))
    return {"diff": obs_diff, "ci95_lo": ci_lo, "ci95_hi": ci_hi, "p_value": p_val}


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = sorted(rows, key=lambda r: int(r["seed"]))
    srs = np.array([r["success_rate"] * 100.0 for r in rows], dtype=float)
    mrs = np.array([r["mean_max_reward"] for r in rows], dtype=float)
    p50 = np.array([r["latency_p50_ms"] for r in rows], dtype=float)
    p95 = np.array([r["latency_p95_ms"] for r in rows], dtype=float)
    hz = np.array([r["control_hz"] for r in rows], dtype=float)
    vram = np.array([r["peak_vram_mb"] for r in rows], dtype=float)
    ov = np.array([r.get("policy_overrides", {}).get("mean_overlap_rms", np.nan) for r in rows], dtype=float)
    jk = np.array([r.get("policy_overrides", {}).get("mean_jerk_rms", np.nan) for r in rows], dtype=float)
    disp = np.array([r.get("policy_overrides", {}).get("mean_dispersion", np.nan) for r in rows], dtype=float)

    ep_succ = np.array([1.0 if e["success"] else 0.0 for r in rows for e in r.get("episodes", [])], dtype=float)
    ep_maxr = np.array([float(e["max_reward"]) for r in rows for e in r.get("episodes", [])], dtype=float)

    tm = [r.get("train_meta", {}) for r in rows if r.get("train_meta")]
    train_s = [float(x["train_wall_seconds"]) for x in tm if x.get("train_wall_seconds") is not None]
    n_params = next((int(x["n_params"]) for x in tm if x.get("n_params")), None)
    peak_train_gb = [float(x["peak_train_mem_gb"]) for x in tm if x.get("peak_train_mem_gb") is not None]

    return {
        "n_seeds": len(rows),
        "seeds": [int(r["seed"]) for r in rows],
        "total_episodes": int(sum(int(r["n_episodes"]) for r in rows)),
        "sr_mean": float(srs.mean()),
        "sr_std": float(srs.std()),
        "sr_per_seed": [round(float(x), 2) for x in srs],
        "maxr_mean": float(mrs.mean()),
        "maxr_std": float(mrs.std()),
        "p50_ms_mean": float(p50.mean()),
        "p95_ms_mean": float(p95.mean()),
        "hz_mean": float(hz.mean()),
        "vram_mb_mean": float(vram.mean()),
        "overlap_rms_mean": float(np.nanmean(ov)) if np.isfinite(ov).any() else None,
        "jerk_rms_mean": float(np.nanmean(jk)) if np.isfinite(jk).any() else None,
        "dispersion_mean": float(np.nanmean(disp)) if np.isfinite(disp).any() else None,
        "n_params": n_params,
        "train_wall_min_mean": float(np.mean(train_s) / 60.0) if train_s else None,
        "peak_train_gb_mean": float(np.mean(peak_train_gb)) if peak_train_gb else None,
        "_ep_succ": ep_succ,
        "_ep_maxr": ep_maxr,
    }


def _summarize_libero40_macro(v2_stats: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    methods = ["vla_K2_h25_N1", "vla_K2_h25_DA_N4", "vla_K2_h25_RTC"]
    macro: dict[str, dict[str, Any]] = {}
    for m in methods:
        sub = [v2_stats[f"{m}__{s}"] for s in suites if f"{m}__{s}" in v2_stats]
        if len(sub) != 4:
            continue
        ep_succ = np.concatenate([g["_ep_succ"] for g in sub])
        ep_maxr = np.concatenate([g["_ep_maxr"] for g in sub])
        # Per-seed macro SR across all 4 suites (average over 4 suites for each seed)
        seed_srs = np.mean(np.array([g["sr_per_seed"] for g in sub], dtype=float), axis=0)
        macro[m] = {
            "n_suites": 4,
            "total_episodes": int(sum(g["total_episodes"] for g in sub)),
            "sr_mean": float(np.mean([g["sr_mean"] for g in sub])),
            "sr_std": float(seed_srs.std()),
            "sr_per_suite": {s: round(float(v2_stats[f"{m}__{s}"]["sr_mean"]), 2) for s in suites},
            "sr_std_per_suite": {s: round(float(v2_stats[f"{m}__{s}"]["sr_std"]), 2) for s in suites},
            "p95_ms_mean": float(np.mean([g["p95_ms_mean"] for g in sub])),
            "hz_mean": float(np.mean([g["hz_mean"] for g in sub])),
            "vram_mb_mean": float(np.mean([g["vram_mb_mean"] for g in sub])),
            "overlap_rms_mean": float(np.mean([g["overlap_rms_mean"] for g in sub if g["overlap_rms_mean"] is not None])),
            "jerk_rms_mean": float(np.mean([g["jerk_rms_mean"] for g in sub if g["jerk_rms_mean"] is not None])),
            "_ep_succ": ep_succ,
            "_ep_maxr": ep_maxr,
        }
    return macro


def _load_stage5_hil() -> dict[str, dict[str, Any]]:
    hil: dict[str, dict[str, Any]] = {}
    for p in sorted(glob.glob("results/sota_v2/stage5_sim2real_hil/*.json")):
        stem = Path(p).stem
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        n_ep = int(d["n_episodes_per_seed"])
        seeds = d.get("seeds", [])
        ep_succ_list: list[float] = []
        for s in seeds:
            k_succ = int(round((float(s["sr"]) / 100.0) * n_ep))
            ep_succ_list.extend([1.0] * k_succ + [0.0] * (n_ep - k_succ))
        hil[stem] = {
            "stress_name": d["stress"]["name"],
            "device": d["device"],
            "n_seeds": len(seeds),
            "total_episodes": int(n_ep * len(seeds)),
            "sr_mean": float(d["sr_mean"]),
            "sr_std": float(d["sr_std"]),
            "maxr_mean": float(d["maxr_mean"]),
            "p95_ms_mean": float(d["p95_ms_mean"]),
            "p99_ms_mean": float(d["p99_ms_mean"]),
            "hz_mean": float(d["hz_mean"]),
            "deadline_50hz_pct": float(d["deadline_50hz_pct"]),
            "deadline_100hz_pct": float(d["deadline_100hz_pct"]),
            "overlap_rms_mean": float(d["overlap_rms_mean"]),
            "jerk_rms_mean": float(d["jerk_rms_mean"]),
            "_ep_succ": np.array(ep_succ_list, dtype=float),
        }
    return hil


def main() -> None:
    sota_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in sorted(glob.glob("results/sota/*/*/*.json")):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        sota_groups[d["experiment_name"]].append(d)

    v2_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for stage_dir in (
        "stage1_pusht_2r",
        "stage2_fast_baselines",
        "stage3_aloha_hires",
        "stage4_da_coflow_vs_rtc",
    ):
        for p in sorted(glob.glob(f"results/sota_v2/{stage_dir}/*/*.json")):
            d = json.loads(Path(p).read_text(encoding="utf-8"))
            v2_groups[d["experiment_name"]].append(d)

    base_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in sorted(glob.glob("results/overnight/*/*.json")):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        if isinstance(d.get("seeds"), list) and len(d["seeds"]) > 0 and isinstance(d["seeds"][0], dict):
            key = d["seeds"][0]["experiment_name"]
            base_groups[key] = d["seeds"]

    sota_stats = {k: _summarize_group(v) for k, v in sorted(sota_groups.items())}
    v2_stats = {k: _summarize_group(v) for k, v in sorted(v2_groups.items())}
    base_stats = {k: _summarize_group(v) for k, v in sorted(base_groups.items())}
    libero40_macro = _summarize_libero40_macro(v2_stats)
    hil_stats = _load_stage5_hil()

    # Episode-level significance tests (two-sided permutation + bootstrap 95% CI)
    comparisons: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        # SOTA v1 core comparisons
        ("coflow_10k_eul1_vs_act_100pct", sota_stats["abl_full_10k__eul1_N1"], base_stats["pusht_act_d100pct"]),
        ("coflow_10k_eul1_vs_diff_100pct", sota_stats["abl_full_10k__eul1_N1"], base_stats["pusht_diffusion_d100pct"]),
        ("coflow_20k_mid4_vs_act_100pct", sota_stats["pusht_coflow_d100pct__mid4_N1"], base_stats["pusht_act_d100pct"]),
        ("coflow_20k_mid4_vs_diff_100pct", sota_stats["pusht_coflow_d100pct__mid4_N1"], base_stats["pusht_diffusion_d100pct"]),
        ("coflow_25pct_N8_vs_act_100pct", sota_stats["pusht_coflow_d25pct__mid4_N8"], base_stats["pusht_act_d100pct"]),
        ("coflow_25pct_N8_vs_diff_25pct", sota_stats["pusht_coflow_d25pct__mid4_N8"], base_stats["pusht_diffusion_d25pct"]),
        ("coflow_pp_5m_N8_vs_act_100pct", sota_stats["abl_coflow_pp_5m__mid4_N8"], base_stats["pusht_act_d100pct"]),
        ("coflow_pp_5m_N8_vs_diff_100pct", sota_stats["abl_coflow_pp_5m__mid4_N8"], base_stats["pusht_diffusion_d100pct"]),
        ("hybrid_vs_pure_ln_eul1", sota_stats["abl_full_10k__eul1_N1"], sota_stats["abl_pure_logit_normal__eul1_N1"]),
        ("full_vs_no_ssm_eul1", sota_stats["abl_full_10k__eul1_N1"], sota_stats["abl_no_spatial_softmax__eul1_N1"]),
        ("full_vs_mask_pad_eul1", sota_stats["abl_full_10k__eul1_N1"], sota_stats["abl_mask_padding__eul1_N1"]),
        ("plugin_diff_N8_vs_N1", sota_stats["plugin_diff_ddim10_N8_cons"], sota_stats["plugin_diff_ddim10_N1"]),
        ("aloha_coflow_h50_vs_act_h50", sota_stats["aloha_insertion_coflow__mid4_h50_N1"], base_stats["aloha_insertion_act_h50"]),
        ("aloha_coflow_h50_vs_act_h100", sota_stats["aloha_insertion_coflow__mid4_h50_N1"], base_stats["aloha_insertion_act_h100"]),
        # SOTA v2 Stage 2: Head-to-head 1-NFE fast baselines (exact same 22.1M backbone, 20k steps)
        ("coflow20k_K1_vs_flowpolicy_K1", sota_stats["pusht_coflow_d100pct__eul1_N1"], v2_stats["baseline_flowpolicy__K1"]),
        ("coflow20k_K1N8_vs_flowpolicy_K1", sota_stats["pusht_coflow_d100pct__eul1_N8"], v2_stats["baseline_flowpolicy__K1"]),
        ("coflow20k_K1_vs_shortcut_K1", sota_stats["pusht_coflow_d100pct__eul1_N1"], v2_stats["baseline_shortcut__K1"]),
        ("coflow20k_K1N8_vs_shortcut_K1", sota_stats["pusht_coflow_d100pct__eul1_N8"], v2_stats["baseline_shortcut__K1"]),
        ("coflow20k_K1_vs_consistency_K1", sota_stats["pusht_coflow_d100pct__eul1_N1"], v2_stats["baseline_consistency__K1"]),
        ("coflow_s1_40k_K1_vs_flowpolicy_K1", v2_stats["s1_40k__eul1_N1"], v2_stats["baseline_flowpolicy__K1"]),
        ("coflow_s1_40k_K1_vs_shortcut_K1", v2_stats["s1_40k__eul1_N1"], v2_stats["baseline_shortcut__K1"]),
        ("coflow_2r_eul1_DA_vs_N1", v2_stats["coflow_2r__eul1_DA_N8"], v2_stats["coflow_2r__eul1_N1"]),
        # SOTA v2 Stage 4: High-power 150-ep DDIM-10 & Full LIBERO-40 (240 eps/method)
        ("hp_ddim10_DA_N8_vs_N1", v2_stats["hp_diff_ddim10_DA_N8"], v2_stats["hp_diff_ddim10_N1"]),
        ("libero40_DA_N4_vs_N1", libero40_macro["vla_K2_h25_DA_N4"], libero40_macro["vla_K2_h25_N1"]),
        ("libero40_DA_N4_vs_RTC", libero40_macro["vla_K2_h25_DA_N4"], libero40_macro["vla_K2_h25_RTC"]),
        ("libero10_DA_N4_vs_RTC", v2_stats["vla_K2_h25_DA_N4__libero_10"], v2_stats["vla_K2_h25_RTC__libero_10"]),
        ("libero_spatial_DA_N4_vs_N1", v2_stats["vla_K2_h25_DA_N4__libero_spatial"], v2_stats["vla_K2_h25_N1__libero_spatial"]),
    ]

    # SOTA v2 Stage 3: High-Res 240x320 ALOHA (if present)
    if "aloha_240p__mid4_h50_DA_N8" in v2_stats:
        comparisons.extend([
            ("aloha_240p_DA_vs_N1", v2_stats["aloha_240p__mid4_h50_DA_N8"], v2_stats["aloha_240p__mid4_h50_N1"]),
            ("aloha_240p_DA_vs_RTC", v2_stats["aloha_240p__mid4_h50_DA_N8"], v2_stats["aloha_240p__mid4_h50_RTC"]),
            ("aloha_240p_DA_vs_act_h50", v2_stats["aloha_240p__mid4_h50_DA_N8"], base_stats["aloha_insertion_act_h50"]),
            ("aloha_240p_DA_vs_act_h100", v2_stats["aloha_240p__mid4_h50_DA_N8"], base_stats["aloha_insertion_act_h100"]),
        ])

    sig_tests: dict[str, Any] = {}
    for name, g1, g2 in comparisons:
        sr_test = _bootstrap_diff_pvalue(g1["_ep_succ"] * 100.0, g2["_ep_succ"] * 100.0)
        mr_test = _bootstrap_diff_pvalue(g1["_ep_maxr"], g2["_ep_maxr"])
        sig_tests[name] = {"sr_pp": sr_test, "maxr": mr_test}

    # SOTA v2 Stage 5 HIL SR permutation tests (90 episodes per arm)
    hil_comparisons = [
        ("hil_vis_noise_eul1_DA_vs_RTC", "coflow2r_eul1_DA_N8_gpu__visual_sensor_noise", "coflow2r_mid4_RTC_gpu__visual_sensor_noise"),
        ("hil_delay2_eul1_DA_vs_RTC", "coflow2r_eul1_DA_N8_gpu__delay_2step", "coflow2r_mid4_RTC_gpu__delay_2step"),
        ("hil_combined_eul1_DA_vs_RTC", "coflow2r_eul1_DA_N8_gpu__combined_hil_stress", "coflow2r_mid4_RTC_gpu__combined_hil_stress"),
        ("hil_combined_eul1_DA_vs_mid4_DA", "coflow2r_eul1_DA_N8_gpu__combined_hil_stress", "coflow2r_mid4_DA_N8_gpu__combined_hil_stress"),
    ]
    for name, k1, k2 in hil_comparisons:
        if k1 in hil_stats and k2 in hil_stats:
            sr_test = _bootstrap_diff_pvalue(hil_stats[k1]["_ep_succ"] * 100.0, hil_stats[k2]["_ep_succ"] * 100.0)
            sig_tests[name] = {"sr_pp": sr_test, "maxr": {"diff": hil_stats[k1]["maxr_mean"] - hil_stats[k2]["maxr_mean"], "p_value": None}}

    def _clean(d: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in d.items()}

    total_sota_v1_eps = sum(v["total_episodes"] for v in sota_stats.values())
    total_sota_v2_eps = sum(v["total_episodes"] for v in v2_stats.values()) + sum(v["total_episodes"] for v in hil_stats.values())
    total_base_eps = sum(v["total_episodes"] for v in base_stats.values())
    total_all = total_sota_v1_eps + total_sota_v2_eps + total_base_eps

    out = {
        "total_sota_episodes": total_sota_v1_eps,
        "total_sota_v2_episodes": total_sota_v2_eps,
        "total_baseline_episodes": total_base_eps,
        "total_all_episodes": total_all,
        "sota": _clean(sota_stats),
        "sota_v2": _clean(v2_stats),
        "libero40_macro": _clean(libero40_macro),
        "hil_stress": _clean(hil_stats),
        "baselines": _clean(base_stats),
        "significance_tests": sig_tests,
    }
    Path("results/sota/ieee_master_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(
        f"Total episodes analyzed: {total_sota_v1_eps} (SOTA v1) + {total_sota_v2_eps} (SOTA v2) "
        f"+ {total_base_eps} (Baselines) = {total_all}"
    )
    print("\n=== HEADLINE STATISTICAL SIGNIFICANCE TESTS (Episode-Level Permutation) ===")
    for name, res in sig_tests.items():
        s = res["sr_pp"]
        m = res["maxr"]
        m_str = f"dMaxR={m['diff']:+.3f} p={m['p_value']:.4f}" if m["p_value"] is not None else f"dMaxR={m['diff']:+.3f}"
        print(
            f"{name:36s} | dSR={s['diff']:+6.2f} pp [{s['ci95_lo']:+6.2f}, {s['ci95_hi']:+6.2f}] p={s['p_value']:.4f} | {m_str}"
        )


if __name__ == "__main__":
    main()
