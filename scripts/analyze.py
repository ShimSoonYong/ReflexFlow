"""Unified statistical hypothesis testing and episode-level failure forensics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from robot_intel.campaigns.gates import bootstrap_ci_diff, holm_bonferroni, permutation_test_two_sided
from robot_intel.env_paths import project_root
from robot_intel.provenance import capture_provenance


def extract_episodes(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Extract episode-level binary success and max-reward arrays from a file or seed folder."""
    files = sorted(path.glob("seed_*.json")) if path.is_dir() else [path]
    srs: list[float] = []
    mrs: list[float] = []
    for f in files:
        if not f.exists():
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        eps = data.get("episodes", [])
        if not eps and "seeds" in data and isinstance(data["seeds"], list):
            for s in data["seeds"]:
                if isinstance(s, dict):
                    eps.extend(s.get("episodes", []))
        for e in eps:
            srs.append(1.0 if e.get("success") else 0.0)
            mrs.append(float(e.get("max_reward", 0.0)))
    return np.asarray(srs, dtype=np.float64), np.asarray(mrs, dtype=np.float64)


def compare_pair(
    cid: str,
    desc: str,
    path_a: Path,
    path_b: Path,
    *,
    metric: str = "sr",
    n_perm: int = 10_000,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any] | None:
    if not path_a.exists() or not path_b.exists():
        return None
    sr_a, mr_a = extract_episodes(path_a)
    sr_b, mr_b = extract_episodes(path_b)
    arr_a = sr_a * 100.0 if metric == "sr" else mr_a
    arr_b = sr_b * 100.0 if metric == "sr" else mr_b
    if len(arr_a) == 0 or len(arr_b) == 0:
        return None
    p_raw = permutation_test_two_sided(arr_b, arr_a, n_perm=n_perm, seed=seed)
    ci_lo, ci_hi = bootstrap_ci_diff(arr_b, arr_a, n_boot=n_boot, seed=seed)
    return {
        "id": cid,
        "description": desc,
        "metric": metric,
        "n_a": int(len(arr_a)),
        "n_b": int(len(arr_b)),
        "mean_a": round(float(np.mean(arr_a)), 3),
        "mean_b": round(float(np.mean(arr_b)), 3),
        "delta": round(float(np.mean(arr_a) - np.mean(arr_b)), 3),
        "ci95_low": round(float(ci_lo), 3),
        "ci95_high": round(float(ci_hi), 3),
        "p_raw": round(float(p_raw), 6),
    }


def run_failure_forensics(root: Path) -> dict[str, Any]:
    """Quantify near-miss and stage-stall failure modes across PushT and ALOHA checkpoints."""
    report: dict[str, Any] = {}
    pusht_targets = {
        "pusht_omni_full_ov_mid2": root / "results/cpu_zip/v4_sota/pusht_scaled_t2/v4_full_ov_s1_mid2_h4",
        "pusht_omni_full_ov_1nfe": root / "results/cpu_zip/v4_sota/pusht_scaled_t2/v4_full_ov_mf_1nfe_h4",
        "pusht_dense_xl": root / "results/dense_sota/pusht/coflow_dense_xl",
    }
    for name, p in pusht_targets.items():
        if not p.exists():
            continue
        sr, mr = extract_episodes(p)
        if len(sr) == 0:
            continue
        fail_mr = mr[sr < 0.5]
        report[name] = {
            "n_episodes": int(len(sr)),
            "sr_pct": round(float(np.mean(sr) * 100.0), 2),
            "n_failures": int(len(fail_mr)),
            "fail_median_max_reward": round(float(np.median(fail_mr)), 4) if len(fail_mr) else None,
            "near_miss_ge_090": int(np.sum(fail_mr >= 0.90)),
            "macro_fail_lt_050": int(np.sum(fail_mr < 0.50)),
        }

    aloha_targets = {
        "aloha_insertion_omni_ov_bf16": root / "results/cpu_zip/v4_sota/aloha_480p_scaled/aloha_480p_v4_ov_bf16_s1_mid4_h50",
        "aloha_insertion_prism_1nfe": root / "results/cpu_zip/study4_aloha_480p/aloha_480p_coflow_zip_v3__mf_1nfe_DA_N8",
        "aloha_insertion_dense_xl": root / "results/dense_sota/aloha_insertion/coflow_dense_xl",
    }
    for name, p in aloha_targets.items():
        if not p.exists():
            continue
        sr, mr = extract_episodes(p)
        if len(sr) == 0:
            continue
        stages = [int(round(float(x))) for x in mr]
        report[name] = {
            "n_episodes": int(len(sr)),
            "sr_pct": round(float(np.mean(sr) * 100.0), 2),
            "mean_max_reward": round(float(np.mean(mr)), 3),
            "stage_histogram": {str(k): stages.count(k) for k in range(5)},
        }
    return report


def run_suite_stats(root: Path, suite: str, out_path: Path | None) -> int:
    comparisons: list[tuple[str, str, Path, Path, str]] = []
    v4_p = root / "results/cpu_zip/v4_sota/pusht_scaled_t2"
    v4_a = root / "results/cpu_zip/v4_sota/aloha_480p_scaled"
    dense = root / "results/dense_sota"
    s2 = root / "results/cpu_zip/study2_pusht_ablation"
    s3 = root / "results/cpu_zip/study3_rdc_quant"
    s4 = root / "results/cpu_zip/study4_aloha_480p"
    hub_ddim10_da = root / "results/sota_v2/hub_ddim10_da_n8"

    if suite in ("all", "pusht"):
        comparisons.extend(
            [
                ("pusht_full_ov_vs_frozen", "PushT Full-OV Mid-2 vs Frozen Stage-A", v4_p / "v4_full_ov_s1_mid2_h4", s3 / "rdc_compact_684B_int8", "sr"),
                ("pusht_full_ov_vs_hub_da", "PushT Full-OV Mid-2 vs Hub DDIM-10+DA", v4_p / "v4_full_ov_s1_mid2_h4", hub_ddim10_da, "sr"),
                ("pusht_anchor_xl_maxr_vs_hub", "PushT CoFlow-AnchorFlow-XL MaxR vs Hub Diffusion (263M)", dense / "pusht/coflow_dense_xl", hub_ddim10_da, "max_reward"),
                ("pusht_anchor_xl_maxr_vs_omni", "PushT CoFlow-AnchorFlow-XL MaxR vs OmniRepDW (29M)", dense / "pusht/coflow_dense_xl", v4_p / "v4_full_ov_s1_mid2_h4", "max_reward"),
                ("pusht_anchor_xl_sr_vs_dit", "PushT CoFlow-AnchorFlow-XL SR vs Bare-GPU DiT", dense / "pusht/coflow_dense_xl", dense / "pusht/dit", "sr"),
                ("pusht_anchor_xl_sr_vs_vqbet", "PushT CoFlow-AnchorFlow-XL SR vs VQ-BeT", dense / "pusht/coflow_dense_xl", dense / "pusht/vqbet", "sr"),
                ("pusht_omni_sr_vs_dit", "PushT OmniRepDW Full-OV SR vs Bare-GPU DiT", v4_p / "v4_full_ov_s1_mid2_h4", dense / "pusht/dit", "sr"),
            ]
        )
    if suite in ("all", "aloha"):
        comparisons.extend(
            [
                ("aloha_ins_omni_vs_mse", "ALOHA Insertion OmniRepDW vs Naive MSE", v4_a / "aloha_480p_v4_ov_bf16_s1_mid4_h50", s4 / "aloha_480p_naive_mse_ae__base_DA_N8", "sr"),
                ("aloha_ins_prism_vs_r18", "ALOHA Insertion PRISM 1-NFE vs Frozen R18", s4 / "aloha_480p_coflow_zip_v3__mf_1nfe_DA_N8", s4 / "aloha_480p_tf_frozen_r18__base_DA_N8", "sr"),
                ("aloha_tr_anchor_vs_dit", "ALOHA TransferCube CoFlow-AnchorFlow-Compact vs Bare-GPU DiT", dense / "aloha_transfer/coflow_r18_anchor_compact", dense / "aloha_transfer/dit", "sr"),
                ("aloha_tr_anchor_vs_vqbet", "ALOHA TransferCube CoFlow-AnchorFlow-Compact vs VQ-BeT", dense / "aloha_transfer/coflow_r18_anchor_compact", dense / "aloha_transfer/vqbet", "sr"),
                ("aloha_tr_anchor_vs_hub_act", "ALOHA TransferCube CoFlow-AnchorFlow-Compact vs Hub ACT (51.6M)", dense / "aloha_transfer/coflow_r18_anchor_compact", dense / "aloha_transfer/hub_act", "sr"),
            ]
        )
    if suite in ("all", "metaworld"):
        comparisons.extend(
            [
                ("mw_anchor_xl_vs_vqbet", "Meta-World MT10 CoFlow-AnchorFlow-XL vs VQ-BeT", dense / "metaworld_mt10/coflow_dense_xl", dense / "metaworld_mt10/vqbet", "sr"),
                ("mw_anchor_xl_vs_dit", "Meta-World MT10 CoFlow-AnchorFlow-XL vs Bare-GPU DiT", dense / "metaworld_mt10/coflow_dense_xl", dense / "metaworld_mt10/dit", "sr"),
                ("mw_anchor_xl_vs_act", "Meta-World MT10 CoFlow-AnchorFlow-XL vs Bare-GPU ACT", dense / "metaworld_mt10/coflow_dense_xl", dense / "metaworld_mt10/act", "sr"),
            ]
        )
    _ = s2

    rows: list[dict[str, Any]] = []
    for idx, (cid, desc, pa, pb, metric) in enumerate(comparisons):
        r = compare_pair(cid, desc, pa, pb, metric=metric, seed=42 + idx)
        if r is not None:
            rows.append(r)

    if rows:
        adj = holm_bonferroni([float(r["p_raw"]) for r in rows])
        for r, ph in zip(rows, adj, strict=True):
            r["p_holm"] = round(float(ph), 6)
            r["significant_005"] = bool(ph <= 0.05)

    payload = {
        "suite": suite,
        "n_comparisons": len(rows),
        "comparisons": rows,
        "provenance": capture_provenance(root=root),
    }
    print(json.dumps(payload, indent=2))
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Statistical hypothesis testing and failure forensics.")
    parser.add_argument("--suite", choices=("all", "pusht", "aloha", "metaworld"), default="all")
    parser.add_argument("--failure-forensics", action="store_true", help="Print near-miss and stage-stall diagnostics.")
    parser.add_argument("--out", default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    root = project_root()
    if args.failure_forensics:
        rep = run_failure_forensics(root)
        print(json.dumps(rep, indent=2))
        if args.out:
            p = Path(args.out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return 0
    return run_suite_stats(root, args.suite, Path(args.out) if args.out else None)


if __name__ == "__main__":
    raise SystemExit(main())
