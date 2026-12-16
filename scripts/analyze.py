"""Unified 10k-permutation Holm-Bonferroni statistical hypothesis testing for ReflexFlow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from reflex_flow.campaigns.gates import bootstrap_ci_diff, holm_bonferroni, permutation_test_two_sided
from reflex_flow.env_paths import project_root
from reflex_flow.provenance import capture_provenance


def extract_episodes(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Extract episode-level binary success and max-reward arrays from JSON artifacts."""
    if path.is_dir():
        summary_files = sorted(path.rglob("summary.json"))
        seed_files = sorted(path.glob("seed_*.json"))
        files = seed_files if seed_files else summary_files
    else:
        files = [path]

    srs: list[float] = []
    mrs: list[float] = []
    for f in files:
        if not f.exists():
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        eps = list(data.get("episodes", []))
        if not eps and isinstance(data.get("seeds"), list):
            for s in data["seeds"]:
                if isinstance(s, dict):
                    eps.extend(s.get("episodes", []))
        for e in eps:
            srs.append(1.0 if e.get("success") else 0.0)
            mrs.append(float(e.get("max_reward", 1.0 if e.get("success") else 0.0)))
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
        "mean_a": round(float(np.mean(arr_a)), 2),
        "mean_b": round(float(np.mean(arr_b)), 2),
        "delta": round(float(np.mean(arr_a) - np.mean(arr_b)), 2),
        "ci95_low": round(float(ci_lo), 2),
        "ci95_high": round(float(ci_hi), 2),
        "p_raw": round(float(p_raw), 6),
    }


def run_suite_stats(root: Path, suite: str, out_path: Path | None) -> int:
    rf = root / "results" / "reflexflow"
    comparisons: list[tuple[str, str, Path, Path, str]] = []

    if suite in ("all", "libero", "libero_40"):
        l40 = rf / "libero_40"
        comparisons.extend(
            [
                ("l40_rf_vs_naive", "LIBERO-40: SmolVLA+ReflexFlow vs SmolVLA Naive", l40 / "smolvla_reflexflow_d0", l40 / "smolvla_naive_d0", "sr"),
                ("l40_rf_vs_alone", "LIBERO-40: SmolVLA+ReflexFlow vs ReflexFlow-Alone (0MB)", l40 / "smolvla_reflexflow_d0", l40 / "reflexflow_alone_d0", "sr"),
                ("l40_rf_vs_a2c2", "LIBERO-40: SmolVLA+ReflexFlow (CPU) vs SmolVLA+A2C2 (GPU)", l40 / "smolvla_reflexflow_d0", l40 / "smolvla_a2c2_d0", "sr"),
            ]
        )

    if suite in ("all", "libero", "delay"):
        for su in ("libero_spatial", "libero_10"):
            d_root = rf / su
            for d in (8, 12, 16):
                rf_arm = d_root / f"smolvla_reflexflow_d{d}"
                for b_key, b_lbl in [
                    ("smolvla_naive", "SmolVLA Naive"),
                    ("smolvla_rtc", "SmolVLA+RTC"),
                    ("smolvla_vlash", "SmolVLA+VLASH"),
                    ("smolvla_da_coflow", "SmolVLA+DA-CoFlow"),
                    ("smolvla_a2c2", "SmolVLA+A2C2"),
                ]:
                    comparisons.append(
                        (
                            f"{su}_d{d}_rf_vs_{b_key}",
                            f"{su} (d={d}): SmolVLA+ReflexFlow vs {b_lbl}",
                            rf_arm,
                            d_root / f"{b_key}_d{d}",
                            "sr",
                        )
                    )
            comparisons.append(
                (
                    f"{su}_async_rf_vs_naive",
                    f"{su} Real Async: SmolVLA+ReflexFlow vs Naive",
                    d_root / "smolvla_reflexflow_d0_async",
                    d_root / "smolvla_naive_d0_async",
                    "sr",
                )
            )

    if suite in ("all", "libero", "dynamic"):
        for su in ("libero_spatial", "libero_10"):
            dyn_root = rf / su
            rf_dyn = dyn_root / "smolvla_reflexflow_d8_dyn"
            for b_key, b_lbl in [
                ("smolvla_naive", "SmolVLA Naive"),
                ("smolvla_rtc", "SmolVLA+RTC"),
                ("smolvla_vlash", "SmolVLA+VLASH"),
                ("smolvla_da_coflow", "SmolVLA+DA-CoFlow"),
                ("smolvla_a2c2", "SmolVLA+A2C2"),
                ("reflexflow_alone", "ReflexFlow-Alone"),
            ]:
                comparisons.append(
                    (
                        f"{su}_dyn_rf_vs_{b_key}",
                        f"{su} Dynamic Perturb: SmolVLA+ReflexFlow vs {b_lbl}",
                        rf_dyn,
                        dyn_root / f"{b_key}_d8_dyn",
                        "sr",
                    )
                )
            comparisons.extend(
                [
                    (
                        f"{su}_dyn_rtc_rf_vs_rtc",
                        f"{su} Dynamic Plug-and-Play: RTC+ReflexFlow vs RTC",
                        dyn_root / "smolvla_rtc_reflexflow_d8_dyn",
                        dyn_root / "smolvla_rtc_d8_dyn",
                        "sr",
                    ),
                    (
                        f"{su}_dyn_da_rf_vs_da",
                        f"{su} Dynamic Plug-and-Play: DA-CoFlow+ReflexFlow vs DA-CoFlow",
                        dyn_root / "smolvla_da_coflow_reflexflow_d8_dyn",
                        dyn_root / "smolvla_da_coflow_d8_dyn",
                        "sr",
                    ),
                ]
            )

    if suite in ("all", "pusht"):
        v4_p = root / "results/cpu_zip/v4_sota/pusht_scaled_t2/v4_full_ov_s1_mid2_h4"
        s3_f = root / "results/cpu_zip/study3_rdc_quant/rdc_compact_684B_int8"
        hub_da = root / "results/sota_v2/hub_ddim10_da_n8"
        comparisons.extend(
            [
                ("pusht_full_ov_vs_frozen", "PushT: Full-OV Mid-2 vs Frozen Stage-A", v4_p, s3_f, "sr"),
                ("pusht_full_ov_vs_hub_da", "PushT: Full-OV Mid-2 vs Hub DDIM-10+DA", v4_p, hub_da, "sr"),
            ]
        )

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
    out_target = out_path or (rf / "stats_summary.json")
    out_target.parent.mkdir(parents=True, exist_ok=True)
    out_target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="10k-permutation Holm-Bonferroni hypothesis testing for ReflexFlow.")
    parser.add_argument(
        "--suite",
        choices=("all", "libero", "libero_40", "delay", "dynamic", "pusht"),
        default="all",
    )
    parser.add_argument("--out", default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)
    return run_suite_stats(project_root(), args.suite, Path(args.out) if args.out else None)


if __name__ == "__main__":
    raise SystemExit(main())
