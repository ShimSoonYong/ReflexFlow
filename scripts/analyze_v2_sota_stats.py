"""Rigorous statistical significance analysis for CoFlow-Zip v2 SOTA & OpenVINO benchmarks.

Computes:
  - Exact 10,000-iteration two-sided permutation tests on episode-level outcomes (SR & MaxR)
  - 10,000-resample bootstrap 95% confidence intervals for differences
  - Holm-Bonferroni FWER-adjusted p-values across the test family

Outputs:
  results/cpu_zip/v2_sota/sota_v2_stats.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from robot_intel.env_paths import configure_local_env, project_root
from robot_intel.provenance import capture_provenance


def _extract_episodes(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Extract binary success (0/1) and max_reward arrays across all seeds under a file or directory."""
    succ: list[float] = []
    maxr: list[float] = []

    def _consume_payload(d: dict[str, Any]) -> None:
        if "episodes" in d and isinstance(d["episodes"], list):
            for ep in d["episodes"]:
                succ.append(1.0 if ep.get("success", False) else 0.0)
                maxr.append(float(ep.get("max_reward", 0.0)))
        elif "seed_results" in d and isinstance(d["seed_results"], list):
            for sr in d["seed_results"]:
                _consume_payload(sr)
        elif "seeds" in d and isinstance(d["seeds"], list):
            for sr in d["seeds"]:
                if isinstance(sr, dict):
                    _consume_payload(sr)

    if path.is_dir():
        agg = path / "aggregate.json"
        if agg.exists():
            _consume_payload(json.loads(agg.read_text(encoding="utf-8")))
        else:
            for f in sorted(path.glob("seed_*.json")):
                _consume_payload(json.loads(f.read_text(encoding="utf-8")))
    elif path.exists():
        _consume_payload(json.loads(path.read_text(encoding="utf-8")))

    return np.asarray(succ, dtype=np.float64), np.asarray(maxr, dtype=np.float64)


def permutation_and_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_perm: int = 10_000,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Two-sided permutation test for mean(a) - mean(b) plus bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return {"error": "empty_sample", "n_a": int(na), "n_b": int(nb)}

    diff_obs = float(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    n_tot = len(pooled)

    # Vectorized permutation in chunks to keep RAM tiny
    extreme = 0
    chunk = 1000
    for done in range(0, n_perm, chunk):
        m = min(chunk, n_perm - done)
        idx = np.argsort(rng.random((m, n_tot)), axis=1)
        perm_a = pooled[idx[:, :na]].mean(axis=1)
        perm_b = pooled[idx[:, na:]].mean(axis=1)
        extreme += int(np.sum(np.abs(perm_a - perm_b) >= abs(diff_obs) - 1e-12))
    p_val = float((extreme + 1) / (n_perm + 1))

    # Bootstrap 95% CI of mean(a) - mean(b)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    for done in range(0, n_boot, chunk):
        m = min(chunk, n_boot - done)
        ia = rng.integers(0, na, size=(m, na))
        ib = rng.integers(0, nb, size=(m, nb))
        boot_diffs[done : done + m] = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])

    return {
        "n_a": int(na),
        "n_b": int(nb),
        "mean_a": round(float(a.mean()), 5),
        "mean_b": round(float(b.mean()), 5),
        "diff": round(diff_obs, 5),
        "ci95_low": round(float(ci_lo), 5),
        "ci95_high": round(float(ci_hi), 5),
        "p_raw": round(p_val, 6),
    }


def apply_holm_bonferroni(records: list[dict[str, Any]], key: str = "p_raw") -> None:
    """In-place Holm-Bonferroni FWER adjustment over valid comparisons."""
    valid_idx = [i for i, r in enumerate(records) if key in r and r[key] is not None]
    m = len(valid_idx)
    if m == 0:
        return
    ordered = sorted(valid_idx, key=lambda i: float(records[i][key]))
    running_max = 0.0
    for rank, idx in enumerate(ordered):
        adj = min(1.0, float(records[idx][key]) * (m - rank))
        running_max = max(running_max, adj)
        records[idx]["p_holm"] = round(running_max, 6)
        records[idx]["significant_005"] = bool(running_max < 0.05)


def main() -> int:
    configure_local_env()
    root = project_root()

    comparisons: list[tuple[str, str, Path, Path]] = [
        (
            "v2_2r_mid2_vs_v1_int8",
            "CoFlow-Zip v2-2R (Mid-2, DA-N8, 674B) vs CoFlow-Zip v1 (int8, Mid-4)",
            root / "results/cpu_zip/v2_sota/v2_base_int8__2r_mid2_DA_N8",
            root / "results/cpu_zip/study3_rdc_quant/rdc_compact_684B_int8",
        ),
        (
            "v2_2r_mid2_vs_v1_kd_best",
            "CoFlow-Zip v2-2R (Mid-2, DA-N8, 674B) vs CoFlow-Zip v1 KD (fp16, Mid-4)",
            root / "results/cpu_zip/v2_sota/v2_base_int8__2r_mid2_DA_N8",
            root / "results/cpu_zip/study2_pusht_ablation/pusht_coflow_zip_kd__mid4_DA_N8",
        ),
        (
            "v2_2r_mid2_vs_bare_gpu_coflow_s1_1nfe",
            "CoFlow-Zip v2-2R (Mid-2, DA-N8, 0MB GPU vision) vs Bare-GPU CoFlow 40k (1-NFE, 22.1M)",
            root / "results/cpu_zip/v2_sota/v2_base_int8__2r_mid2_DA_N8",
            root / "results/sota_v2/stage1_pusht_2r/s1_40k__eul1_N1",
        ),
        (
            "v2_2r_mid2_vs_bare_gpu_coflow_1nfe",
            "CoFlow-Zip v2-2R (Mid-2, DA-N8, 0MB GPU vision) vs Bare-GPU CoFlow-2R (1-NFE, 22.1M)",
            root / "results/cpu_zip/v2_sota/v2_base_int8__2r_mid2_DA_N8",
            root / "results/sota_v2/stage1_pusht_2r/coflow_2r__eul1_DA_N8",
        ),
        (
            "v2_2r_mid2_vs_bare_gpu_coflow_mid4",
            "CoFlow-Zip v2-2R (Mid-2, DA-N8, 0MB GPU vision) vs Bare-GPU CoFlow-2R (Mid-4, DA-N8)",
            root / "results/cpu_zip/v2_sota/v2_base_int8__2r_mid2_DA_N8",
            root / "results/sota_v2/stage1_pusht_2r/coflow_2r__mid4_DA_N8",
        ),
        (
            "v2_2r_1nfe_vs_v1_int8",
            "CoFlow-Zip v2-2R (1-NFE, N1, 348 Hz, 674B) vs CoFlow-Zip v1 (int8, Mid-4)",
            root / "results/cpu_zip/v2_sota/v2_base_int8__2r_1nfe_N1",
            root / "results/cpu_zip/study3_rdc_quant/rdc_compact_684B_int8",
        ),
        (
            "v2_2r_1nfe_vs_bare_gpu_coflow_1nfe",
            "CoFlow-Zip v2-2R (1-NFE, N1, 674B) vs Bare-GPU CoFlow-2R (1-NFE, 22.1M) parity test",
            root / "results/cpu_zip/v2_sota/v2_base_int8__2r_1nfe_N1",
            root / "results/sota_v2/stage1_pusht_2r/coflow_2r__eul1_DA_N8",
        ),
    ]

    # Add 5-profile HIL comparisons when completed
    hil_v2 = root / "results/cpu_zip/v2_sota/hil_5profile"
    hil_v1 = root / "results/cpu_zip/study5_async_hil"
    for prof in ("clean_nominal", "delay_1step", "delay_2step", "visual_sensor_noise", "combined_hil_stress"):
        p_a = hil_v2 / f"v2_2r_1nfe_DA_N8_async__{prof}.json"
        p_b = hil_v1 / f"coflow_zip_2r_async_pipelined__{prof}.json"
        if p_a.exists() and p_b.exists():
            comparisons.append(
                (
                    f"hil_{prof}_v2_vs_v1",
                    f"HIL {prof}: CoFlow-Zip v2-2R Async vs CoFlow-Zip v1 Async",
                    p_a,
                    p_b,
                )
            )

    # Add ALOHA 480p comparisons when completed
    aloha_dir = root / "results/cpu_zip/study4_aloha_480p"
    p_aloha_v2_sb = aloha_dir / "aloha_480p_coflow_zip_v2__stageB_DA_N8"
    p_aloha_v2_jt = aloha_dir / "aloha_480p_coflow_zip_v2__joint_DA_N8"
    p_aloha_r18 = aloha_dir / "aloha_480p_tf_frozen_r18__base_DA_N8"
    p_aloha_mse = aloha_dir / "aloha_480p_naive_mse_ae__base_DA_N8"
    if p_aloha_v2_sb.exists() and p_aloha_r18.exists():
        comparisons.append(
            (
                "aloha_480p_v2_stageB_vs_frozen_r18",
                "ALOHA 480p: CoFlow-Zip v2 Stage-B (RepDW+KD, 686x) vs Training-Free Frozen ResNet-18",
                p_aloha_v2_sb,
                p_aloha_r18,
            )
        )
    if p_aloha_v2_sb.exists() and p_aloha_mse.exists():
        comparisons.append(
            (
                "aloha_480p_v2_stageB_vs_naive_mse",
                "ALOHA 480p: CoFlow-Zip v2 Stage-B (RepDW+KD, 686x) vs Naive MSE Autoencoder",
                p_aloha_v2_sb,
                p_aloha_mse,
            )
        )
    if p_aloha_v2_jt.exists() and p_aloha_r18.exists():
        comparisons.append(
            (
                "aloha_480p_v2_joint_vs_frozen_r18",
                "ALOHA 480p: CoFlow-Zip v2 Joint vs Training-Free Frozen ResNet-18",
                p_aloha_v2_jt,
                p_aloha_r18,
            )
        )

    sr_tests: list[dict[str, Any]] = []
    mr_tests: list[dict[str, Any]] = []
    for cid, desc, path_a, path_b in comparisons:
        sa, ma = _extract_episodes(path_a)
        sb, mb = _extract_episodes(path_b)
        if len(sa) == 0 or len(sb) == 0:
            continue
        sr_res = {"id": cid, "description": desc, **permutation_and_bootstrap(sa, sb)}
        mr_res = {"id": cid, "description": desc, **permutation_and_bootstrap(ma, mb)}
        sr_tests.append(sr_res)
        mr_tests.append(mr_res)

    apply_holm_bonferroni(sr_tests, "p_raw")
    apply_holm_bonferroni(mr_tests, "p_raw")

    out = {
        "n_permutations": 10_000,
        "n_bootstrap": 10_000,
        "success_rate_tests": sr_tests,
        "max_reward_tests": mr_tests,
        "provenance": capture_provenance(root=root),
    }
    out_path = root / "results/cpu_zip/v2_sota/sota_v2_stats.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {len(sr_tests)} statistical comparisons to {out_path}")
    for r in sr_tests:
        print(
            f"  [SR] {r['id']}: {r['mean_a']*100:.1f}% vs {r['mean_b']*100:.1f}% "
            f"(diff={r['diff']*100:+.1f}pp, 95%CI=[{r['ci95_low']*100:+.1f}, {r['ci95_high']*100:+.1f}], "
            f"p_raw={r['p_raw']:.4g}, p_holm={r.get('p_holm', 1.0):.4g})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
