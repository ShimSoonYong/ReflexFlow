#!/usr/bin/env python3
"""Exact permutation tests (10k), bootstrap 95% CIs (10k), and Holm-Bonferroni FWER for scaled CoFlow-Zip SOTA."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_v2_sota_stats import _extract_episodes, apply_holm_bonferroni, permutation_and_bootstrap
from robot_intel.env_paths import configure_local_env, project_root
from robot_intel.overnight.io_utils import atomic_write_json
from robot_intel.provenance import capture_provenance


def main() -> None:
    configure_local_env()
    root = project_root()

    v4 = root / "results/cpu_zip/v4_sota"
    v2 = root / "results/cpu_zip/v2_sota"
    aloha = root / "results/cpu_zip/study4_aloha_480p"
    s5 = root / "results/cpu_zip/study5_async_hil"

    comparisons: list[tuple[str, str, Path, Path, str]] = [
        # PushT Full-OV Scaled 29M vs all major baselines
        (
            "pusht_full_ov_mid2_h4_vs_frozen_stage_a",
            "PushT Full-OV Mid-2 h=4 (0MB GPU) vs Frozen Stage-A (int8)",
            v4 / "pusht_scaled_t2/v4_full_ov_s1_mid2_h4",
            root / "results/cpu_zip/study3_rdc_quant/rdc_compact_684B_int8",
            "sr",
        ),
        (
            "pusht_full_ov_mid2_h4_vs_bare_gpu_coflow_1nfe",
            "PushT Full-OV Mid-2 h=4 (0MB GPU) vs Bare-GPU CoFlow-2R (1-NFE)",
            v4 / "pusht_scaled_t2/v4_full_ov_s1_mid2_h4",
            root / "results/sota_v2/stage1_pusht_2r/coflow_2r__eul1_DA_N8",
            "sr",
        ),
        (
            "pusht_full_ov_mid2_h4_vs_bare_gpu_coflow_mid4",
            "PushT Full-OV Mid-2 h=4 (0MB GPU) vs Bare-GPU CoFlow-2R (Mid-4)",
            v4 / "pusht_scaled_t2/v4_full_ov_s1_mid2_h4",
            root / "results/sota_v2/stage1_pusht_2r/coflow_2r__mid4_DA_N8",
            "sr",
        ),
        (
            "pusht_full_ov_mid2_h4_vs_hub_ddim10_n1",
            "PushT Full-OV Mid-2 h=4 (0MB GPU) vs Hub Diffusion DDIM-10 N=1 (263M)",
            v4 / "pusht_scaled_t2/v4_full_ov_s1_mid2_h4",
            root / "results/sota_v2/stage4_da_coflow_vs_rtc/hp_diff_ddim10_N1",
            "sr",
        ),
        (
            "pusht_full_ov_mid2_h4_vs_hub_ddim10_da",
            "PushT Full-OV Mid-2 h=4 (0MB GPU) vs Hub Diffusion DDIM-10 + DA (263M)",
            v4 / "pusht_scaled_t2/v4_full_ov_s1_mid2_h4",
            root / "results/sota_v2/stage4_da_coflow_vs_rtc/hp_diff_ddim10_DA_N8",
            "sr",
        ),
        (
            "pusht_full_ov_mid2_h4_vs_prior_repdw",
            "PushT Full-OV Mid-2 h=4 (29M) vs Prior RepDW-v2 Mid-2 (10.9M)",
            v4 / "pusht_scaled_t2/v4_full_ov_s1_mid2_h4",
            v2 / "v2_base_int8__2r_mid2_DA_N8",
            "sr",
        ),
        (
            "pusht_deltacodec_p4_vs_bare_gpu_coflow",
            "PushT Full-OV DeltaCodec-P4 (385B = 72x) vs Bare-GPU CoFlow-2R",
            v4 / "pusht_scaled_t2/v4_ov_bf16_deltacodec_p4_mid2_h4",
            root / "results/sota_v2/stage1_pusht_2r/coflow_2r__eul1_DA_N8",
            "sr",
        ),
        (
            "pusht_full_ov_1nfe_h4_vs_frozen_edge",
            "PushT Full-OV MeanFlow-EX 1-NFE (452Hz, 0MB GPU) vs Frozen CPU-Edge",
            v4 / "pusht_scaled_t2/v4_full_ov_mf_1nfe_h4",
            s5 / "coflow_zip_2r_cpu_only__clean_nominal.json",
            "sr",
        ),
        (
            "pusht_full_ov_1nfe_h4_vs_bare_gpu_coflow",
            "PushT Full-OV MeanFlow-EX 1-NFE (452Hz, 0MB GPU) vs Bare-GPU CoFlow-2R",
            v4 / "pusht_scaled_t2/v4_full_ov_mf_1nfe_h4",
            root / "results/sota_v2/stage1_pusht_2r/coflow_2r__eul1_DA_N8",
            "sr",
        ),
        (
            "pusht_ov_int8_sq_vs_frozen_stage_a",
            "PushT Full-OV NNCF INT8-SQ (0MB GPU) vs Frozen Stage-A (int8)",
            v4 / "pusht_scaled_t2/v4_ov_int8_sq_s1_mid2_h4",
            root / "results/cpu_zip/study3_rdc_quant/rdc_compact_684B_int8",
            "sr",
        ),
        # 5-Profile HIL Stress (Full-OV 0-GPU vs Frozen Stage-A Async)
        (
            "hil_clean_full_ov_vs_frozen",
            "HIL Clean (Full-OV h=4, 0MB GPU) vs Frozen Stage-A Async",
            v4 / "pusht_scaled_t2/hil_5profile/v4_full_ov_mid2_h4__clean_nominal.json",
            s5 / "coflow_zip_2r_async_pipelined__clean_nominal.json",
            "sr",
        ),
        (
            "hil_delay1_full_ov_vs_frozen",
            "HIL Delay-1 (Full-OV h=8, 0MB GPU) vs Frozen Stage-A Async",
            v4 / "pusht_scaled_t2/hil_5profile/v4_full_ov_mid2_h8__delay_1step.json",
            s5 / "coflow_zip_2r_async_pipelined__delay_1step.json",
            "sr",
        ),
        (
            "hil_delay2_full_ov_vs_frozen",
            "HIL Delay-2 (Full-OV h=8, 0MB GPU) vs Frozen Stage-A Async",
            v4 / "pusht_scaled_t2/hil_5profile/v4_full_ov_mid2_h8__delay_2step.json",
            s5 / "coflow_zip_2r_async_pipelined__delay_2step.json",
            "sr",
        ),
        (
            "hil_vis_noise_full_ov_vs_frozen",
            "HIL Vis-Noise (Full-OV h=4, 0MB GPU) vs Frozen Stage-A Async",
            v4 / "pusht_scaled_t2/hil_5profile/v4_full_ov_mid2_h4__visual_sensor_noise.json",
            s5 / "coflow_zip_2r_async_pipelined__visual_sensor_noise.json",
            "sr",
        ),
        (
            "hil_combined_full_ov_vs_frozen",
            "HIL Combined (Full-OV h=8, 0MB GPU) vs Frozen Stage-A Async",
            v4 / "pusht_scaled_t2/hil_5profile/v4_full_ov_mid2_h8__combined_hil_stress.json",
            s5 / "coflow_zip_2r_async_pipelined__combined_hil_stress.json",
            "sr",
        ),
        # Native 480x640 ALOHA Insertion
        (
            "aloha_omni_ov_bf16_vs_mse",
            "ALOHA 480p Joint OmniRepDW OV-BF16 (502Hz) vs Naive MSE AE",
            v4 / "aloha_480p_scaled/aloha_480p_v4_ov_bf16_s1_mid4_h50",
            aloha / "aloha_480p_naive_mse_ae__base_DA_N8",
            "sr",
        ),
        (
            "aloha_omni_ov_bf16_mr_vs_r18",
            "ALOHA 480p Joint OmniRepDW OV-BF16 MaxR vs Frozen ResNet-18",
            v4 / "aloha_480p_scaled/aloha_480p_v4_ov_bf16_s1_mid4_h50",
            aloha / "aloha_480p_tf_frozen_r18__base_DA_N8",
            "mr",
        ),
        (
            "aloha_prism_mf_vs_r18",
            "ALOHA 480p PRISM MeanFlow-EX 1-NFE SR vs Frozen ResNet-18",
            aloha / "aloha_480p_coflow_zip_v3__mf_1nfe_DA_N8",
            aloha / "aloha_480p_tf_frozen_r18__base_DA_N8",
            "sr",
        ),
    ]

    rows: list[dict[str, Any]] = []
    for cid, desc, pa, pb, metric in comparisons:
        if not pa.exists() or not pb.exists():
            print(f"  [SKIP missing path] {cid}: {pa.exists()} / {pb.exists()}", flush=True)
            continue
        sr_a, mr_a = _extract_episodes(pa)
        sr_b, mr_b = _extract_episodes(pb)
        a_arr = sr_a if metric == "sr" else mr_a
        b_arr = sr_b if metric == "sr" else mr_b
        scale = 100.0 if metric == "sr" else 1.0
        res = permutation_and_bootstrap(a_arr, b_arr, n_perm=10_000, n_boot=10_000, seed=42)
        rows.append(
            {
                "id": cid,
                "description": desc,
                "metric": metric,
                "n_a": int(len(a_arr)),
                "n_b": int(len(b_arr)),
                "mean_a": round(float(np.mean(a_arr)) * scale, 3),
                "mean_b": round(float(np.mean(b_arr)) * scale, 3),
                "delta": round(float(res["diff"]) * scale, 3),
                "ci95_low": round(float(res["ci95_low"]) * scale, 3),
                "ci95_high": round(float(res["ci95_high"]) * scale, 3),
                "p_raw": round(float(res["p_raw"]), 6),
            }
        )

    apply_holm_bonferroni(rows, key="p_raw")
    for r in rows:
        r["p_holm"] = round(float(r["p_holm"]), 6)
        r["sig_05"] = bool(r["p_holm"] < 0.05)

    out = {"n_comparisons": len(rows), "comparisons": rows, "provenance": capture_provenance()}
    atomic_write_json(v4 / "sota_v4_stats.json", out)
    for r in rows:
        sig = "*" if r["sig_05"] else " "
        print(
            f"  {sig} {r['description']:62s} | {r['mean_a']:6.2f} vs {r['mean_b']:6.2f} "
            f"(d={r['delta']:+6.2f} [{r['ci95_low']:+6.2f}, {r['ci95_high']:+6.2f}]) "
            f"p_raw={r['p_raw']:.4f} p_holm={r['p_holm']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
