"""Rigorous statistical significance analysis for CoFlow-Zip v3 SOTA, DeltaCodec, MeanFlow-EX, and OpenVINO 2026.

Computes exact 10,000-iteration two-sided episode-level permutation tests, 10,000-resample
bootstrap 95% confidence intervals, and Holm-Bonferroni FWER-adjusted p-values.

Outputs:
  results/cpu_zip/v3_sota/sota_v3_stats.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from analyze_v2_sota_stats import (
    _extract_episodes,
    apply_holm_bonferroni,
    permutation_and_bootstrap,
)
from robot_intel.env_paths import configure_local_env, project_root
from robot_intel.provenance import capture_provenance


def main() -> int:
    configure_local_env()
    root = project_root()

    v3 = root / "results/cpu_zip/v3_sota"
    v2 = root / "results/cpu_zip/v2_sota"
    aloha = root / "results/cpu_zip/study4_aloha_480p"

    comparisons: list[tuple[str, str, Path, Path]] = [
        (
            "v3_deltacodec_1nfe_vs_v1_int8",
            "CoFlow-Zip v3-MF-EX DeltaCodec-P4 (1-NFE, 383B = 72x, 435Hz) vs CoFlow-Zip v1 (int8, 684B)",
            v3 / "mf_ex_sota/v3_mf_ex_1nfe_deltacodec_p4",
            root / "results/cpu_zip/study3_rdc_quant/rdc_compact_684B_int8",
        ),
        (
            "v3_deltacodec_1nfe_vs_bare_gpu_coflow_1nfe",
            "CoFlow-Zip v3-MF-EX DeltaCodec-P4 (1-NFE, 383B, 0MB GPU vision) vs Bare-GPU CoFlow-2R (1-NFE, 22.1M)",
            v3 / "mf_ex_sota/v3_mf_ex_1nfe_deltacodec_p4",
            root / "results/sota_v2/stage1_pusht_2r/coflow_2r__eul1_DA_N8",
        ),
        (
            "v3_deltacodec_mid2_vs_v1_int8",
            "CoFlow-Zip DeltaCodec-P4 (Mid-2, 383B = 72x, OV-INT8-SQ) vs CoFlow-Zip v1 (int8, 684B)",
            v3 / "ov_qat_and_delta/v2_deltacodec_gop8_p4_mid2",
            root / "results/cpu_zip/study3_rdc_quant/rdc_compact_684B_int8",
        ),
        (
            "v3_deltacodec_mid2_vs_bare_gpu_mid4",
            "CoFlow-Zip DeltaCodec-P4 (Mid-2, 383B, 55.5MB VRAM) vs Bare-GPU CoFlow-2R (Mid-4, DA-N8)",
            v3 / "ov_qat_and_delta/v2_deltacodec_gop8_p4_mid2",
            root / "results/sota_v2/stage1_pusht_2r/coflow_2r__mid4_DA_N8",
        ),
        (
            "v3_full_ov_cpu_edge_vs_v1_cpu_edge",
            "Full-Stack OpenVINO 0-GPU CPU-Edge (1,319Hz, p95=4.4ms) vs CoFlow-Zip v1 CPU-Edge",
            v3 / "ov_qat_and_delta/v2_full_ov_cpu_edge_1nfe",
            root / "results/cpu_zip/study5_async_hil/coflow_zip_2r_cpu_only__clean_nominal.json",
        ),
        (
            "prism_v3_mf_ex_vs_mf_fd_1nfe",
            "Controlled Ablation (PRISM-v3): MeanFlow-EX (FP32 exact) vs MeanFlow-FD (bf16) at 1-NFE",
            v3 / "mf_ex_sota/prism_v3_mf_ex_1nfe_N1_ov_bf16",
            v3 / "v3_mf_1nfe_N1_ov_fp32",
        ),
        (
            "prism_v3_mf_ex_vs_2r_mid2",
            "Controlled Ablation (PRISM-v3): MeanFlow-EX vs Real-Anchored 2R at Mid-2 DA-N8",
            v3 / "mf_ex_sota/prism_v3_mf_ex_mid2_DA_N8_ov_bf16",
            v3 / "v3_2r_mid2_DA_N8_ov_fp32",
        ),
        (
            "hil_v3_mf_ex_vis_noise_vs_v1",
            "HIL Visual Sensor Noise: CoFlow-Zip v3-MF-EX (OV-BF16, 388Hz) vs CoFlow-Zip v1",
            v3 / "mf_ex_sota/hil_5profile_mf_ex/v3_mf_ex_1nfe_DA_N8_ov_bf16__visual_sensor_noise.json",
            root / "results/cpu_zip/study5_async_hil/coflow_zip_2r_async_pipelined__visual_sensor_noise.json",
        ),
        (
            "hil_v3_mf_ex_combined_vs_v1",
            "HIL Combined Stress: CoFlow-Zip v3-MF-EX (OV-BF16, 388Hz) vs CoFlow-Zip v1",
            v3 / "mf_ex_sota/hil_5profile_mf_ex/v3_mf_ex_1nfe_DA_N8_ov_bf16__combined_hil_stress.json",
            root / "results/cpu_zip/study5_async_hil/coflow_zip_2r_async_pipelined__combined_hil_stress.json",
        ),
        (
            "hil_v3_full_ov_edge_vis_noise_vs_v1_edge",
            "HIL Visual Noise 0-GPU Edge: Full-OV Edge (1,343Hz, p95=4.3ms) vs v1 CPU-Edge",
            v3 / "mf_ex_sota/hil_5profile_mf_ex/v3_mf_ex_full_ov_cpu_edge__visual_sensor_noise.json",
            root / "results/cpu_zip/study5_async_hil/coflow_zip_2r_cpu_only__visual_sensor_noise.json",
        ),
    ]

    # Add ALOHA 480p v3 comparisons when completed
    for arm_tag, desc_tag in [
        ("aloha_480p_coflow_zip_v3__stageB_DA_N8", "PRISM-v3 Stage-B (480p)"),
        ("aloha_480p_coflow_zip_v3__mf_1nfe_DA_N8", "PRISM-v3 MeanFlow-EX 1-NFE (480p)"),
        ("aloha_480p_coflow_zip_v3__stageB_deltacodec_p4", "PRISM-v3 DeltaCodec-P4 (480p, 2,400x)"),
    ]:
        pa = aloha / arm_tag
        pb_mse = aloha / "aloha_480p_naive_mse_ae__base_DA_N8"
        pb_r18 = aloha / "aloha_480p_tf_frozen_r18__base_DA_N8"
        if pa.exists() and pb_mse.exists():
            comparisons.append((f"{arm_tag}__vs_mse", f"ALOHA 480p: {desc_tag} vs Naive MSE AE", pa, pb_mse))
        if pa.exists() and pb_r18.exists():
            comparisons.append((f"{arm_tag}__vs_r18", f"ALOHA 480p: {desc_tag} vs Frozen ResNet-18", pa, pb_r18))

    # Keep v2 champion vs v1 for reference check
    if (v2 / "v2_base_int8__2r_mid2_DA_N8").exists():
        comparisons.append(
            (
                "v2_2r_mid2_vs_v1_int8_ref",
                "Reference: CoFlow-Zip v2-2R Mid-2 (674B) vs CoFlow-Zip v1 (int8)",
                v2 / "v2_base_int8__2r_mid2_DA_N8",
                root / "results/cpu_zip/study3_rdc_quant/rdc_compact_684B_int8",
            )
        )

    sr_tests: list[dict[str, Any]] = []
    mr_tests: list[dict[str, Any]] = []
    for cid, desc, path_a, path_b in comparisons:
        sa, ma = _extract_episodes(path_a)
        sb, mb = _extract_episodes(path_b)
        if len(sa) == 0 or len(sb) == 0:
            continue
        sr_tests.append({"id": cid, "description": desc, **permutation_and_bootstrap(sa, sb)})
        mr_tests.append({"id": cid, "description": desc, **permutation_and_bootstrap(ma, mb)})

    apply_holm_bonferroni(sr_tests, "p_raw")
    apply_holm_bonferroni(mr_tests, "p_raw")

    out = {
        "n_permutations": 10_000,
        "n_bootstrap": 10_000,
        "success_rate_tests": sr_tests,
        "max_reward_tests": mr_tests,
        "provenance": capture_provenance(root=root),
    }
    out_path = v3 / "sota_v3_stats.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {len(sr_tests)} v3 statistical comparisons to {out_path}")
    for r in sr_tests:
        print(
            f"  [SR] {r['id']}: {r['mean_a']*100:.1f}% vs {r['mean_b']*100:.1f}% "
            f"(diff={r['diff']*100:+.1f}pp, 95%CI=[{r['ci95_low']*100:+.1f}, {r['ci95_high']*100:+.1f}], "
            f"p_raw={r['p_raw']:.4g}, p_holm={r.get('p_holm', 1.0):.4g})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
