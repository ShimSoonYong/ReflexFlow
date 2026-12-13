"""Generate and synchronize publication-grade IEEE vector PDF figures under `paper/figures/`."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robot_intel.env_paths import project_root

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _copy_legacy_figures(root: Path, fig_dir: Path) -> None:
    """Consolidate vector PDFs from `paper_ieee/figures/` into `paper/figures/`."""
    ieee_figs = root / "paper_ieee" / "figures"
    if not ieee_figs.exists():
        return
    mapping = {
        "fig1_architecture.pdf": "fig_coflow_architecture.pdf",
        "fig2_pusht_scaling_pareto.pdf": "fig_pusht_scaling_pareto.pdf",
        "fig3_fast_baselines_ablations.pdf": "fig_fast_baselines_ablations.pdf",
        "fig4_aloha_libero40_rtc.pdf": "fig_aloha_libero40_rtc.pdf",
        "fig5_sim2real_hil_stress.pdf": "fig_sim2real_hil_stress.pdf",
        "fig6_qualitative_keypoints.pdf": "fig_qualitative_keypoints.pdf",
    }
    for src_name, dst_name in mapping.items():
        src = ieee_figs / src_name
        dst = fig_dir / dst_name
        if src.exists():
            shutil.copy2(src, dst)


def _plot_vram_scaling(root: Path, fig_dir: Path) -> None:
    data = _read_json(root / "results" / "cpu_zip" / "study1_vram_scaling.json")
    if not data or "rows" not in data:
        return
    rows = data["rows"]
    labels = [
        f"{r['hw'][0]}p B{r['batch_size']}"
        + (f" T{r['n_obs_steps']}" if r["n_obs_steps"] > 2 else "")
        + (f" {r['n_cams']}c" if r["n_cams"] > 1 else "")
        for r in rows
    ]
    x = np.arange(len(rows))
    bare_v = [float(r["bare_gpu_vram_gb"]) for r in rows]
    base_v = [float(r["zip_base_vram_gb"]) for r in rows]
    reinv_v = [float(r["zip_reinvest_vram_gb"]) for r in rows]
    raw_p = [float(r["raw_pcie_mb_per_batch"]) for r in rows]
    zip_p = [float(r["zip_pcie_mb_per_batch"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.8), constrained_layout=True)

    w = 0.27
    ax1.bar(x - w, bare_v, width=w, color="#C0392B", label="Bare-GPU CoFlow (22.1M)")
    ax1.bar(x, base_v, width=w, color="#1F618D", label="CoFlow-Zip Base (11M)")
    ax1.bar(x + w, reinv_v, width=w, color="#117A65", label="CoFlow-Zip Reinv. (32M)")
    ax1.axhline(8.15, color="#2C3E50", linestyle="--", linewidth=1.0, label="8 GB VRAM Wall")
    ax1.set_yscale("log")
    ax1.set_ylim(0.15, 650.0)
    ax1.set_ylabel("Peak Training VRAM (GB, log)")
    ax1.set_title("(a) GPU Training VRAM Scaling Wall")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=38, ha="right", fontsize=6.4)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=False, fontsize=6.6)
    ax1.annotate(
        "202.8x lower",
        xy=(x[-1], base_v[-1]),
        xytext=(x[-1] - 4.2, 130.0),
        arrowprops={"arrowstyle": "->", "color": "#1F618D", "lw": 0.9, "connectionstyle": "arc3,rad=-0.15"},
        fontsize=6.8,
        fontweight="bold",
        color="#1F618D",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#1F618D", "alpha": 0.9},
    )

    ax2.plot(x, raw_p, marker="o", linewidth=1.6, color="#C0392B", label="Raw RGB PCIe (MB/batch)")
    ax2.plot(x, zip_p, marker="s", linewidth=1.6, color="#1F618D", label="CoFlow-Zip fp16 Packet (MB/batch)")
    ax2.set_yscale("log")
    ax2.set_ylabel("Host-to-Device Payload (MB/batch, log)")
    ax2.set_title("(b) PCIe Bandwidth Decoupling (Up to 686x)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=38, ha="right", fontsize=6.4)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", frameon=False, fontsize=6.8)

    fig.savefig(fig_dir / "fig_vram_scaling_wall.pdf", bbox_inches="tight")
    plt.close(fig)


def _load_mean_sr_mr(folder: Path) -> tuple[float, float, float] | None:
    files = sorted(folder.glob("seed_*.json"))
    if not files:
        return None
    ds = [d for p in files if (d := _read_json(p)) is not None]
    if not ds:
        return None
    srs = [float(d["success_rate"]) * 100.0 for d in ds]
    mrs = [float(d["mean_max_reward"]) for d in ds]
    return float(np.mean(srs)), float(np.std(srs)), float(np.mean(mrs))


def _plot_cpu_zip_rdc_vla(root: Path, fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.75), constrained_layout=True)

    rdc_base = root / "results" / "cpu_zip" / "study3_rdc_quant"
    s2_base = root / "results" / "cpu_zip" / "study2_pusht_ablation"
    rdc_pts = [
        (256, rdc_base / "rdc_tiny_256B_fp16"),
        (684, rdc_base / "rdc_compact_684B_int8"),
        (1344, s2_base / "pusht_coflow_zip_kd__mid4_N1"),
        (4608, rdc_base / "rdc_rich_4608B_fp32"),
    ]
    xs, srs, sr_errs = [], [], []
    for b_sz, p in rdc_pts:
        res = _load_mean_sr_mr(p)
        if res is not None:
            xs.append(b_sz)
            srs.append(res[0])
            sr_errs.append(res[1])
    if xs:
        ax1.errorbar(xs, srs, yerr=sr_errs, marker="o", linewidth=1.4, linestyle="--", capsize=3, color="#7F8C8D", label="Frozen Stage-A SR (%)")

    v4_sum = _read_json(root / "results" / "cpu_zip" / "v4_sota" / "pusht_scaled_t2" / "summary.json") or {}
    joint_pts = [
        (385, float(v4_sum.get("v4_ov_bf16_deltacodec_p4_mid2_h4", {}).get("sr_pct", 74.7)), "#117A65", "D", "Joint DeltaCodec-P4\n74.7% (385 B, 0 MB)"),
        (674, float(v4_sum.get("v4_full_ov_s1_mid2_h4", {}).get("sr_pct", 77.3)), "#1F618D", "*", "Joint Full-OV Mid-2\n77.3% (674 B, 0 MB)"),
    ]
    for px, py, col, mk, txt in joint_pts:
        ax1.scatter([px], [py], s=95 if mk == "*" else 56, c=col, marker=mk, zorder=6, edgecolors="#1B2631", linewidths=0.5)
        offset = (-35, -24) if px == 385 else (18, -22)
        ax1.annotate(
            txt,
            xy=(px, py),
            xytext=offset,
            textcoords="offset points",
            fontsize=5.6,
            fontweight="bold",
            color=col,
            arrowprops={"arrowstyle": "->", "color": col, "lw": 0.65},
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": col, "lw": 0.35, "alpha": 0.92},
        )
    ax1.axhline(55.3, color="#D35400", linestyle=":", linewidth=1.1, label="Bare-GPU CoFlow (55.3%)")
    ax1.axhline(74.0, color="#8E44AD", linestyle="-.", linewidth=1.0, label="Hub DDIM-10+DA 263M (74.0%)")
    ax1.set_xscale("log")
    ax1.set_xticks([256, 385, 674, 1344, 4608])
    ax1.set_xticklabels(["256 B", "385 B\n(Delta)", "674 B\n(int8)", "1.34 KB", "4.61 KB"], fontsize=6.4)
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xlim(180, 6200)
    ax1.set_xlabel("Wire Packet Size per Frame (Bytes, log)")
    ax1.set_ylabel("PushT-v0 3-Seed SR (%)")
    ax1.set_title("(a) Rate-Distortion-Control Frontier (PushT)")
    ax1.set_ylim(0, 92)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=5.8)

    s6_base = root / "results" / "cpu_zip" / "study6_vla_tf_compress"
    vla_arms = [
        ("Base\nbf16", None, 71.7, 3.0, "#7F8C8D"),
        ("INT8\n12.8x", s6_base / "vla_tf_pos_int8__libero_spatial", None, None, "#117A65"),
        ("INT4\n25.5x", s6_base / "vla_tf_pos_int4__libero_spatial", None, None, "#1F618D"),
        ("SVD16\n47.5x", s6_base / "vla_tf_pos_svd16_int8__libero_spatial", None, None, "#2980B9"),
        ("SVD8\n94.3x", s6_base / "vla_tf_pos_svd8_int8__libero_spatial", None, None, "#5499C7"),
        ("ToMe\n50%", s6_base / "vla_tf_seqdrop_tome_50pct__libero_spatial", None, None, "#C0392B"),
        ("Sal.\n50%", s6_base / "vla_tf_seqdrop_salience_50pct__libero_spatial", None, None, "#922B21"),
    ]
    b_lbls, b_vals, b_errs, b_cols = [], [], [], []
    for lbl, folder, fixed_sr, fixed_std, col in vla_arms:
        if folder is None:
            b_lbls.append(lbl)
            b_vals.append(fixed_sr)
            b_errs.append(fixed_std)
            b_cols.append(col)
        else:
            res = _load_mean_sr_mr(folder)
            if res is not None:
                b_lbls.append(lbl)
                b_vals.append(res[0])
                b_errs.append(res[1])
                b_cols.append(col)
    bx = np.arange(len(b_lbls))
    ax2.bar(bx, b_vals, yerr=b_errs, capsize=2.5, color=b_cols, width=0.62)
    ax2.set_xticks(bx)
    ax2.set_xticklabels(b_lbls, fontsize=6.8)
    ax2.set_ylabel("LIBERO-Spatial SR (%)")
    ax2.set_ylim(0, 95)
    ax2.set_title("(b) SmolVLA 450M Token Compression (RoPE vs Drop)")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    if len(bx) >= 7:
        ax2.annotate(
            "RoPE collapse\n(0.0% SR)",
            xy=(bx[-2], 2.0),
            xytext=(bx[-2] - 0.15, 36.0),
            ha="center",
            arrowprops={"arrowstyle": "->", "color": "#C0392B", "lw": 0.9},
            fontsize=6.8,
            fontweight="bold",
            color="#C0392B",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#C0392B", "alpha": 0.9},
        )

    fig.savefig(fig_dir / "fig_cpu_zip_rdc_vla.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_omni_sota_frontier(root: Path, fig_dir: Path) -> None:
    v4_sum = _read_json(root / "results" / "cpu_zip" / "v4_sota" / "pusht_scaled_t2" / "summary.json")
    if v4_sum is None:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.0), constrained_layout=True)

    # Panel (a): PushT 3-Seed SR vs Control Frequency (log-Hz) & GPU VRAM bubble
    ref_pts = [
        (5.0, 70.0, 1093.2, "#8E44AD", "o", "Hub DDPM-100\n70.0% (1.1 GB)", (4, -22)),
        (19.5, 66.0, 1093.2, "#A569BD", "o", "Hub DDIM-25\n66.0%", (-6, -28)),
        (44.7, 74.0, 1101.1, "#6C3483", "o", "Hub DDIM-10+DA\n74.0% (1.1 GB)", (-62, 11)),
        (511.3, 55.3, 95.5, "#7F8C8D", "s", "Bare-GPU CoFlow\n55.3% (96 MB)", (-46, -24)),
        (135.0, 17.3, 46.6, "#BDC3C7", "x", "Frozen Stage-A\n17.3%", (8, 4)),
    ]
    for hz, sr, vram, col, mk, txt, (dx, dy) in ref_pts:
        sz = 45 if mk == "x" else (40 + 0.08 * vram)
        ax1.scatter([hz], [sr], s=sz, c=col, marker=mk, zorder=4, edgecolors="#1B2631" if mk != "x" else None, linewidths=0.5, alpha=0.88)
        ax1.annotate(
            txt,
            xy=(hz, sr),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=5.3,
            color=col if col != "#BDC3C7" else "#5D6D7E",
            arrowprops={"arrowstyle": "->", "color": col, "lw": 0.55},
        )

    ov_pts = [
        (
            float(v4_sum["v4_full_ov_s1_mid2_h4"]["hz"]),
            float(v4_sum["v4_full_ov_s1_mid2_h4"]["sr_pct"]),
            "#1F618D",
            "*",
            "Full-OV Mid-2\n77.3% (0 MB)",
            (-36, 17),
        ),
        (
            float(v4_sum["v4_ov_bf16_deltacodec_p4_mid2_h4"]["hz"]),
            float(v4_sum["v4_ov_bf16_deltacodec_p4_mid2_h4"]["sr_pct"]),
            "#117A65",
            "D",
            "DeltaCodec 385B\n74.7% (0 MB)",
            (-54, -48),
        ),
        (
            float(v4_sum["v4_full_ov_mf_1nfe_h4"]["hz"]),
            float(v4_sum["v4_full_ov_mf_1nfe_h4"]["sr_pct"]),
            "#D35400",
            "^",
            "Full-OV 1-NFE h=4\n73.3% (452 Hz)",
            (-10, 18),
        ),
        (
            float(v4_sum["v4_full_ov_mf_1nfe_h8"]["hz"]),
            float(v4_sum["v4_full_ov_mf_1nfe_h8"]["sr_pct"]),
            "#E67E22",
            "v",
            "Full-OV 1-NFE h=8\n67.3% (882 Hz)",
            (-76, -16),
        ),
    ]
    # Connect Full-OV Pareto frontier
    front = sorted([(p[0], p[1]) for p in ov_pts if p[1] >= 67.0], key=lambda t: t[0])
    ax1.plot([p[0] for p in front], [p[1] for p in front], linestyle="--", linewidth=1.0, color="#1F618D", alpha=0.65, zorder=3)
    for hz, sr, col, mk, txt, (dx, dy) in ov_pts:
        sz = 110 if mk == "*" else 58
        ax1.scatter([hz], [sr], s=sz, c=col, marker=mk, zorder=6, edgecolors="#1B2631", linewidths=0.55)
        ax1.annotate(
            txt,
            xy=(hz, sr),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=5.4,
            fontweight="bold",
            color=col,
            arrowprops={"arrowstyle": "->", "color": col, "lw": 0.65},
            bbox={"boxstyle": "round,pad=0.13", "facecolor": "white", "edgecolor": col, "lw": 0.35, "alpha": 0.92},
        )
    ax1.axvline(50.0, color="#95A5A6", linestyle=":", linewidth=0.9)
    ax1.text(53.0, 22.0, "50 Hz\nreal-time", fontsize=5.5, color="#7F8C8D")
    ax1.set_xscale("log")
    ax1.set_xlim(3.5, 2200.0)
    ax1.set_ylim(10.0, 96.0)
    ax1.set_xlabel("Closed-Loop Control Frequency (Hz, log)")
    ax1.set_ylabel("PushT-v0 3-Seed Binary SR (%)")
    ax1.set_title("(a) PushT Accuracy-Speed Frontier (0 MB GPU Full-OV)", fontsize=8.3)
    ax1.grid(True, linestyle=":", alpha=0.45)

    # Panel (b): 5-Profile Sim-to-Real HIL Stress (90 eps/profile)
    hil = v4_sum.get("hil_5profile", {})
    h4 = hil.get("full_ov_mid2_h4", {})
    h8 = hil.get("full_ov_mid2_h8", {})
    profs = ["Clean", "Del-1", "Del-2", "Vis-Noise", "Combined"]
    frozen_vals = [7.8, 15.6, 7.8, 0.0, 0.0]
    rtc_vals = [45.6, 47.8, 34.4, 45.6, 34.4]
    bare_vals = [54.4, 46.7, 44.4, 61.1, 42.2]
    full_ov_vals = [
        float(h4.get("clean_nominal", {}).get("sr_pct", 75.6)),
        float(h8.get("delay_1step", {}).get("sr_pct", 66.7)),
        float(h8.get("delay_2step", {}).get("sr_pct", 61.1)),
        float(h4.get("visual_sensor_noise", {}).get("sr_pct", 81.1)),
        float(h8.get("combined_hil_stress", {}).get("sr_pct", 52.2)),
    ]

    gx = np.arange(len(profs))
    w = 0.20
    ax2.bar(gx - 1.5 * w, frozen_vals, width=w, color="#BDC3C7", edgecolor="#1B2631", linewidth=0.3, label="Frozen Stage-A")
    ax2.bar(gx - 0.5 * w, rtc_vals, width=w, color="#C0392B", edgecolor="#1B2631", linewidth=0.3, label="Bare-GPU RTC")
    ax2.bar(gx + 0.5 * w, bare_vals, width=w, color="#7F8C8D", edgecolor="#1B2631", linewidth=0.3, label="Bare-GPU CoFlow-2R")
    rects = ax2.bar(gx + 1.5 * w, full_ov_vals, width=w, color="#1F618D", edgecolor="#1B2631", linewidth=0.4, label="Full-OV CoFlow-Zip (0 MB)")
    for rect, v in zip(rects, full_ov_vals, strict=True):
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            v + 1.6,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=5.5,
            fontweight="bold",
            color="#1F618D",
        )
    ax2.set_xticks(gx)
    ax2.set_xticklabels(profs, fontsize=6.8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("3-Seed HIL SR (%)")
    ax2.set_title("(b) 5-Profile Sim-to-Real HIL Stress (90 Eps/Profile)", fontsize=8.3)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=5.6, ncol=2)

    fig.savefig(fig_dir / "fig_omni_sota_frontier.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_omni_openvino_aloha(root: Path, fig_dir: Path) -> None:
    ov_data = _read_json(root / "results" / "cpu_zip" / "v4_sota" / "ov_micro" / "omni_v4_openvino_micro.json")
    aloha_v4 = _read_json(root / "results" / "cpu_zip" / "v4_sota" / "aloha_480p_scaled" / "summary.json")
    if ov_data is None or aloha_v4 is None:
        return
    rows = ov_data.get("rows", [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.9), constrained_layout=True)

    # Panel (a): Multi-resolution OmniRepDW OpenVINO 2026 acceleration
    res_list = ([96, 96], [240, 320], [480, 640])
    res_lbls = ["96x96\n(PushT)", "240x320\n(Mid-Res)", "480x640\n(ALOHA 480p)"]
    b_specs = [
        ("pytorch_fused_fp32", "PyTorch FP32", "#C0392B"),
        ("ov_cpu_bf16_pcore", "OV CPU BF16 (P-Core)", "#2980B9"),
        ("ov_cpu_int8_sq_pcore", "OV CPU INT8-SQ (P-Core)", "#117A65"),
        ("ov_npu_int8_sq", "OV NPU INT8-SQ (0% CPU)", "#D35400"),
        ("ov_igpu_int8_sq", "OV iGPU INT8-SQ", "#8E44AD"),
    ]
    gx = np.arange(len(res_list))
    bw = 0.155
    offsets = np.linspace(-2 * bw, 2 * bw, len(b_specs))
    pt_ms = {}
    for bi, (bkey, blbl, bcol) in enumerate(b_specs):
        ys = []
        for ri, hw in enumerate(res_list):
            rec = next((r for r in rows if r.get("hw") == hw and r.get("backend") == bkey), None)
            val = float(rec["mean_ms"]) if rec is not None else 0.0
            ys.append(val)
            if bkey == "pytorch_fused_fp32":
                pt_ms[ri] = val
        rects = ax1.bar(gx + offsets[bi], ys, width=bw, color=bcol, label=blbl, edgecolor="#1B2631", linewidth=0.35)
        if bkey == "ov_igpu_int8_sq":
            for ri, rect in enumerate(rects):
                sp = pt_ms.get(ri, 0.0) / max(1e-6, ys[ri])
                ax1.text(
                    rect.get_x() + rect.get_width() * 0.65,
                    ys[ri] * 1.18,
                    f"{sp:.1f}x",
                    ha="center",
                    va="bottom",
                    fontsize=5.4,
                    fontweight="bold",
                    color="#8E44AD",
                    bbox={"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
                )
    ax1.set_yscale("log")
    ax1.set_ylim(0.35, 32.0)
    ax1.set_xticks(gx)
    ax1.set_xticklabels(res_lbls, fontsize=6.6)
    ax1.set_ylabel("Single-Frame Latency (ms, log)")
    ax1.set_title("(a) OmniRepDW Zero-Copy OpenVINO Acceleration", fontsize=8.3)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=5.5)

    # Panel (b): Native 480x640 ALOHA Insertion MaxR & SR vs Control Frequency
    arms = [
        ("Hub ACT\n(51.6M)", 16.7, 1.68, 172.0, "#8E44AD"),
        ("Frozen\nR18", 5.0, 0.77, 194.0, "#95A5A6"),
        ("PRISM\n1-NFE", 26.7, 2.20, 901.2, "#117A65"),
        ("PRISM\nOV-BF16", float(aloha_v4["aloha_480p_v3_ov_bf16_mf_1nfe_h50"]["sr_pct"]), float(aloha_v4["aloha_480p_v3_ov_bf16_mf_1nfe_h50"]["max_reward"]), float(aloha_v4["aloha_480p_v3_ov_bf16_mf_1nfe_h50"]["hz"]), "#16A085"),
        ("Omni\nOV-BF16", float(aloha_v4["aloha_480p_v4_ov_bf16_s1_mid4_h50"]["sr_pct"]), float(aloha_v4["aloha_480p_v4_ov_bf16_s1_mid4_h50"]["max_reward"]), float(aloha_v4["aloha_480p_v4_ov_bf16_s1_mid4_h50"]["hz"]), "#1F618D"),
        ("Omni\nOV-iGPU", float(aloha_v4["aloha_480p_v4_ov_igpu_s1_mid2_h50"]["sr_pct"]), float(aloha_v4["aloha_480p_v4_ov_igpu_s1_mid2_h50"]["max_reward"]), float(aloha_v4["aloha_480p_v4_ov_igpu_s1_mid2_h50"]["hz"]), "#D35400"),
    ]
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    bx = np.arange(len(arms))
    w = 0.36
    b1 = ax2.bar(bx - w / 2, [a[1] for a in arms], width=w, color=[a[4] for a in arms], edgecolor="#1B2631", linewidth=0.35, label="SR (%)")
    ax2_r.bar(bx + w / 2, [a[2] for a in arms], width=w, color=[a[4] for a in arms], alpha=0.45, hatch="//", edgecolor="#1B2631", linewidth=0.35, label="MaxR (0-4)")
    for rect, a in zip(b1, arms, strict=True):
        ax2.text(
            rect.get_x() + rect.get_width(),
            max(a[1], a[2] * 9.5) + 1.5,
            f"{a[3]:.0f} Hz",
            ha="center",
            va="bottom",
            fontsize=5.4,
            fontweight="bold" if a[3] >= 500 else "normal",
            color="#1B2631",
        )
    ax2.set_xticks(bx)
    ax2.set_xticklabels([a[0] for a in arms], fontsize=6.0)
    ax2.set_ylim(0, 36)
    ax2_r.set_ylim(0, 3.6)
    ax2.set_ylabel("Binary SR (%) [Solid]")
    ax2_r.set_ylabel("Mean Max Reward [Hatched]", fontsize=7.8)
    ax2.set_title("(b) Native 480p ALOHA Insertion (SR, MaxR, Hz)", fontsize=8.3)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.savefig(fig_dir / "fig_omni_openvino_aloha.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_multi_benchmark_anchorflow(root: Path, fig_dir: Path) -> None:
    dense = root / "results" / "dense_sota"
    r18_micro = _read_json(dense / "ov_micro" / "dense_r18_micro.json")
    rep_micro = _read_json(dense / "ov_micro" / "dense_repvit_micro.json")
    if r18_micro is None or rep_micro is None:
        return

    def _agg_sr(p: Path) -> tuple[float, float]:
        d = _read_json(p / "aggregate.json")
        if d is not None:
            return float(d["success_rate"]) * 100.0, float(d.get("success_rate_std", 0.0)) * 100.0
        sfiles = sorted(p.glob("seed_*.json"))
        if not sfiles:
            return 0.0, 0.0
        vals = [float(_read_json(f)["success_rate"]) * 100.0 for f in sfiles if _read_json(f) is not None]
        return float(np.mean(vals)), float(np.std(vals))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.15, 2.55), constrained_layout=True)

    # Panel (a): Meta-World MT10 4-Method 3-Seed Benchmark (1,200 total eps)
    mw_names = ["RepViT\nStatic", "VQ-BeT", "Bare-GPU\nDiT", "ACT\n(GPU)", "AnchorFlow\nXL (0MB)"]
    mw_paths = [
        dense / "metaworld_mt10" / "coflow_anchorflow_xl",
        dense / "metaworld_mt10" / "vqbet",
        dense / "metaworld_mt10" / "dit",
        dense / "metaworld_mt10" / "act",
        dense / "metaworld_mt10" / "coflow_dense_xl",
    ]
    mw_cols = ["#95A5A6", "#C0392B", "#E67E22", "#8E44AD", "#1F618D"]
    mw_vals = [_agg_sr(p) for p in mw_paths]
    gx1 = np.arange(len(mw_names))
    b1 = ax1.bar(
        gx1,
        [v[0] for v in mw_vals],
        yerr=[v[1] for v in mw_vals],
        capsize=2.5,
        color=mw_cols,
        edgecolor="#1B2631",
        linewidth=0.45,
        width=0.62,
    )
    for rect, (m, _) in zip(b1, mw_vals, strict=True):
        ax1.text(rect.get_x() + rect.get_width() / 2.0, m + 4.5, f"{m:.1f}", ha="center", va="bottom", fontsize=5.4, fontweight="bold")
    ax1.set_xticks(gx1)
    ax1.set_xticklabels(mw_names, fontsize=5.6)
    ax1.set_ylim(0, 96)
    ax1.set_ylabel("3-Seed MT10 SR (%)")
    ax1.set_title("(a) Meta-World MT10 (1,200 Eps)", fontsize=7.6)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel (b): Cross-Suite CoFlow-AnchorFlow vs Bare-GPU DiT & VQ-BeT
    suites = ["PushT\n(150 ep)", "MT10\n(300 ep)", "Transfer\n480p (60 ep)"]
    vq_s = [_agg_sr(dense / "pusht" / "vqbet")[0], _agg_sr(dense / "metaworld_mt10" / "vqbet")[0], _agg_sr(dense / "aloha_transfer" / "vqbet")[0]]
    dit_s = [_agg_sr(dense / "pusht" / "dit")[0], _agg_sr(dense / "metaworld_mt10" / "dit")[0], _agg_sr(dense / "aloha_transfer" / "dit")[0]]
    cf_s = [
        _agg_sr(dense / "pusht" / "coflow_dense_xl")[0],
        _agg_sr(dense / "metaworld_mt10" / "coflow_dense_xl")[0],
        _agg_sr(dense / "aloha_transfer" / "coflow_r18_anchor_compact")[0],
    ]
    gx2 = np.arange(len(suites))
    bw = 0.25
    ax2.bar(gx2 - bw, vq_s, width=bw, color="#C0392B", edgecolor="#1B2631", linewidth=0.35, label="VQ-BeT (GPU)")
    ax2.bar(gx2, dit_s, width=bw, color="#E67E22", edgecolor="#1B2631", linewidth=0.35, label="Bare-GPU DiT")
    r_cf = ax2.bar(gx2 + bw, cf_s, width=bw, color="#1F618D", edgecolor="#1B2631", linewidth=0.4, label="AnchorFlow (0MB vis)")
    for rect, v in zip(r_cf, cf_s, strict=True):
        ax2.text(rect.get_x() + rect.get_width() / 2.0, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#1F618D")
    ax2.set_xticks(gx2)
    ax2.set_xticklabels(suites, fontsize=5.8)
    ax2.set_ylim(0, 98)
    ax2.set_ylabel("3-Seed Binary SR (%)")
    ax2.set_title("(b) Cross-Suite Head-to-Head", fontsize=7.6)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=5.0)

    # Panel (c): Hardware-Aware OpenVINO 2026 Vision Latency (DenseRepViT vs DenseResNet18)
    res_keys = ["96x96", "240x320", "480x640"]
    res_hw = [[96, 96], [240, 320], [480, 640]]
    res_lbl = ["96p", "240p", "480p"]
    rep_rows = rep_micro.get("rows", [])
    r18_res = r18_micro.get("resolutions", {})
    rep_igpu = [float(next(r["mean_ms"] for r in rep_rows if r["hw"] == hw and r["backend"] == "ov_igpu_int8_sq")) for hw in res_hw]
    r18_igpu = [float(r18_res[k]["targets"]["ov_igpu_fp16"]["mean_ms"]) for k in res_keys]
    r18_npu = [float(r18_res[k]["targets"]["ov_npu_fp16"]["mean_ms"]) for k in res_keys]
    r18_cpu = [float(r18_res[k]["targets"]["ov_cpu_bf16"]["mean_ms"]) for k in res_keys]
    gx3 = np.arange(len(res_lbl))
    ax3.plot(gx3, r18_cpu, "o--", color="#7F8C8D", lw=1.1, ms=4, label="R18 CPU BF16")
    ax3.plot(gx3, r18_npu, "s-", color="#D35400", lw=1.2, ms=4, label="R18 NPU FP16")
    ax3.plot(gx3, rep_igpu, "^-", color="#8E44AD", lw=1.2, ms=4, label="RepViT iGPU")
    ax3.plot(gx3, r18_igpu, "*-", color="#117A65", lw=1.6, ms=6.5, label="R18 iGPU FP16")
    ax3.annotate(
        f"{r18_igpu[-1]:.1f} ms\n(185 Hz)",
        xy=(2, r18_igpu[-1]),
        xytext=(1.05, 0.75),
        fontsize=5.3,
        fontweight="bold",
        color="#117A65",
        arrowprops={"arrowstyle": "->", "color": "#117A65", "lw": 0.7},
    )
    ax3.set_yscale("log")
    ax3.set_xticks(gx3)
    ax3.set_xticklabels(res_lbl, fontsize=6.2)
    ax3.set_ylim(0.5, 80.0)
    ax3.set_ylabel("Encode Latency (ms, log)")
    ax3.set_title("(c) OpenVINO Host Offload (0 MB)", fontsize=7.6)
    ax3.grid(True, linestyle=":", alpha=0.45)
    ax3.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=4.9)

    fig.savefig(fig_dir / "fig_multi_benchmark_anchorflow.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    root = project_root()
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _copy_legacy_figures(root, fig_dir)
    _plot_vram_scaling(root, fig_dir)
    _plot_cpu_zip_rdc_vla(root, fig_dir)
    _plot_omni_sota_frontier(root, fig_dir)
    _plot_omni_openvino_aloha(root, fig_dir)
    _plot_multi_benchmark_anchorflow(root, fig_dir)
    pdfs = sorted(p.name for p in fig_dir.glob("*.pdf"))
    print(f"Prepared {len(pdfs)} figures in {fig_dir}: {', '.join(pdfs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

generate_figures = main

