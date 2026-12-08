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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.85), constrained_layout=True)

    w = 0.27
    ax1.bar(x - w, bare_v, width=w, color="#C0392B", label="Bare-GPU CoFlow (22.1M)")
    ax1.bar(x, base_v, width=w, color="#1F618D", label="CoFlow-Zip Base (11M)")
    ax1.bar(x + w, reinv_v, width=w, color="#117A65", label="CoFlow-Zip Reinv. (32M)")
    ax1.axhline(8.15, color="#2C3E50", linestyle="--", linewidth=1.0, label="RTX 5070 8.15 GB Wall")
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
    ds = [_read_json(p) for p in files]
    ds = [d for d in ds if d is not None]
    if not ds:
        return None
    srs = [float(d["success_rate"]) * 100.0 for d in ds]
    mrs = [float(d["mean_max_reward"]) for d in ds]
    return float(np.mean(srs)), float(np.std(srs)), float(np.mean(mrs))


def _plot_cpu_zip_rdc_vla(root: Path, fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.75), constrained_layout=True)

    # Panel (a): Study 3 Bitrate Frontier + Study 2 Key Taxonomic Points
    rdc_base = root / "results" / "cpu_zip" / "study3_rdc_quant"
    s2_base = root / "results" / "cpu_zip" / "study2_pusht_ablation"
    rdc_pts = [
        ("256B\nfp16", 256, rdc_base / "rdc_tiny_256B_fp16"),
        ("684B\nint8", 684, rdc_base / "rdc_compact_684B_int8"),
        ("1.3KB\nfp16", 1344, s2_base / "pusht_coflow_zip_kd__mid4_N1"),
        ("4.6KB\nfp32", 4608, rdc_base / "rdc_rich_4608B_fp32"),
    ]
    xs, srs, sr_errs, mrs = [], [], [], []
    for _, b_sz, p in rdc_pts:
        res = _load_mean_sr_mr(p)
        if res is not None:
            xs.append(b_sz)
            srs.append(res[0])
            sr_errs.append(res[1])
            mrs.append(res[2] * 100.0)
    if xs:
        ax1.errorbar(xs, srs, yerr=sr_errs, marker="o", linewidth=1.6, capsize=3, color="#1F618D", label="CoFlow-Zip SR (%)")
        ax1.plot(xs, mrs, marker="^", linestyle="--", linewidth=1.4, color="#117A65", label="CoFlow-Zip MaxR x100")
    mse_res = _load_mean_sr_mr(s2_base / "pusht_naive_mse_ae__mid4_N1")
    if mse_res is not None:
        ax1.scatter([1344], [mse_res[0]], marker="x", s=55, color="#C0392B", zorder=5, label=f"Naive MSE AE ({mse_res[0]:.1f}% SR)")
    ax1.axhline(55.3, color="#7F8C8D", linestyle=":", linewidth=1.1, label="Bare-GPU CoFlow Ref (55.3%)")
    ax1.set_xscale("log")
    ax1.set_xticks([256, 684, 1344, 4608])
    ax1.set_xticklabels(["256 B\n(fp16)", "684 B\n(int8)", "1.34 KB\n(fp16)", "4.61 KB\n(fp32)"], fontsize=6.8)
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xlim(180, 6200)
    ax1.set_xlabel("Wire Packet Size per Frame (Bytes, log)")
    ax1.set_ylabel("PushT Score (%)")
    ax1.set_title("(a) Rate-Distortion-Control Frontier (PushT)")
    ax1.set_ylim(0, 102)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.44), frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=6.3)

    # Panel (b): Study 6 SmolVLA LIBERO-Spatial Compression Ladder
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


def _plot_v2_sota_and_openvino(root: Path, fig_dir: Path) -> None:
    v2_root = root / "results" / "cpu_zip" / "v2_sota"
    ov_data = _read_json(v2_root / "openvino_cpu_benchmark.json")
    s2_mid2 = _read_json(v2_root / "v2_base_int8__2r_mid2_DA_N8" / "aggregate.json")
    s2_1nfe = _read_json(v2_root / "v2_base_int8__2r_1nfe_N1" / "aggregate.json")
    s1_mid2 = _read_json(v2_root / "v2_base_int8__s1_mid2_DA_N8" / "aggregate.json")
    if ov_data is None or s2_mid2 is None or s2_1nfe is None:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.95), constrained_layout=True)

    # Panel (a): PushT 3-Seed SOTA Progression (0 MB GPU Vision)
    cl = ov_data.get("closed_loop_parity", {})
    bars: list[tuple[str, float, float, str, str]] = [
        ("v1\nint8", 17.3, 5.2, "#95A5A6", "135 Hz"),
        ("v1 KD\nfp16", 21.3, 4.1, "#7F8C8D", "134 Hz"),
        (
            "v2 1N\nPT",
            float(s2_1nfe["success_rate"]) * 100.0,
            float(s2_1nfe.get("success_rate_std", 0.0)) * 100.0,
            "#2980B9",
            f"{float(s2_1nfe['telemetry']['control_hz']):.0f} Hz",
        ),
    ]
    if s1_mid2 is not None:
        bars.append(
            (
                "v2 S1\nMid2",
                float(s1_mid2["success_rate"]) * 100.0,
                float(s1_mid2.get("success_rate_std", 0.0)) * 100.0,
                "#5499C7",
                f"{float(s1_mid2['telemetry']['control_hz']):.0f} Hz",
            )
        )
    if "ov_cpu_int8_pcore_1nfe" in cl:
        r = cl["ov_cpu_int8_pcore_1nfe"]
        bars.append(("v2 1N\nOV-I8", float(r["sr_pct"]), float(r["sr_std_pct"]), "#16A085", f"{float(r['control_hz']):.0f} Hz"))
    if "ov_cpu_fp32_pcore_1nfe" in cl:
        r = cl["ov_cpu_fp32_pcore_1nfe"]
        bars.append(("v2 1N\nOV-F32", float(r["sr_pct"]), float(r["sr_std_pct"]), "#117A65", f"{float(r['control_hz']):.0f} Hz"))
    bars.append(
        (
            "v2 Mid2\nDA-N8",
            float(s2_mid2["success_rate"]) * 100.0,
            float(s2_mid2.get("success_rate_std", 0.0)) * 100.0,
            "#1F618D",
            f"{float(s2_mid2['telemetry']['control_hz']):.0f} Hz",
        )
    )

    bx = np.arange(len(bars))
    vals = [b[1] for b in bars]
    errs = [b[2] for b in bars]
    cols = [b[3] for b in bars]
    ax1.bar(bx, vals, yerr=errs, capsize=2.5, color=cols, width=0.60, edgecolor="#1B2631", linewidth=0.4)
    ax1.axhline(55.3, color="#D35400", linestyle="--", linewidth=1.1, label="Bare-GPU CoFlow 1-NFE (55.3%)")
    ax1.axhline(66.0, color="#8E44AD", linestyle=":", linewidth=1.2, label="Hub DDIM-25 263M (66.0%, 19.5 Hz)")
    for i, (_lbl, val, err, _col, hz_s) in enumerate(bars):
        ax1.text(
            i,
            val + err + 1.8,
            f"{val:.1f}%\n{hz_s}",
            ha="center",
            va="bottom",
            fontsize=5.6,
            color="#1B2631",
            fontweight="bold" if i >= len(bars) - 2 else "normal",
        )
    ax1.set_xticks(bx)
    ax1.set_xticklabels([b[0] for b in bars], fontsize=6.4)
    ax1.set_ylabel("PushT-v0 3-Seed SR (%)")
    ax1.set_ylim(0, 102)
    ax1.set_title("(a) CoFlow-Zip v2 PushT SOTA (674 B int8)", fontsize=8.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=6.0)

    # Panel (b): Intel Core Ultra 9 OpenVINO 2026 Acceleration across 96p / 240p / 480p
    micro = [r for r in ov_data.get("micro_benchmarks", []) if r.get("arch") == "repdw_v2_fused" and "error" not in r]
    res_list = ([96, 96], [240, 320], [480, 640])
    res_lbls = ["96x96\n(PushT)", "240x320\n(Mid-Res)", "480x640\n(ALOHA 480p)"]
    backend_specs = [
        ("pytorch_fp32", "PyTorch FP32", "#C0392B"),
        ("ov_cpu_fp32_pcore", "OV CPU FP32 (P-Core)", "#2980B9"),
        ("ov_cpu_int8_pcore", "OV CPU INT8 (P-Core)", "#117A65"),
        ("ov_cpu_int8_anycore", "OV CPU INT8 (Any)", "#7DCEA0"),
        ("ov_gpu_int8", "OV Intel iGPU INT8", "#8E44AD"),
    ]
    gx = np.arange(len(res_list))
    bw = 0.155
    offsets = np.linspace(-2 * bw, 2 * bw, len(backend_specs))
    pt_means: dict[int, float] = {}
    for bi, (bkey, blbl, bcol) in enumerate(backend_specs):
        ys = []
        for ri, hw in enumerate(res_list):
            rec = next((r for r in micro if r.get("hw") == hw and r.get("backend") == bkey), None)
            val = float(rec["mean_ms"]) if rec is not None else 0.0
            ys.append(val)
            if bkey == "pytorch_fp32":
                pt_means[ri] = val
        rects = ax2.bar(gx + offsets[bi], ys, width=bw, color=bcol, label=blbl, edgecolor="#1B2631", linewidth=0.35)
        if bkey == "ov_cpu_int8_pcore":
            for ri, rect in enumerate(rects):
                if ys[ri] > 0 and pt_means.get(ri, 0.0) > 0:
                    sp = pt_means[ri] / ys[ri]
                    ax2.annotate(
                        f"{sp:.1f}x",
                        xy=(rect.get_x() + rect.get_width() / 2.0, ys[ri]),
                        xytext=(rect.get_x() + rect.get_width() / 2.0, ys[ri] * 1.48),
                        ha="center",
                        va="bottom",
                        fontsize=6.0,
                        fontweight="bold",
                        color="#117A65",
                        arrowprops={"arrowstyle": "-", "color": "#117A65", "lw": 0.6},
                        bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
                    )

    ax2.set_yscale("log")
    ax2.set_ylim(0.5, 34.0)
    ax2.set_xticks(gx)
    ax2.set_xticklabels(res_lbls, fontsize=6.6)
    ax2.set_ylabel("Single-Frame Latency (ms, log)")
    ax2.set_title("(b) OpenVINO 2026 Acceleration (RepDW-v2)", fontsize=8.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=5.8, ncol=1)

    fig.savefig(fig_dir / "fig_v2_sota_openvino.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    root = project_root()
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _copy_legacy_figures(root, fig_dir)
    _plot_vram_scaling(root, fig_dir)
    _plot_cpu_zip_rdc_vla(root, fig_dir)
    _plot_v2_sota_and_openvino(root, fig_dir)
    pdfs = sorted(p.name for p in fig_dir.glob("*.pdf"))
    print(f"Prepared {len(pdfs)} figures in {fig_dir}: {', '.join(pdfs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
