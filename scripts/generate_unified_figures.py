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


def main() -> int:
    root = project_root()
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _copy_legacy_figures(root, fig_dir)
    _plot_vram_scaling(root, fig_dir)
    _plot_cpu_zip_rdc_vla(root, fig_dir)
    pdfs = sorted(p.name for p in fig_dir.glob("*.pdf"))
    print(f"Prepared {len(pdfs)} figures in {fig_dir}: {', '.join(pdfs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
