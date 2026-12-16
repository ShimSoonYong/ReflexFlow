"""Generate publication-grade vector PDF figures for ReflexFlow Dual-System Control."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from reflex_flow.env_paths import project_root

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.2,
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
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _plot_architecture(fig_dir: Path) -> None:
    """Render schematic dual-system System-2 (GPU VLA) + System-1 (CPU OpenVINO ReflexFlow)."""
    fig, ax = plt.subplots(figsize=(7.15, 2.55), constrained_layout=True)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def _box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str) -> None:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=1.2
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=6.9, fontweight="bold", color="#1A252F")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=6.1, color="#2C3E50")

    def _arr(x1: float, y1: float, x2: float, y2: float, col: str = "#34495E", ls: str = "-") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.25, ls=ls))

    # Sensor observations on left
    _box(1.0, 11.0, 16.5, 14.0, "Dual-Cam + Proprio", "Img (2x96p / 256p)\nState + Task Text", "#EBF5FB", "#2980B9")

    # System 2 top branch (GPU Slow Frontier VLA)
    _box(22.5, 22.0, 27.0, 11.5, "System 2: Frozen SmolVLA (GPU)", "450M VLA (BF16) + Opt. SVD+INT8\nSlow Async Chunk A_S2 (50x7)", "#FDEDEC", "#C0392B")
    _box(54.5, 22.0, 19.0, 11.5, "Async Plan Buffer", "Aligned Future Slice\n~a_S2[d : d+H] + Age d", "#FEF9E7", "#D68910")

    # System 1 bottom branch (CPU OpenVINO >=100Hz reactive residual)
    _box(22.5, 3.0, 22.0, 11.5, "CPU Vision: OmniRepDW", "169K Fused RepDW (OV FP32)\n0.0 MB dGPU VRAM (2.4 ms)", "#E8F8F5", "#117A65")
    _box(49.0, 3.0, 25.5, 11.5, "System 1: ReflexFlow (CPU OV)", "4.06M 1-NFE Anchored DiT\nMotion Features + ~a_S2 Residual", "#E8F8F5", "#0E6655")

    # Closed-loop summation / output on right
    _box(79.5, 11.0, 19.5, 14.0, "Closed-Loop Robot", "a_t = ~a_S2 + Gate*Res\n4.05 ms (246.7 Hz CPU)", "#EAEDED", "#2C3E50")

    _arr(18.0, 22.0, 22.0, 27.5, "#C0392B", "--")
    _arr(50.0, 27.5, 54.0, 27.5, "#C0392B")
    _arr(64.0, 21.5, 62.0, 15.0, "#D68910")
    _arr(18.0, 14.0, 22.0, 8.8, "#117A65")
    _arr(45.0, 8.8, 48.5, 8.8, "#117A65")
    _arr(75.0, 10.5, 79.0, 16.0, "#0E6655")
    _arr(74.0, 26.0, 79.0, 20.5, "#D68910", ":")

    fig.savefig(fig_dir / "fig_reflexflow_architecture.pdf")
    plt.close(fig)


def _plot_delay_and_pareto(root: Path, fig_dir: Path) -> None:
    """Plot (a) Delay Sweep SR(d) across all 7 methods and (b) S1 Control Rate vs GPU VRAM Overhead."""
    rf = root / "results" / "reflexflow"
    delays = [0, 4, 8, 12, 16]
    methods = [
        ("smolvla_reflexflow", "SmolVLA + ReflexFlow (CPU OV)", "#117A65", "o", "-"),
        ("smolvla_a2c2", "SmolVLA + A2C2 (GPU)", "#2980B9", "s", "-"),
        ("smolvla_vlash", "SmolVLA + VLASH", "#8E44AD", "^", "--"),
        ("smolvla_rtc", "SmolVLA + RTC", "#D68910", "D", "--"),
        ("smolvla_da_coflow", "SmolVLA + DA-CoFlow", "#E67E22", "v", "-."),
        ("smolvla_naive", "SmolVLA Naive Async", "#C0392B", "X", ":"),
        ("reflexflow_alone", "ReflexFlow-Alone (0MB)", "#7F8C8D", "P", ":"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.7), constrained_layout=True)

    has_any = False
    vram_points: list[tuple[str, float, float, str]] = []
    iso = _read_json(rf / "isolated_telemetry.json") or {}
    base_vram_doc = iso.get("smolvla_naive") or _read_json(rf / "libero_spatial" / "smolvla_naive_d0" / "libero_spatial" / "summary.json")
    base_v = float(base_vram_doc["peak_vram_mb"]) if base_vram_doc else 0.0

    for m_key, lbl, col, mk, ls in methods:
        ys: list[float] = []
        xs: list[int] = []
        for d in delays:
            d_lookup = 0 if m_key == "reflexflow_alone" else d
            vals = []
            for su in ("libero_spatial", "libero_10"):
                doc = _read_json(rf / su / f"{m_key}_d{d_lookup}" / su / "summary.json")
                if doc and "sr_mean" in doc:
                    vals.append(float(doc["sr_mean"]))
            if vals:
                xs.append(d)
                ys.append(float(np.mean(vals)))
        if ys:
            has_any = True
            ax1.plot(xs, ys, marker=mk, linestyle=ls, color=col, linewidth=1.6, markersize=4.8, label=lbl)

        d_tag = "d0" if m_key == "reflexflow_alone" else "d8"
        d8_doc = iso.get(m_key) or _read_json(rf / "libero_spatial" / f"{m_key}_{d_tag}" / "libero_spatial" / "summary.json")
        if d8_doc:
            dv = max(0.0, float(d8_doc["peak_vram_mb"]) - base_v) if m_key != "reflexflow_alone" else 0.0
            vram_points.append((lbl, float(d8_doc["s1_hz"]), dv, col))

    ax1.set_title("(a) Async Observation Delay Sweep (LIBERO Mean)")
    ax1.set_xlabel("System-2 Observation Delay d (steps)")
    ax1.set_ylabel("Closed-Loop Success Rate (%)")
    ax1.set_xticks(delays)
    ax1.set_ylim(-5, 92)
    ax1.grid(alpha=0.25)
    if has_any:
        ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=5.8)
    else:
        ax1.text(0.5, 0.5, "Pending Delay Sweep JSONs", ha="center", va="center", transform=ax1.transAxes)

    ax2.set_title("(b) System-1 Speed vs. Added dGPU VRAM")
    ax2.set_xlabel("Added System-1 dGPU VRAM (MB)")
    ax2.set_ylabel("Effective Control Rate (Hz)")
    ax2.axhline(100.0, color="#117A65", linestyle="--", linewidth=1.0, label="100 Hz Target")
    offsets = {
        "ReflexFlow (CPU OV)": (8, -11),
        "ReflexFlow-Alone (0MB)": (8, 4),
        "A2C2 (GPU)": (8, -4),
        "RTC": (-26, 7),
        "Naive Async": (8, 3),
        "VLASH": (8, -2),
        "DA-CoFlow": (8, -5),
    }
    if vram_points:
        for lbl, hz, dv, col in vram_points:
            ax2.scatter([dv], [hz], color=col, s=50, zorder=4)
            short = lbl.replace("SmolVLA + ", "").replace("SmolVLA ", "")
            dx, dy = offsets.get(short, (6, 3))
            ax2.annotate(short, (dv, hz), textcoords="offset points", xytext=(dx, dy), fontsize=6.4)
        ax2.set_yscale("log")
        ax2.set_ylim(0.4, 520)
        ax2.set_xlim(-25, 510)
        ax2.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
    else:
        ax2.text(0.5, 0.5, "Pending Co-Tenancy JSONs", ha="center", va="center", transform=ax2.transAxes)
    ax2.grid(alpha=0.25)

    fig.savefig(fig_dir / "fig_delay_async_frontier.pdf")
    plt.close(fig)


def _plot_dynamic_and_hil(root: Path, fig_dir: Path) -> None:
    """Plot (a) LIBERO-Dynamic Object Shift Recovery SR and (b) PushT 5-Profile HIL Stress."""
    rf = root / "results" / "reflexflow"
    methods = [
        ("smolvla_naive", "Naive"),
        ("smolvla_rtc", "RTC"),
        ("smolvla_vlash", "VLASH"),
        ("smolvla_da_coflow", "DA-CF"),
        ("smolvla_a2c2", "A2C2"),
        ("reflexflow_alone", "Alone"),
        ("smolvla_reflexflow", "+RF"),
        ("smolvla_rtc_reflexflow", "RTC+RF"),
        ("smolvla_da_coflow_reflexflow", "DA+RF"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.65), constrained_layout=True)

    names, srs_sp, srs_10 = [], [], []
    for k, lbl in methods:
        d_sp = _read_json(rf / "libero_spatial" / f"{k}_d8_dyn" / "libero_spatial" / "summary.json")
        d_10 = _read_json(rf / "libero_10" / f"{k}_d8_dyn" / "libero_10" / "summary.json")
        if d_sp and d_10:
            names.append(lbl)
            srs_sp.append(float(d_sp["sr_mean"]))
            srs_10.append(float(d_10["sr_mean"]))

    if names:
        x = np.arange(len(names))
        w = 0.35
        ax1.bar(x - w / 2, srs_sp, width=w, color="#1F618D", label="LIBERO-Spatial")
        ax1.bar(x + w / 2, srs_10, width=w, color="#117A65", label="LIBERO-10")
        ax1.set_xticks(x)
        ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=6.8)
        ax1.legend(frameon=False)
    else:
        ax1.text(0.5, 0.5, "Pending Dynamic Perturb JSONs", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_title("(a) LIBERO-Dynamic 4cm Displacement Recovery")
    ax1.set_ylabel("Recovery SR (%)")
    ax1.grid(axis="y", alpha=0.25)

    # Panel (b): PushT 5-Profile HIL Stress (CPU OpenVINO >=100 Hz)
    hil_dir = root / "results" / "cpu_zip" / "v4_sota" / "pusht_scaled_t2" / "hil_5profile"
    profs = [
        ("clean_nominal", "Clean"),
        ("delay_1step", "Del-1"),
        ("delay_2step", "Del-2"),
        ("visual_sensor_noise", "Vis-N"),
        ("combined_hil_stress", "Comb."),
    ]
    h4_vals, h8_vals = [], []
    for pk, _ in profs:
        d4 = _read_json(hil_dir / f"v4_full_ov_mid2_h4__{pk}.json")
        d8 = _read_json(hil_dir / f"v4_full_ov_mid2_h8__{pk}.json")
        h4_vals.append(float(d4["success_rate"]) * 100.0 if d4 else 0.0)
        h8_vals.append(float(d8["success_rate"]) * 100.0 if d8 else 0.0)
    xp = np.arange(len(profs))
    w = 0.35
    ax2.bar(xp - w / 2, h4_vals, width=w, color="#0E6655", label="Full-OV h=4 (195 Hz, 0MB)")
    ax2.bar(xp + w / 2, h8_vals, width=w, color="#5499C7", label="Full-OV h=8 (400 Hz, 0MB)")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([p[1] for p in profs])
    ax2.set_ylim(0, 100)
    ax2.set_title("(b) Single-Task CPU Reflex HIL Stress (PushT)")
    ax2.set_ylabel("Closed-Loop SR (%)")
    ax2.legend(frameon=False, fontsize=6.7)
    ax2.grid(axis="y", alpha=0.25)

    fig.savefig(fig_dir / "fig_dynamic_perturb_recovery.pdf")
    plt.close(fig)


def _plot_libero40_and_vla_compress(root: Path, fig_dir: Path) -> None:
    """Plot (a) LIBERO-40 System-2 Grounding vs ReflexFlow and (b) System-2 ViT Visual Feature Compression."""
    rf40 = root / "results" / "reflexflow" / "libero_40"
    suites = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
    s_lbls = ["Spatial", "Object", "Goal", "LIBERO-10"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.65), constrained_layout=True)

    arms = [
        ("smolvla_naive_d0", "SmolVLA Naive", "#C0392B"),
        ("smolvla_a2c2_d0", "SmolVLA + A2C2 (GPU)", "#2980B9"),
        ("reflexflow_alone_d0", "ReflexFlow-Alone", "#7F8C8D"),
        ("smolvla_reflexflow_d0", "SmolVLA + ReflexFlow (CPU)", "#117A65"),
    ]
    x = np.arange(len(suites))
    w = 0.19
    plotted = False
    for idx, (folder, lbl, col) in enumerate(arms):
        vals = []
        for su in suites:
            doc = _read_json(rf40 / folder / su / "summary.json")
            if doc and "sr_mean" in doc:
                vals.append(float(doc["sr_mean"]))
        if len(vals) == 4:
            plotted = True
            ax1.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lbl)
    if plotted:
        ax1.set_xticks(x)
        ax1.set_xticklabels(s_lbls)
        ax1.set_ylim(0, 126)
        ax1.legend(loc="upper center", ncol=2, frameon=False, fontsize=5.8)
    else:
        ax1.text(0.5, 0.5, "Pending LIBERO-40 JSONs", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_title("(a) Multi-Task LIBERO-40 & S2 Ablation", fontsize=8.3)
    ax1.set_ylabel("Closed-Loop SR (%)")
    ax1.grid(axis="y", alpha=0.25)

    # Panel (b): SmolVLA CPU ViT visual feature compression (Pos-Preserving SVD vs Seq-Dropping ToMe/Salience)
    s6 = root / "results" / "cpu_zip" / "study6_vla_tf_compress"
    vla_arms = [
        ("INT8", "vla_tf_pos_int8__libero_spatial", "#2471A3"),
        ("SVD16+INT8", "vla_tf_pos_svd16_int8__libero_spatial", "#117A65"),
        ("SVD8+INT8", "vla_tf_pos_svd8_int8__libero_spatial", "#1E8449"),
        ("INT4", "vla_tf_pos_int4__libero_spatial", "#D68910"),
        ("ToMe 50%", "vla_tf_seqdrop_tome_50pct__libero_spatial", "#C0392B"),
        ("Salience 50%", "vla_tf_seqdrop_salience_50pct__libero_spatial", "#922B21"),
    ]
    v_names, v_srs, v_cols = [], [], []
    for lbl, folder, col in vla_arms:
        sfiles = sorted((s6 / folder).glob("seed_*.json")) if (s6 / folder).exists() else []
        if sfiles:
            sr_m = float(np.mean([float(json.loads(f.read_text())["success_rate"]) * 100.0 for f in sfiles]))
            v_names.append(lbl)
            v_srs.append(sr_m)
            v_cols.append(col)
    if v_names:
        xv = np.arange(len(v_names))
        ax2.bar(xv, v_srs, color=v_cols, width=0.58)
        ax2.set_xticks(xv)
        ax2.set_xticklabels(v_names, rotation=20, ha="right", fontsize=6.8)
        ax2.set_ylim(0, 100)
    ax2.set_title("(b) S2 RoPE Compression vs. Dropping", fontsize=8.3)
    ax2.set_ylabel("LIBERO-Spatial SR (%)")
    ax2.grid(axis="y", alpha=0.25)

    fig.savefig(fig_dir / "fig_libero40_vla_compress.pdf")
    plt.close(fig)


def _plot_qualitative_dynamic_rollout(root: Path, fig_dir: Path) -> None:
    """Fig. 5: Real MuJoCo LIBERO-Dynamic 3-row qualitative rollout filmstrip (4 cm object shift at t=20)."""
    qdir = root / "results" / "reflexflow" / "qualitative_rollout"
    if not (qdir / "metadata.json").exists():
        return

    rows = [
        (
            "smolvla_naive",
            "SmolVLA Naive\n2.8 Hz (Blind)\n+0.0 MB VRAM",
            "#C0392B",
            ["agent_t020.png", "agent_t021.png", "agent_t045.png", "agent_t070.png", "agent_t095.png"],
            [None, None, "Overshoots bowl", "Empty grasp", "FAIL (t=95)"],
            False,
        ),
        (
            "smolvla_a2c2",
            "SmolVLA + A2C2\nGPU, 80.6 Hz\n+58.0 MB VRAM",
            "#2980B9",
            ["agent_t020.png", "agent_t021.png", "agent_t045.png", "agent_t070.png", "agent_t095.png"],
            [None, None, "Clips shifted rim", "Empty fingers", "FAIL (t=95)"],
            False,
        ),
        (
            "smolvla_reflexflow",
            "SmolVLA + ReflexFlow\nCPU, 246.7 Hz\n+0.0 MB VRAM",
            "#117A65",
            ["agent_t020.png", "agent_t021.png", "agent_t045.png", "agent_t070.png", "agent_final_t093.png"],
            [None, None, "Re-centers & grasps", "Clean lift & carry", "SUCCESS (t=93)"],
            True,
        ),
    ]
    col_titles = [
        "(a) t=20: Pre-Shift",
        "(b) t=21: 4 cm Shift!",
        "(c) t=45: Approach",
        "(d) t=70: Transport",
        "(e) Final Outcome",
    ]

    fig, axes = plt.subplots(
        3,
        5,
        figsize=(7.15, 3.55),
        gridspec_kw={"wspace": 0.055, "hspace": 0.070, "left": 0.190, "right": 0.990, "top": 0.920, "bottom": 0.020},
    )

    for r_idx, (method, row_lbl, col_hex, fnames, badges, is_success) in enumerate(rows):
        for c_idx, fname in enumerate(fnames):
            ax = axes[r_idx, c_idx]
            img = plt.imread(qdir / method / fname)
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])

            # Subtle border; bold green/red border on final outcome column
            edge_col = "#CBD5E1"
            edge_lw = 0.7
            if c_idx == 4:
                edge_col = "#117A65" if is_success else "#C0392B"
                edge_lw = 1.9
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(edge_col)
                sp.set_linewidth(edge_lw)

            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=6.7, fontweight="bold", pad=4)

            if c_idx == 0:
                ax.set_ylabel(
                    row_lbl,
                    fontsize=6.5,
                    fontweight="bold",
                    color=col_hex,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=6,
                )
                if r_idx == 0:
                    # Highlight the target black bowl on the initial pre-shift reference frame
                    circ0 = patches.Circle((124.0, 146.0), 21.0, fill=False, edgecolor="#F1C40F", linestyle="--", lw=1.3)
                    ax.add_patch(circ0)
                    ax.text(
                        124.0,
                        180.0,
                        "Target bowl",
                        color="#FFF9DB",
                        fontsize=5.8,
                        fontweight="bold",
                        ha="center",
                        va="top",
                        bbox={"boxstyle": "round,pad=0.16", "facecolor": "#1F2937", "edgecolor": "none", "alpha": 0.78},
                    )

            elif c_idx == 1:
                # Show pre-shift ghost ring & post-shift ring + callout for exact 4 cm physical displacement
                ghost = patches.Circle((124.0, 146.0), 19.0, fill=False, edgecolor="#FFFFFF", linestyle=":", lw=1.1, alpha=0.9)
                shifted = patches.Circle((121.4, 139.2), 19.0, fill=False, edgecolor="#F39C12", linestyle="-", lw=1.4)
                ax.add_patch(ghost)
                ax.add_patch(shifted)
                ax.annotate(
                    "",
                    xy=(121.4, 133.0),
                    xytext=(124.0, 151.0),
                    arrowprops={"arrowstyle": "->,head_width=0.22,head_length=0.25", "color": "#F39C12", "lw": 1.3},
                )
                if r_idx == 0:
                    ax.text(
                        246,
                        12,
                        "4 cm jump",
                        color="#FFF9DB",
                        fontsize=5.8,
                        fontweight="bold",
                        ha="right",
                        va="top",
                        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#D35400", "edgecolor": "none", "alpha": 0.88},
                    )

            badge = badges[c_idx]
            if badge:
                if c_idx == 4:
                    bg = "#117A65" if is_success else "#C0392B"
                    fsize = 6.2
                else:
                    bg = "#117A65" if is_success else "#374151"
                    fsize = 5.6
                ax.text(
                    128,
                    244,
                    badge,
                    color="white",
                    fontsize=fsize,
                    fontweight="bold",
                    ha="center",
                    va="bottom",
                    bbox={"boxstyle": "round,pad=0.20", "facecolor": bg, "edgecolor": "none", "alpha": 0.88},
                )

    fig.savefig(fig_dir / "fig_dynamic_qualitative_rollout.pdf", dpi=240)
    plt.close(fig)


def main() -> int:
    root = project_root()
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _plot_architecture(fig_dir)
    _plot_delay_and_pareto(root, fig_dir)
    _plot_dynamic_and_hil(root, fig_dir)
    _plot_libero40_and_vla_compress(root, fig_dir)
    _plot_qualitative_dynamic_rollout(root, fig_dir)
    print(f"Generated publication figures under {fig_dir}")
    return 0


generate_figures = main

if __name__ == "__main__":
    raise SystemExit(main())
