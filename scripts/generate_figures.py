"""Generate publication-quality figures and LaTeX metrics from overnight sweep results.

Reads structured JSON files in `results/overnight/`, training logs in
`outputs/overnight_sweep/`, and saved rollout `.mp4` videos, outputting vector
PDFs under `paper/figures/` and `results/overnight/paper_metrics.json`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import robot_intel  # noqa: F401 - pins MPLCONFIGDIR to ./.cache/matplotlib

import cv2
import matplotlib
import matplotlib.ticker as mticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


RESULTS_DIR = Path("results/overnight")
FIG_DIR = Path("paper/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)

COLORS = {
    "act": "#1f77b4",
    "diffusion": "#d62728",
    "smolvla": "#2ca02c",
    "ddpm": "#6e6e6e",
    "accent": "#ff7f0e",
    "purple": "#7b4ea3",
}


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def parse_train_log_steps(log_path: Path) -> list[tuple[int, float]]:
    """Parse `step:200`, `step:1K`, `step:6K` lines cleanly from lerobot-train logs."""
    if not log_path.exists():
        return []
    text = log_path.read_text(encoding="utf-8", errors="replace")
    pat = re.compile(r"step:([0-9.]+)([KkMm]?)\s+.*?loss:([0-9.eE+-]+)")
    pts: dict[int, float] = {}
    for m in pat.finditer(text):
        val = float(m.group(1))
        suffix = m.group(2).lower()
        if suffix == "k":
            val *= 1000.0
        elif suffix == "m":
            val *= 1_000_000.0
        step = int(round(val))
        pts[step] = float(m.group(3))
    return sorted(pts.items())


def fig1_data_efficiency() -> dict[str, Any]:
    """Fig 1: PushT data-efficiency scaling (Max Overlap + SR) and clean training loss curves."""
    study = RESULTS_DIR / "data_efficiency"
    fractions = [10, 25, 100]
    summary: dict[str, Any] = {"act": {}, "diffusion": {}, "pretrained_ref": None}

    ref = load_json(study / "pusht_diffusion_pretrained_ref.json")
    if ref:
        summary["pretrained_ref"] = ref["aggregate"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.75))

    x_pos = np.arange(len(fractions))
    for fam, label, marker in [
        ("act", "ACT (52M, 8k steps, 1.5 GB)", "o"),
        ("diffusion", "Diffusion (263M, 6k steps, 5.0 GB)", "s"),
    ]:
        means, stds, srs, valid_x = [], [], [], []
        for idx, pct in enumerate(fractions):
            rec = load_json(study / f"pusht_{fam}_d{pct}pct.json")
            if rec is None:
                continue
            agg = rec["aggregate"]
            summary[fam][str(pct)] = agg
            means.append(agg["mean_max_reward"]["mean"])
            stds.append(agg["mean_max_reward"]["std"])
            srs.append(agg["success_rate"]["mean"] * 100.0)
            valid_x.append(x_pos[idx])

            seed_vals = [s["mean_max_reward"] for s in rec["seeds"]]
            jitter = (-0.08 if fam == "act" else 0.08) + np.linspace(-0.02, 0.02, len(seed_vals))
            ax1.scatter(
                [x_pos[idx] + j for j in jitter],
                seed_vals,
                color=COLORS[fam],
                alpha=0.35,
                s=14,
                zorder=3,
            )

        if valid_x:
            ax1.errorbar(
                valid_x,
                means,
                yerr=stds,
                label=label,
                color=COLORS[fam],
                marker=marker,
                linewidth=1.8,
                capsize=3.5,
                markersize=5.5,
                zorder=4,
            )
            for x_i, m_i, sr_i in zip(valid_x, means, srs):
                if fam == "act":
                    dy = -14 if x_i < 2 else 11
                else:
                    dy = 11 if x_i < 2 else -15
                ax1.annotate(
                    f"SR {sr_i:.1f}%",
                    (x_i, m_i),
                    textcoords="offset points",
                    xytext=(0, dy),
                    ha="center",
                    fontsize=6.5,
                    color=COLORS[fam],
                    fontweight="bold",
                )

    if ref:
        ref_mean = ref["aggregate"]["mean_max_reward"]["mean"]
        ref_std = ref["aggregate"]["mean_max_reward"]["std"]
        ref_sr = ref["aggregate"]["success_rate"]["mean"] * 100.0
        ax1.axhline(
            ref_mean,
            color=COLORS["ddpm"],
            linestyle="--",
            linewidth=1.2,
            label=f"Pretrained Diff. ({ref_mean:.2f}, SR {ref_sr:.0f}%)",
        )
        ax1.axhspan(ref_mean - ref_std, ref_mean + ref_std, color=COLORS["ddpm"], alpha=0.10)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["10%\n(21 eps)", "25%\n(52 eps)", "100%\n(206 eps)"])
    ax1.set_ylabel("Mean Max Overlap Reward")
    ax1.set_xlabel("PushT Demonstration Subset")
    ax1.set_title("(a) Compute-Matched Data Scaling (3 seeds $\\times$ 30 eps)")
    ax1.set_ylim(0.05, 1.07)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), frameon=True, framealpha=0.92, fontsize=6.6)

    # Panel (b): True step-indexed training loss curves parsed from train.log
    train_root = Path("outputs/overnight_sweep/data_efficiency")
    for fam, style_map in [
        ("act", {10: ("--", 0.65), 100: ("-", 0.95)}),
        ("diffusion", {10: ("--", 0.65), 100: ("-", 0.95)}),
    ]:
        for pct, (ls, alpha) in style_map.items():
            curves = []
            for seed in (42, 100, 2026):
                log_p = train_root / f"pusht_{fam}_d{pct}pct" / f"train_s{seed}" / "train.log"
                pts = parse_train_log_steps(log_p)
                if pts:
                    curves.append(dict(pts))
            if not curves:
                continue
            common_steps = sorted(set.intersection(*(set(c.keys()) for c in curves)))
            if not common_steps:
                continue
            mat = np.array([[c[st] for st in common_steps] for c in curves], dtype=float)
            m = mat.mean(axis=0)
            s = mat.std(axis=0)
            lbl = f"{'ACT' if fam == 'act' else 'Diff.'} ({pct}%)"
            ax2.plot(
                [st / 1000.0 for st in common_steps],
                m,
                linestyle=ls,
                color=COLORS[fam],
                alpha=alpha,
                linewidth=1.5,
                label=lbl,
            )
            ax2.fill_between(
                [st / 1000.0 for st in common_steps],
                np.maximum(m - s, 1e-4),
                m + s,
                color=COLORS[fam],
                alpha=0.14,
            )

    ax2.set_xlabel("Training Step ($\\times 10^3$)")
    ax2.set_ylabel("Training Loss (log scale)")
    ax2.set_yscale("log")
    ax2.set_xlim(0, 8.3)
    ax2.set_title("(b) Training Loss Convergence (Mean $\\pm$ Std)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, ncol=2, fontsize=6.8)

    fig.tight_layout(w_pad=1.4)
    out = FIG_DIR / "fig1_data_efficiency.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")
    return summary


def fig2_latency_pareto() -> dict[str, Any]:
    """Fig 2: Diffusion denoising Pareto frontier + action-chunk horizon tradeoff."""
    study = RESULTS_DIR / "latency_pareto"
    summary: dict[str, Any] = {"diffusion_steps": [], "diffusion_horizon": [], "act_horizon": []}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.75))

    step_items = [
        ("pusht_diff_ddpm100_h8", "DDPM-100", COLORS["ddpm"], "^", (18, 6)),
        ("pusht_diff_ddim100_h8", "DDIM-100", COLORS["diffusion"], "o", (18, -12)),
        ("pusht_diff_ddim50_h8", "DDIM-50", COLORS["diffusion"], "o", (0, -14)),
        ("pusht_diff_ddim25_h8", "DDIM-25", COLORS["diffusion"], "o", (0, 8)),
        ("pusht_diff_ddim10_h8", "DDIM-10", COLORS["diffusion"], "o", (0, 10)),
        ("pusht_diff_ddim5_h8", "DDIM-5", COLORS["diffusion"], "o", (-4, -14)),
    ]
    ddim_hz, ddim_sr = [], []
    for key, label, color, marker, (dx, dy) in step_items:
        rec = load_json(study / f"{key}.json")
        if not rec:
            continue
        agg = rec["aggregate"]
        hz = agg["control_hz"]["mean"]
        sr = agg["success_rate"]["mean"] * 100.0
        sr_std = agg["success_rate"]["std"] * 100.0
        p95 = agg["latency_p95_ms"]["mean"]
        summary["diffusion_steps"].append(
            {"key": key, "label": label, "hz": hz, "p95_ms": p95, "sr_mean": sr, "sr_std": sr_std}
        )
        if label.startswith("DDIM"):
            ddim_hz.append(hz)
            ddim_sr.append(sr)
        ax1.errorbar(
            hz,
            sr,
            yerr=sr_std,
            fmt=marker,
            color=color,
            capsize=3,
            markersize=5.8,
            zorder=4,
            label=label if label == "DDPM-100" else None,
        )
        ax1.annotate(
            label,
            (hz, sr),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="center",
            fontsize=6.8,
            color=color,
            fontweight="bold" if label in ("DDIM-25", "DDPM-100") else "normal",
        )

    if ddim_hz:
        order = np.argsort(ddim_hz)
        ax1.plot(
            np.asarray(ddim_hz)[order],
            np.asarray(ddim_sr)[order],
            color=COLORS["diffusion"],
            linewidth=1.5,
            label="DDIM Step Sweep ($h=8$)",
            zorder=3,
        )

    ax1.set_xscale("log")
    ax1.set_xticks([5, 10, 20, 45, 85])
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_xlim(3.8, 115)
    ax1.set_xlabel("Effective Control Frequency (Hz, log scale)")
    ax1.set_ylabel("PushT Success Rate (%)")
    ax1.set_title("(a) Diffusion Denoising Pareto Frontier")
    ax1.set_ylim(0, 102)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel (b): Action execution horizon tradeoff
    diff_h, diff_sr, diff_std, diff_hz = [], [], [], []
    for h in (1, 2, 4, 8, 16):
        rec = load_json(study / f"pusht_diff_ddim10_h{h}.json")
        if not rec:
            continue
        agg = rec["aggregate"]
        diff_h.append(h)
        diff_sr.append(agg["success_rate"]["mean"] * 100.0)
        diff_std.append(agg["success_rate"]["std"] * 100.0)
        diff_hz.append(agg["control_hz"]["mean"])
        summary["diffusion_horizon"].append(
            {
                "horizon": h,
                "sr_mean": diff_sr[-1],
                "sr_std": diff_std[-1],
                "hz": diff_hz[-1],
                "p95_ms": agg["latency_p95_ms"]["mean"],
            }
        )

    if diff_h:
        ax2.errorbar(
            diff_hz,
            diff_sr,
            yerr=diff_std,
            color=COLORS["diffusion"],
            marker="s",
            linewidth=1.6,
            capsize=3,
            markersize=5.2,
            label="PushT Diffusion (DDIM-10)",
        )
        diff_offsets = {1: (0, 10), 2: (0, -13), 4: (0, 9), 8: (-4, 9), 16: (10, -12)}
        for hz, sr, h in zip(diff_hz, diff_sr, diff_h):
            dx, dy = diff_offsets.get(h, (0, 6))
            ax2.annotate(
                f"h={h}",
                (hz, sr),
                textcoords="offset points",
                xytext=(dx, dy),
                ha="center",
                fontsize=6.6,
                color=COLORS["diffusion"],
            )

    act_items = [
        ("aloha_transfer_act_h100", "h=100", (0, -18)),
        ("aloha_transfer_act_h50", "h=50", (-12, 11)),
        ("aloha_transfer_act_h25", "h=25", (-16, -13)),
        ("aloha_transfer_act_h10", "h=10", (14, -4)),
        ("aloha_transfer_act_h1_te001", "h=1+TE", (0, 14)),
    ]
    act_hz, act_sr, act_std, act_lbl, act_off = [], [], [], [], []
    for key, lbl, off in act_items:
        rec = load_json(study / f"{key}.json")
        if not rec:
            continue
        agg = rec["aggregate"]
        act_hz.append(agg["control_hz"]["mean"])
        act_sr.append(agg["success_rate"]["mean"] * 100.0)
        act_std.append(agg["success_rate"]["std"] * 100.0)
        act_lbl.append(lbl)
        act_off.append(off)
        summary["act_horizon"].append(
            {
                "key": key,
                "label": lbl,
                "sr_mean": act_sr[-1],
                "sr_std": act_std[-1],
                "hz": act_hz[-1],
                "p95_ms": agg["latency_p95_ms"]["mean"],
            }
        )

    if act_hz:
        # Sort by horizon order for connecting line (h10 -> h25 -> h50 -> h100), plot h1+TE as distinct marker
        chunk_idx = [i for i, lbl in enumerate(act_lbl) if "TE" not in lbl]
        te_idx = [i for i, lbl in enumerate(act_lbl) if "TE" in lbl]
        chunk_order = sorted(chunk_idx, key=lambda i: act_hz[i])
        ax2.errorbar(
            [act_hz[i] for i in chunk_order],
            [act_sr[i] for i in chunk_order],
            yerr=[act_std[i] for i in chunk_order],
            color=COLORS["act"],
            marker="o",
            linewidth=1.6,
            capsize=3,
            markersize=5.2,
            label="ALOHA Transfer ACT (chunk)",
        )
        for i in te_idx:
            ax2.errorbar(
                act_hz[i],
                act_sr[i],
                yerr=act_std[i],
                color=COLORS["act"],
                marker="*",
                markersize=8.5,
                capsize=3,
                linestyle="none",
                label="ALOHA ACT (h=1 + TE)",
            )
        for hz, sr, lbl, (dx, dy) in zip(act_hz, act_sr, act_lbl, act_off):
            ax2.annotate(
                lbl,
                (hz, sr),
                textcoords="offset points",
                xytext=(dx, dy),
                ha="center",
                fontsize=6.5,
                color=COLORS["act"],
            )

    ax2.set_xscale("log")
    ax2.set_xticks([6, 12, 25, 50, 100, 200])
    ax2.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_xlim(4.8, 250)
    ax2.set_xlabel("Effective Control Frequency (Hz, log scale)")
    ax2.set_ylabel("Closed-Loop Success Rate (%)")
    ax2.set_title("(b) Action Execution Horizon & Ensembling")
    ax2.set_ylim(-5, 108)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6)

    fig.tight_layout(w_pad=1.4)
    out = FIG_DIR / "fig2_latency_pareto.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")
    return summary


def fig3_libero_generalization() -> dict[str, Any]:
    """Fig 3: SmolVLA generalization across 4 LIBERO suites + ODE step ablation."""
    study = RESULTS_DIR / "libero_vla"
    summary: dict[str, Any] = {"suites": {}, "ode_ablation": []}

    suites = [
        ("libero_spatial", "Spatial"),
        ("libero_object", "Object"),
        ("libero_goal", "Goal"),
        ("libero_10", "Long (10)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw={"width_ratios": [1.25, 1.0]})

    names, means, stds, seed_dots = [], [], [], []
    for suite_key, label in suites:
        rec = load_json(study / f"smolvla_{suite_key}.json")
        if not rec:
            continue
        agg = rec["aggregate"]
        summary["suites"][suite_key] = agg
        names.append(label)
        means.append(agg["success_rate"]["mean"] * 100.0)
        stds.append(agg["success_rate"]["std"] * 100.0)
        seed_dots.append([s["success_rate"] * 100.0 for s in rec["seeds"]])

    x = np.arange(len(names))
    if names:
        bars = ax1.bar(
            x,
            means,
            yerr=stds,
            capsize=4,
            color=[COLORS["smolvla"], "#4daf4a", "#66c2a5", COLORS["accent"]][: len(names)],
            alpha=0.85,
            edgecolor="black",
            linewidth=0.6,
        )
        for idx, dots in enumerate(seed_dots):
            jitter = np.linspace(-0.16, 0.16, len(dots))
            ax1.scatter(idx + jitter, dots, color="black", s=16, zorder=5, alpha=0.7)
        for bar, m, s, dots in zip(bars, means, stds, seed_dots):
            top = max(m + s, max(dots))
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                top + 3.0,
                f"{m:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylabel("Closed-Loop Success Rate (%)")
    ax1.set_xlabel("LIBERO Generalization Suite (10 tasks each)")
    ax1.set_title("(a) SmolVLA (bf16) Across All 40 LIBERO Tasks")
    ax1.set_ylim(0, 114)

    ode_steps, ode_sr, ode_std, ode_p95, ode_hz = [], [], [], [], []
    for k in (2, 5, 10):
        rec = load_json(study / f"smolvla_spatial_ode{k}.json")
        if not rec:
            continue
        agg = rec["aggregate"]
        ode_steps.append(k)
        ode_sr.append(agg["success_rate"]["mean"] * 100.0)
        ode_std.append(agg["success_rate"]["std"] * 100.0)
        ode_p95.append(agg["latency_p95_ms"]["mean"])
        ode_hz.append(agg["control_hz"]["mean"])
        summary["ode_ablation"].append(
            {
                "num_steps": k,
                "sr_mean": ode_sr[-1],
                "sr_std": ode_std[-1],
                "p95_ms": ode_p95[-1],
                "hz": ode_hz[-1],
            }
        )

    if ode_steps:
        ax2_twin = ax2.twinx()
        ax2_twin.spines["top"].set_visible(False)
        l1 = ax2.errorbar(
            ode_steps,
            ode_sr,
            yerr=ode_std,
            color=COLORS["smolvla"],
            marker="o",
            linewidth=1.8,
            capsize=3.5,
            label="Success Rate (%)",
        )
        l2 = ax2_twin.plot(
            ode_steps,
            ode_p95,
            color=COLORS["purple"],
            marker="D",
            linestyle="--",
            linewidth=1.5,
            label="p95 Latency (ms)",
        )
        for k, hz, p95 in zip(ode_steps, ode_hz, ode_p95):
            ax2_twin.annotate(
                f"{hz:.0f} Hz",
                (k, p95),
                textcoords="offset points",
                xytext=(5 if k < 10 else -20, 7 if k < 10 else 8),
                fontsize=6.8,
                color=COLORS["purple"],
                fontweight="bold",
            )
        ax2.set_xticks(ode_steps)
        ax2.set_xlim(1.2, 10.8)
        ax2.set_xlabel("Flow-Matching ODE Steps ($K$)")
        ax2.set_ylabel("Success Rate (%)", color=COLORS["smolvla"])
        ax2_twin.set_ylabel("p95 Latency (ms)", color=COLORS["purple"])
        ax2.set_ylim(0, 110)
        ax2_twin.set_ylim(110, 385)
        ax2.set_title("(b) SmolVLA ODE Steps vs. Tail Latency")
        lines = [l1.lines[0], l2[0]]
        labels = ["Success Rate (%)", "p95 Latency (ms)"]
        ax2.legend(lines, labels, loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=1.4)
    out = FIG_DIR / "fig3_libero_generalization.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")
    return summary


def fig4_hardware_profile() -> dict[str, Any]:
    """Fig 4: Consumer 8 GB GPU resource envelope (Peak VRAM vs p50/p95 inference latency)."""
    candidates = [
        ("ACT (ALOHA, 52M)", RESULTS_DIR / "tier1_bimanual" / "aloha_insertion_act_h100.json", COLORS["act"]),
        ("Diffusion DDPM-100 (263M)", RESULTS_DIR / "latency_pareto" / "pusht_diff_ddpm100_h8.json", COLORS["ddpm"]),
        ("Diffusion DDIM-10 (263M)", RESULTS_DIR / "latency_pareto" / "pusht_diff_ddim10_h8.json", COLORS["diffusion"]),
        ("SmolVLA bf16 K=10 (450M)", RESULTS_DIR / "libero_vla" / "smolvla_libero_spatial.json", COLORS["smolvla"]),
        ("SmolVLA bf16 K=2 (450M)", RESULTS_DIR / "libero_vla" / "smolvla_spatial_ode2.json", "#66c2a5"),
    ]

    labels, vrams, p50s, p95s, clrs = [], [], [], [], []
    summary = []
    for lbl, path, clr in candidates:
        rec = load_json(path)
        if not rec:
            continue
        agg = rec["aggregate"]
        labels.append(lbl)
        vrams.append(agg["peak_vram_mb"]["mean"])
        p50s.append(agg["latency_p50_ms"]["mean"])
        p95s.append(agg["latency_p95_ms"]["mean"])
        clrs.append(clr)
        summary.append(
            {
                "label": lbl,
                "vram_mb": vrams[-1],
                "p50_ms": p50s[-1],
                "p95_ms": p95s[-1],
                "hz": agg["control_hz"]["mean"],
            }
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.75))
    y = np.arange(len(labels))
    if labels:
        bars1 = ax1.barh(y, [v / 1024.0 for v in vrams], color=clrs, alpha=0.88, edgecolor="black", linewidth=0.6)
        ax1.axvline(7.93, color="red", linestyle=":", linewidth=1.4, label="RTX 5070 Laptop (7.93 GB)")
        for bar, v in zip(bars1, vrams):
            ax1.text(v / 1024.0 + 0.14, bar.get_y() + bar.get_height() / 2, f"{v:.0f} MB", va="center", fontsize=7.2)
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels)
        ax1.set_xlabel("Peak Inference VRAM (GB)")
        ax1.set_xlim(0, 8.7)
        ax1.set_title("(a) Peak VRAM vs. 8 GB Limit")
        ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.7)

        h = 0.36
        ax2.barh(y - h / 2, p50s, height=h, color="#4c78a8", alpha=0.92, label="p50 (cached step)")
        ax2.barh(y + h / 2, p95s, height=h, color="#e45756", alpha=0.92, label="p95 (chunk replan)")
        for yi, p95 in zip(y, p95s):
            ax2.text(p95 * 1.12, yi + h / 2, f"{p95:.0f}ms", va="center", fontsize=6.8, color="#b22222")
        ax2.set_xscale("log")
        ax2.set_xlim(0.5, 4500)
        ax2.set_yticks(y)
        ax2.set_yticklabels(["" for _ in labels])
        ax2.set_xlabel("Per-Step Latency (ms, log scale)")
        ax2.set_title("(b) Median vs. Tail Latency")
        ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8)

    fig.tight_layout(w_pad=1.6)
    out = FIG_DIR / "fig4_hardware_profile.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")
    return {"models": summary}


def _extract_four_frames(video_path: Path) -> list[np.ndarray] | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 4:
        cap.release()
        return None
    indices = [0, total // 3, (2 * total) // 3, total - 1]
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            cap.release()
            return None
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def fig5_failure_filmstrips() -> dict[str, Any]:
    """Fig 5: Qualitative failure-mode filmstrips extracted from real saved failure MP4s."""
    rows_spec = [
        ("Tier-1 PushT (Diffusion)", Path("outputs/overnight_sweep/latency_pareto"), "PushT-v0"),
        ("Tier-1 ALOHA-Sim (ACT)", Path("outputs/overnight_sweep/tier1_bimanual"), "Aloha"),
        ("Tier-2 LIBERO (SmolVLA)", Path("outputs/overnight_sweep/libero_vla"), "libero"),
    ]

    picked: list[tuple[str, Path, list[np.ndarray]]] = []
    for row_label, root, token in rows_spec:
        if not root.exists():
            continue
        vids = sorted(root.rglob("videos/failures/*.mp4"))
        match = next((v for v in vids if token.lower() in v.name.lower()), vids[0] if vids else None)
        if match is None:
            continue
        frames = _extract_four_frames(match)
        if frames:
            picked.append((row_label, match, frames))

    if not picked:
        return {"rows": []}

    n_rows = len(picked)
    fig, axes = plt.subplots(n_rows, 4, figsize=(7.0, 1.8 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Start ($t=0\\%$)",
        "Approach ($t=33\\%$)",
        "Interaction ($t=66\\%$)",
        "Terminal Failure ($t=100\\%$)",
    ]
    meta_rows = []
    for r_idx, (row_label, vpath, frames) in enumerate(picked):
        meta_rows.append({"label": row_label, "video": str(vpath)})
        for c_idx, frame in enumerate(frames):
            ax = axes[r_idx, c_idx]
            ax.imshow(frame)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.5)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=8.5)
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=8.0, fontweight="bold")

    fig.tight_layout(w_pad=0.3, h_pad=0.4)
    out = FIG_DIR / "fig5_failure_filmstrips.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")
    return {"rows": meta_rows}


def main() -> None:
    report = {
        "fig1_data_efficiency": fig1_data_efficiency(),
        "fig2_latency_pareto": fig2_latency_pareto(),
        "fig3_libero_generalization": fig3_libero_generalization(),
        "fig4_hardware_profile": fig4_hardware_profile(),
        "fig5_failure_filmstrips": fig5_failure_filmstrips(),
    }
    out_json = RESULTS_DIR / "paper_metrics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote aggregated paper metrics to {out_json}")


if __name__ == "__main__":
    main()
