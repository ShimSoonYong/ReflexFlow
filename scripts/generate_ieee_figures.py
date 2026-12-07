#!/usr/bin/env python3
"""Generate 6 camera-ready vector PDF figures (+ PNG previews) for the 2-column IEEE paper."""

from __future__ import annotations

import json
from pathlib import Path

from robot_intel.env_paths import configure_local_env

configure_local_env()

import cv2
import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

matplotlib.use("Agg")

from robot_intel.coflow.inference import CoFlowInferConfig, select_coherent_chunk
from robot_intel.coflow.model import CoFlowPolicy

# IEEE publication typography & palette (colorblind-safe Okabe-Ito)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
        "font.size": 8.2,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    }
)

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_CYAN = "#56B4E9"
C_GRAY = "#555555"
C_DARK = "#1F2937"
C_RED = "#B91C1C"


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    pdf_path = fig_dir / f"{stem}.pdf"
    prev_dir = fig_dir / "preview"
    prev_dir.mkdir(parents=True, exist_ok=True)
    png_path = prev_dir / f"{stem}.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    print(f"  Saved {pdf_path} & {png_path}", flush=True)


def make_fig1_architecture(fig_dir: Path) -> None:
    """Clean 2-column IEEE system schematic of CoFlow / CoFlow-2R + CoFlow-PP + DA-CoFlow-Infer."""
    fig, ax = plt.subplots(figsize=(9.8, 3.30))
    ax.set_xlim(0, 122)
    ax.set_ylim(0, 41)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str, lw: float = 1.1) -> None:
        p = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_DARK)
            ax.text(x + w / 2, y + h * 0.29, sub, ha="center", va="center", fontsize=6.0, color="#374151", linespacing=1.22)
        else:
            ax.text(x + w / 2, y + h * 0.50, title, ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_DARK)

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = C_DARK, rad: float = 0.0) -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.15, shrinkA=1, shrinkB=1, connectionstyle=f"arc3,rad={rad}"),
        )

    stages = [
        (0.6, 1.0, 38.0, 38.8, "Stage 1: Coordinate & Motion Encoding", "#F0F7FC", C_BLUE),
        (40.6, 1.0, 39.8, 38.8, "Stage 2: Hybrid Flow & 2-Rectification", "#FEF6F0", C_ORANGE),
        (82.4, 1.0, 39.0, 38.8, "Stage 3: DA-CoFlow-Infer Sampling", "#EFFAF5", C_GREEN),
    ]
    for sx, sy, sw, sh, stitle, sfc, sec in stages:
        bg = patches.FancyBboxPatch(
            (sx, sy), sw, sh, boxstyle="round,pad=0.25,rounding_size=1.2",
            facecolor=sfc, edgecolor=sec, linewidth=1.05, linestyle="--", alpha=0.9,
        )
        ax.add_patch(bg)
        ax.text(sx + sw / 2, sy + sh - 2.1, stitle, ha="center", va="center", fontsize=7.4, fontweight="bold", color=sec)

    # Stage 1 blocks
    box(2.2, 25.5, 14.6, 9.2, "RGB History", "Frames $I_{t-1:t}$\nRandom Crop", "#FFFFFF", C_BLUE)
    box(19.2, 25.5, 17.8, 9.2, "GN-ResNet / Pyr", "L2 (11x11) + L3 (6x6)\nSpatialSoftmax 2D", "#DCEEFB", C_BLUE)
    box(2.2, 13.8, 14.6, 8.6, "Proprioception", "Joint/Agent State\n$s_{t-1:t} \\in \\mathbb{R}^{d_s}$", "#FFFFFF", C_BLUE)
    box(19.2, 13.8, 17.8, 8.6, "1st-Order Motion", "Keypoint & State Vel.\n$\\Delta p_t,\\ \\Delta s_t$", "#DCEEFB", C_BLUE)
    box(2.2, 2.6, 34.8, 7.8, "Compact Conditioning Tokens C", "CoFlow 22.1M (8 tok) | CoFlow-PP 5.68M", "#FFFFFF", C_BLUE, lw=1.25)

    arrow(17.2, 30.1, 18.8, 30.1, C_BLUE)
    arrow(28.1, 25.1, 28.1, 22.8, C_BLUE)
    arrow(17.2, 18.1, 18.8, 18.1, C_BLUE)
    arrow(9.5, 13.4, 12.6, 10.8, C_BLUE)
    arrow(28.1, 13.4, 25.6, 10.8, C_BLUE)

    # Stage 2 blocks
    box(42.2, 25.5, 17.8, 9.2, "Hybrid Flow Time", "$0.8\\,\\mathrm{LN}(0,1)+0.2\\,\\mathcal{U}(0,1)$\nZero $t=0$ Collapse", "#FFF0E5", C_ORANGE)
    box(61.8, 25.5, 17.0, 9.2, "OT Path & Reflow", "$x_t=(1-t)x_0 + t a_1$\nOpt. 2-Rectif. (CoFlow-2R)", "#FFFFFF", C_ORANGE)
    box(42.2, 13.5, 36.6, 9.0, "6-Layer AdaLN-Zero DiT-1D", "Self-Attn + Cross-Attn(C) + Time-Mod FFN\nGoal-Holding Tail Supervision (No Pad Mask)", "#FDE2CF", C_ORANGE, lw=1.25)
    box(42.2, 2.6, 36.6, 7.8, "Velocity-Consistent OT-CFM Objective", "$\\mathcal{L}=\\|v_\\theta - v^*\\|_2^2 + \\lambda_{\\mathrm{vel}}\\|\\Delta_\\tau v_\\theta - \\Delta_\\tau v^*\\|_2^2$", "#FFFFFF", C_ORANGE)

    arrow(60.3, 30.1, 61.5, 30.1, C_ORANGE)
    arrow(51.1, 25.1, 54.6, 22.9, C_ORANGE)
    arrow(70.3, 25.1, 66.2, 22.9, C_ORANGE)
    arrow(60.5, 13.1, 60.5, 10.8, C_ORANGE)
    arrow(37.4, 6.5, 41.8, 17.2, C_DARK, rad=-0.10)

    # Stage 3 blocks
    box(84.0, 25.5, 35.8, 9.2, "Single-Pass Cond / KV Broadcast", "Encode $C$ (or VLM KV) $1\\times \\rightarrow$ Batch $N$ Flows\n$K \\in \\{1,2,4\\}$ Steps (+0.5 to +2.0 ms)", "#D7F3E7", C_GREEN)
    box(84.0, 13.5, 35.8, 9.0, "Dispersion-Adaptive Energy $E_{\\mathrm{DA}}$", "Gate $\\gamma(\\sigma_N) = \\sigma(k(\\sigma_N - \\tau_d))$\n$E_{\\mathrm{DA}} = w_{\\mathrm{ov}}\\mathcal{E}_{\\mathrm{ov}} + \\gamma w_c \\mathcal{E}_{\\mathrm{cons}} + w_j \\mathcal{E}_{\\mathrm{jerk}}$", "#FFFFFF", C_GREEN, lw=1.25)
    box(84.0, 2.6, 35.8, 7.8, "Executed Coherent Action Chunk", "$a^* = \\arg\\min_n E_{\\mathrm{DA}}(\\hat{a}^{(n)})$, Exec $[0:h]$, Cache $[h:H]$", "#D7F3E7", C_GREEN)

    arrow(79.2, 18.0, 83.6, 28.5, C_DARK, rad=0.10)
    arrow(101.9, 25.1, 101.9, 22.9, C_GREEN)
    arrow(101.9, 13.1, 101.9, 10.8, C_GREEN)

    _save_fig(fig, fig_dir, "fig1_architecture")


def make_fig2_scaling_pareto(stats: dict, fig_dir: Path) -> None:
    """2-panel figure: (a) PushT Data-Efficiency Scaling, (b) Real-Time Deployment Pareto Frontier."""
    sota = stats["sota"]
    v2 = stats["sota_v2"]
    hil = stats["hil_stress"]
    base = stats["baselines"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.10), gridspec_kw={"width_ratios": [1.0, 1.18]})

    # --- Panel (a): Data-Efficiency Scaling ---
    x_pos = np.array([0, 1, 2])
    fracs = ["10%\n(20 eps)", "25%\n(51 eps)", "100%\n(206 eps)"]

    act_sr = [base["pusht_act_d10pct"]["sr_mean"], base["pusht_act_d25pct"]["sr_mean"], base["pusht_act_d100pct"]["sr_mean"]]
    act_sd = [base["pusht_act_d10pct"]["sr_std"], base["pusht_act_d25pct"]["sr_std"], base["pusht_act_d100pct"]["sr_std"]]

    dif_sr = [base["pusht_diffusion_d10pct"]["sr_mean"], base["pusht_diffusion_d25pct"]["sr_mean"], base["pusht_diffusion_d100pct"]["sr_mean"]]
    dif_sd = [base["pusht_diffusion_d10pct"]["sr_std"], base["pusht_diffusion_d25pct"]["sr_std"], base["pusht_diffusion_d100pct"]["sr_std"]]

    cf_n1_sr = [sota["pusht_coflow_d10pct__mid4_N1"]["sr_mean"], sota["pusht_coflow_d25pct__mid4_N1"]["sr_mean"], sota["pusht_coflow_d100pct__mid4_N1"]["sr_mean"]]
    cf_n1_sd = [sota["pusht_coflow_d10pct__mid4_N1"]["sr_std"], sota["pusht_coflow_d25pct__mid4_N1"]["sr_std"], sota["pusht_coflow_d100pct__mid4_N1"]["sr_std"]]

    cf_n8_sr = [sota["pusht_coflow_d10pct__mid4_N8"]["sr_mean"], sota["pusht_coflow_d25pct__mid4_N8"]["sr_mean"], sota["pusht_coflow_d100pct__eul1_N8"]["sr_mean"]]
    cf_n8_sd = [sota["pusht_coflow_d10pct__mid4_N8"]["sr_std"], sota["pusht_coflow_d25pct__mid4_N8"]["sr_std"], sota["pusht_coflow_d100pct__eul1_N8"]["sr_std"]]

    ax1.errorbar(x_pos - 0.04, cf_n1_sr, yerr=cf_n1_sd, marker="o", lw=1.9, ms=5.0, capsize=2.8, color=C_BLUE, label="CoFlow 22.1M (Mid-4, N=1)")
    ax1.errorbar(x_pos + 0.04, cf_n8_sr, yerr=cf_n8_sd, marker="s", lw=1.6, ms=4.6, capsize=2.8, linestyle="--", color=C_GREEN, label="CoFlow + CoFlow-Infer (N=8)")
    ax1.errorbar(x_pos, act_sr, yerr=act_sd, marker="^", lw=1.5, ms=4.6, capsize=2.8, color=C_ORANGE, label="ACT 51.6M (Compute-Matched)")
    ax1.errorbar(x_pos, dif_sr, yerr=dif_sd, marker="v", lw=1.5, ms=4.6, capsize=2.8, color=C_PURPLE, label="Diffusion 263M (Compute-Matched)")
    ax1.scatter([2.16], [sota["abl_coflow_pp_5m__mid4_N8"]["sr_mean"]], marker="*", s=95, color=C_YELLOW, edgecolor=C_DARK, linewidth=0.6, zorder=6, label="CoFlow-PP 5.68M (No Pretrain)")

    hub_sr = v2["hp_diff_ddim10_DA_N8"]["sr_mean"]
    ax1.axhline(hub_sr, color=C_CYAN, linestyle="-.", lw=1.15)
    ax1.text(2.36, hub_sr + 1.5, f"Hub DDIM-10+DA-CF ({hub_sr:.1f}%)", ha="right", fontsize=5.5, color=C_BLUE, fontweight="bold")
    hub_ref = base["pusht_diffusion_pretrained_ref"]["sr_mean"]
    ax1.axhline(hub_ref, color=C_GRAY, linestyle=":", lw=1.1)
    ax1.text(2.36, hub_ref + 1.3, f"Hub DDIM-25 ({hub_ref:.1f}%)", ha="right", fontsize=5.5, color=C_GRAY)

    ax1.annotate("4x Data Efficiency:\n28.0% @ 25% > 8.9% @ 100%", xy=(1.04, 27.5), xytext=(0.92, 13.0),
                 fontsize=6.0, color=C_DARK, bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF0", ec=C_GREEN, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9))

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(fracs)
    ax1.set_ylabel("PushT Closed-Loop Success Rate (%)")
    ax1.set_ylim(-3, 98)
    ax1.set_xlim(-0.25, 2.40)
    ax1.set_title("(a) PushT Data-Efficiency Scaling (3 Seeds)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=5.4)

    # --- Panel (b): Deployment Pareto Frontier (MaxR vs Control Hz, bubble ~ VRAM) ---
    pts = [
        ("Hub DDPM-100", base["pusht_diff_ddpm100_h8"]["hz_mean"], base["pusht_diff_ddpm100_h8"]["maxr_mean"], 1093.2, C_PURPLE, "D", (6.5, 0.865)),
        ("Hub DDIM-25", base["pusht_diff_ddim25_h8"]["hz_mean"], base["pusht_diff_ddim25_h8"]["maxr_mean"], 1093.2, C_PURPLE, "D", (19.0, 0.835)),
        ("Hub DDIM-10\n+DA-CF (74.0%)", v2["hp_diff_ddim10_DA_N8"]["hz_mean"], v2["hp_diff_ddim10_DA_N8"]["maxr_mean"], 1101.1, C_CYAN, "P", (12.0, 1.032)),
        ("CoFlow Mid-4\n(N=4, 118 MB)", sota["pusht_coflow_d100pct__mid4_N4"]["hz_mean"], sota["pusht_coflow_d100pct__mid4_N4"]["maxr_mean"], 118.3, C_BLUE, "o", (88.0, 1.032)),
        ("CoFlow 1-NFE\n(511 Hz, 96 MB)", v2["s1_40k__eul1_N1"]["hz_mean"], v2["s1_40k__eul1_N1"]["maxr_mean"], 95.5, C_GREEN, "s", (360.0, 0.855)),
        ("CoFlow-2R CPU\n(720 Hz, 0 GPU)", hil["coflow2r_eul1_N1_cpu_edge__clean_nominal"]["hz_mean"], hil["coflow2r_eul1_N1_cpu_edge__clean_nominal"]["maxr_mean"], 88.0, C_RED, "H", (540.0, 1.045)),
        ("CoFlow-PP 5.68M\n(206 Hz, 55 MB)", sota["abl_coflow_pp_5m__mid4_N8"]["hz_mean"], sota["abl_coflow_pp_5m__mid4_N8"]["maxr_mean"], 55.4, C_YELLOW, "*", (110.0, 0.785)),
        ("ACT (16m)", base["pusht_act_d100pct"]["hz_mean"], base["pusht_act_d100pct"]["maxr_mean"], 231.5, C_ORANGE, "^", (420.0, 0.715)),
        ("Diff (16m)", base["pusht_diffusion_d100pct"]["hz_mean"], base["pusht_diffusion_d100pct"]["maxr_mean"], 1093.3, C_GRAY, "v", (8.0, 0.690)),
    ]

    for lbl, hz, mr, vr, col, mk, (tx, ty) in pts:
        sz = max(36.0, vr * 0.135)
        ax2.scatter([hz], [mr], s=sz, color=col, marker=mk, alpha=0.88, edgecolor=C_DARK, linewidth=0.7, zorder=5)
        ax2.annotate(
            lbl, xy=(hz, mr), xytext=(tx, ty), fontsize=5.8, color=C_DARK,
            fontweight="bold" if ("CoFlow" in lbl or "DA-CF" in lbl) else "normal",
            ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.65, shrinkA=1, shrinkB=4),
        )

    p_hz = [
        v2["hp_diff_ddim10_DA_N8"]["hz_mean"],
        sota["pusht_coflow_d100pct__mid4_N4"]["hz_mean"],
        v2["s1_40k__eul1_N1"]["hz_mean"],
        hil["coflow2r_eul1_N1_cpu_edge__clean_nominal"]["hz_mean"],
    ]
    p_mr = [
        v2["hp_diff_ddim10_DA_N8"]["maxr_mean"],
        sota["pusht_coflow_d100pct__mid4_N4"]["maxr_mean"],
        v2["s1_40k__eul1_N1"]["maxr_mean"],
        hil["coflow2r_eul1_N1_cpu_edge__clean_nominal"]["maxr_mean"],
    ]
    ax2.plot(p_hz, p_mr, color=C_BLUE, linestyle="--", lw=1.1, alpha=0.65, zorder=3)

    ax2.set_xscale("log")
    ax2.set_xlim(3.2, 1700)
    ax2.set_ylim(0.55, 1.095)
    ax2.set_xlabel("Closed-Loop Control Frequency (Hz, log scale)")
    ax2.set_ylabel("Mean Max Target Coverage (MaxR)")
    ax2.set_title("(b) Real-Time Pareto Frontier (Area $\\propto$ VRAM)")
    ax2.text(1450, 0.575, "Bubble area $\\propto$ VRAM\nCPU Edge: 0 MB GPU | CoFlow-PP: 55 MB\nCoFlow: 96 MB | Hub Diff: 1093 MB",
             ha="right", va="bottom", fontsize=5.6, color=C_GRAY,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F9FAFB", ec="#D1D5DB", lw=0.6))

    fig.tight_layout(w_pad=1.6)
    _save_fig(fig, fig_dir, "fig2_pusht_scaling_pareto")


def make_fig3_fast_baselines_ablations(stats: dict, fig_dir: Path) -> None:
    """2-panel figure: (a) Head-to-Head Fast 1-Step Baselines (K=1,2,4), (b) Component Ablations."""
    sota = stats["sota"]
    v2 = stats["sota_v2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.20), gridspec_kw={"width_ratios": [1.08, 1.18]})

    # --- Panel (a): Head-to-Head Fast Baselines (same 22.1M backbone, 20k steps, 3 seeds) ---
    ks = np.array([0, 1, 2])
    k_labels = ["K=1 Step\n(~500 Hz)", "K=2 Steps\n(~350 Hz)", "K=4 Steps\n(~220 Hz)"]

    # CoFlow (20k: Eul1, Mid2 [4 NFE / 2 steps], Mid4; plus 40k/2R markers at K=1)
    cf_sr = [
        sota["pusht_coflow_d100pct__eul1_N1"]["sr_mean"],
        sota["pusht_coflow_d100pct__mid2_N1"]["sr_mean"],
        sota["pusht_coflow_d100pct__mid4_N1"]["sr_mean"],
    ]
    cf_sd = [
        sota["pusht_coflow_d100pct__eul1_N1"]["sr_std"],
        sota["pusht_coflow_d100pct__mid2_N1"]["sr_std"],
        sota["pusht_coflow_d100pct__mid4_N1"]["sr_std"],
    ]
    fp_sr = [v2[f"baseline_flowpolicy__K{k}"]["sr_mean"] for k in (1, 2, 4)]
    fp_sd = [v2[f"baseline_flowpolicy__K{k}"]["sr_std"] for k in (1, 2, 4)]
    sc_sr = [v2[f"baseline_shortcut__K{k}"]["sr_mean"] for k in (1, 2, 4)]
    sc_sd = [v2[f"baseline_shortcut__K{k}"]["sr_std"] for k in (1, 2, 4)]
    cm_sr = [v2[f"baseline_consistency__K{k}"]["sr_mean"] for k in (1, 2, 4)]
    cm_sd = [v2[f"baseline_consistency__K{k}"]["sr_std"] for k in (1, 2, 4)]

    w = 0.19
    ax1.bar(ks - 1.5 * w, cf_sr, width=w, yerr=cf_sd, capsize=2.0, color=C_BLUE, edgecolor=C_DARK, lw=0.45, label="CoFlow (Ours, 20k)")
    ax1.bar(ks - 0.5 * w, sc_sr, width=w, yerr=sc_sd, capsize=2.0, color=C_ORANGE, edgecolor=C_DARK, lw=0.45, label="ShortcutPolicy (ICLR'25)")
    ax1.bar(ks + 0.5 * w, fp_sr, width=w, yerr=fp_sd, capsize=2.0, color=C_GREEN, edgecolor=C_DARK, lw=0.45, label="FlowPolicy (AAAI'25)")
    ax1.bar(ks + 1.5 * w, cm_sr, width=w, yerr=cm_sd, capsize=2.0, color=C_PURPLE, edgecolor=C_DARK, lw=0.45, label="ConsistencyPolicy (iCT)")

    # Annotate exact K=1 values cleanly
    k1_vals = [(ks[0] - 1.5 * w, cf_sr[0], cf_sd[0], True),
               (ks[0] - 0.5 * w, sc_sr[0], sc_sd[0], False),
               (ks[0] + 0.5 * w, fp_sr[0], fp_sd[0], False),
               (ks[0] + 1.5 * w, cm_sr[0], cm_sd[0], False)]
    for x_i, val, sd, bold in k1_vals:
        ax1.text(x_i, val + sd + 1.4, f"{val:.0f}%", ha="center", va="bottom", fontsize=5.8,
                 fontweight="bold" if bold else "normal", color=C_BLUE if bold else C_DARK)

    ax1.annotate("+16.7 pp vs FlowPolicy (p=.005)\n+46.7 pp vs iCT (p=.0001)",
                 xy=(ks[0] - 1.5 * w, cf_sr[0] + cf_sd[0] + 5.0), xytext=(0.45, 72.5),
                 ha="center", fontsize=5.8, color=C_DARK,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec=C_BLUE, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85))

    ax1.set_xticks(ks)
    ax1.set_xticklabels(k_labels)
    ax1.set_ylim(0, 84)
    ax1.set_ylabel("PushT Closed-Loop Success Rate (%)")
    ax1.set_title("(a) Backbone-Matched Fast Baselines (22.1M, 3 Seeds)", pad=32)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, frameon=True, framealpha=0.95, fontsize=5.8)

    # --- Panel (b): Component Ablations (10k, 3 seeds) ---
    labels = [
        "Full CoFlow (10k)",
        "w/o SpatialSoftmax",
        "w/o Velocity Loss",
        "w/o Goal-Hold Tail",
        "Pure Uniform t",
        "Pure LogitNormal",
        "w/o Motion Tokens",
    ]
    keys = [
        "abl_full_10k",
        "abl_no_spatial_softmax",
        "abl_no_vel_loss",
        "abl_mask_padding",
        "abl_uniform_time",
        "abl_pure_logit_normal",
        "abl_no_motion_tokens",
    ]
    eul1_sr = [sota[f"{k}__eul1_N1"]["sr_mean"] for k in keys]
    eul1_sd = [sota[f"{k}__eul1_N1"]["sr_std"] for k in keys]
    mid4_sr = [sota[f"{k}__mid4_N1"]["sr_mean"] for k in keys]
    mid4_sd = [sota[f"{k}__mid4_N1"]["sr_std"] for k in keys]

    y = np.arange(len(labels))
    h = 0.36
    ax2.barh(y - h / 2, eul1_sr, height=h, xerr=eul1_sd, capsize=2.0, color=C_BLUE, alpha=0.92, label="1-NFE Euler (~527 Hz)")
    ax2.barh(y + h / 2, mid4_sr, height=h, xerr=mid4_sd, capsize=2.0, color=C_ORANGE, alpha=0.85, label="4-Step Midpoint (~132 Hz)")

    ax2.text(2.0, 5 - h / 2, "0.0% (t=0 Collapse)", va="center", ha="left", fontsize=6.1, fontweight="bold", color=C_RED)
    for idx in range(len(labels)):
        if idx != 5:
            ax2.text(eul1_sr[idx] + eul1_sd[idx] + 1.2, idx - h / 2, f"{eul1_sr[idx]:.1f}%", va="center", fontsize=5.8, color=C_DARK)

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 82)
    ax2.set_xlabel("PushT Closed-Loop Success Rate (%)")
    ax2.set_title("(b) Compute-Matched Component Ablations (10k)", pad=32)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, frameon=True, framealpha=0.95, fontsize=5.8)

    fig.tight_layout(w_pad=1.6)
    _save_fig(fig, fig_dir, "fig3_fast_baselines_ablations")


def make_fig4_aloha_libero40(stats: dict, fig_dir: Path) -> None:
    """2-panel figure: (a) Bimanual 14-DoF ALOHA (120p & 240p vs ACT & RTC), (b) Full LIBERO-40 DA-CoFlow vs RTC."""
    sota = stats["sota"]
    v2 = stats["sota_v2"]
    lib = stats["libero40_macro"]
    base = stats["baselines"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.10), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Panel (a): Bimanual 14-DoF ALOHA Insertion ---
    a_labels = [
        "Hub ACT\nh50\n(480p)",
        "Hub ACT\nh100\n(480p)",
        "CoFlow\n120p\nN=1",
        "CoFlow\n240p\nN=1",
        "CoFlow\n240p\nRTC",
        "CoFlow\n240p\nDA-N8",
    ]
    a_rows = [
        base["aloha_insertion_act_h50"],
        base["aloha_insertion_act_h100"],
        sota["aloha_insertion_coflow__mid4_h50_N1"],
        v2["aloha_240p__mid4_h50_N1"],
        v2["aloha_240p__mid4_h50_RTC"],
        v2["aloha_240p__mid4_h50_DA_N8"],
    ]
    sr = [r["sr_mean"] for r in a_rows]
    sd = [r["sr_std"] for r in a_rows]
    mr = [r["maxr_mean"] / 4.0 * 100.0 for r in a_rows]
    hzs = [r["hz_mean"] for r in a_rows]

    x = np.arange(len(a_labels))
    w = 0.36
    cols = [C_GRAY, C_ORANGE, C_CYAN, C_BLUE, C_PURPLE, C_GREEN]
    ax1.bar(x - w / 2, sr, width=w, yerr=sd, capsize=2.2, color=cols, alpha=0.92, edgecolor=C_DARK, lw=0.45, label="Success Rate (%)")
    ax1.bar(x + w / 2, mr, width=w, color=cols, alpha=0.34, edgecolor=C_DARK, lw=0.55, hatch="//", label="Stage Progress (MaxR/4, %)")

    for i, (s_v, h_v) in enumerate(zip(sr, hzs)):
        ax1.text(i - w / 2, s_v + sd[i] + 1.4, f"{s_v:.1f}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold" if i in (2, 5) else "normal")
        ax1.text(i, 71.5, f"{h_v:.0f}Hz", ha="center", va="center", fontsize=5.4, color=C_BLUE if i >= 2 else C_GRAY,
                 bbox=dict(boxstyle="round,pad=0.14", fc="#F3F4F6", ec="none"))

    ax1.set_xticks(x)
    ax1.set_xticklabels(a_labels, fontsize=6.0)
    ax1.set_ylim(0, 86)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("(a) Bimanual 14-DoF AlohaInsertion (3 Seeds)")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=5.8)

    # --- Panel (b): Full LIBERO-40 (4 suites + Macro-Avg, 240 eps/method) ---
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    s_names = ["Spatial\n(10)", "Object\n(10)", "Goal\n(10)", "LIBERO-10\n(Long)", "Macro\n(40 Tasks)"]

    n1_vals = [v2[f"vla_K2_h25_N1__{s}"]["sr_mean"] for s in suites] + [lib["vla_K2_h25_N1"]["sr_mean"]]
    da_vals = [v2[f"vla_K2_h25_DA_N4__{s}"]["sr_mean"] for s in suites] + [lib["vla_K2_h25_DA_N4"]["sr_mean"]]
    rtc_vals = [v2[f"vla_K2_h25_RTC__{s}"]["sr_mean"] for s in suites] + [lib["vla_K2_h25_RTC"]["sr_mean"]]

    xl = np.arange(len(s_names))
    wl = 0.25
    ax2.bar(xl - wl, n1_vals, width=wl, color=C_GRAY, alpha=0.86, edgecolor=C_DARK, lw=0.45, label="Baseline N=1 (73.8%)")
    ax2.bar(xl, da_vals, width=wl, color=C_GREEN, alpha=0.92, edgecolor=C_DARK, lw=0.45, label="DA-CoFlow-Infer N=4 (74.2%)")
    ax2.bar(xl + wl, rtc_vals, width=wl, color=C_ORANGE, alpha=0.88, edgecolor=C_DARK, lw=0.45, label="RTC Inpainting (69.6%)")

    for i in range(len(s_names)):
        ax2.text(xl[i], da_vals[i] + 1.5, f"{da_vals[i]:.1f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_GREEN)
    ax2.text(xl[3] + wl, rtc_vals[3] + 1.5, f"{rtc_vals[3]:.0f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_RED)
    ax2.text(xl[4] + wl, rtc_vals[4] + 1.5, f"{rtc_vals[4]:.1f}", ha="center", va="bottom", fontsize=5.5, color=C_ORANGE)

    ax2.axvline(3.5, color="#9CA3AF", linestyle="--", lw=0.9)
    ax2.annotate("RTC Stale-Prefix\nCollapse (-13.3 pp)", xy=(3 + wl, 56.5), xytext=(2.25, 42.0),
                 ha="center", fontsize=5.7, color=C_RED, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.20", fc="#FEF2F2", ec=C_RED, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85))

    ax2.set_xticks(xl)
    ax2.set_xticklabels(s_names, fontsize=6.1)
    ax2.set_ylim(25, 102)
    ax2.set_ylabel("Closed-Loop Success Rate (%)")
    ax2.set_title("(b) Full LIBERO-40: SmolVLA 450M (240 Eps/Method)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=5.7)

    fig.tight_layout(w_pad=1.5)
    _save_fig(fig, fig_dir, "fig4_aloha_libero40_rtc")


def make_fig5_sim2real_hil(stats: dict, fig_dir: Path) -> None:
    """2-panel figure: (a) Sim-to-Real HIL Stress Profiles, (b) Real-Time 50/100Hz Deadline Compliance & CPU Edge."""
    hil = stats["hil_stress"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.05), gridspec_kw={"width_ratios": [1.28, 1.0]})

    # --- Panel (a): 5 HIL Stress Profiles ---
    profs = ["clean_nominal", "delay_1step", "delay_2step", "visual_sensor_noise", "combined_hil_stress"]
    p_labels = ["Clean\nNominal", "Delay\n1-Step", "Delay\n2-Step", "Visual\nNoise", "Combined\nHIL Stress"]

    m_specs = [
        ("coflow2r_eul1_DA_N8_gpu", "1-NFE + DA-CF (N=8)", C_GREEN, "o", "-"),
        ("coflow2r_eul1_N1_gpu", "1-NFE Plain (N=1)", C_BLUE, "s", "--"),
        ("coflow2r_mid4_DA_N8_gpu", "Mid-4 + DA-CF (N=8)", C_CYAN, "^", "-."),
        ("coflow2r_mid4_RTC_gpu", "Mid-4 + RTC", C_ORANGE, "v", ":"),
    ]
    xp = np.arange(len(profs))
    for prefix, lbl, col, mk, ls in m_specs:
        ys = [hil[f"{prefix}__{p}"]["sr_mean"] for p in profs]
        ax1.plot(xp, ys, marker=mk, lw=1.85, ms=5.2, linestyle=ls, color=col, label=lbl)

    ax1.annotate("+15.5 pp vs RTC\n(p=0.055)", xy=(3, hil["coflow2r_eul1_DA_N8_gpu__visual_sensor_noise"]["sr_mean"]),
                 xytext=(2.35, 67.5), ha="center", fontsize=5.8, color=C_GREEN, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.20", fc="#EFFAF5", ec=C_GREEN, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.85))
    ax1.annotate("+10.0 pp vs RTC", xy=(2, hil["coflow2r_eul1_DA_N8_gpu__delay_2step"]["sr_mean"]),
                 xytext=(1.15, 34.5), ha="center", fontsize=5.7, color=C_DARK,
                 bbox=dict(boxstyle="round,pad=0.18", fc="#FFFDF0", ec=C_ORANGE, lw=0.65),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8))

    ax1.set_xticks(xp)
    ax1.set_xticklabels(p_labels, fontsize=6.4)
    ax1.set_ylim(18, 75)
    ax1.set_ylabel("Closed-Loop Success Rate (%)")
    ax1.set_title("(a) Sim-to-Real HIL Perturbation Robustness (3 Seeds)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=5.6, ncol=2)

    # --- Panel (b): 50Hz & 100Hz Real-Time Deadline Compliance ---
    d_rows = [
        ("CPU-Edge 1-NFE\n(720 Hz, 10.9ms)", hil["coflow2r_eul1_N1_cpu_edge__clean_nominal"]),
        ("GPU 1-NFE N=1\n(524 Hz, 15.6ms)", hil["coflow2r_eul1_N1_gpu__combined_hil_stress"]),
        ("GPU 1-NFE DA-N8\n(476 Hz, 17.0ms)", hil["coflow2r_eul1_DA_N8_gpu__combined_hil_stress"]),
        ("GPU Mid-4 RTC\n(130 Hz, 66.6ms)", hil["coflow2r_mid4_RTC_gpu__combined_hil_stress"]),
        ("GPU Mid-4 DA-N8\n(117 Hz, 74.5ms)", hil["coflow2r_mid4_DA_N8_gpu__combined_hil_stress"]),
    ]
    yd = np.arange(len(d_rows))
    c50 = [r["deadline_50hz_pct"] for _, r in d_rows]
    c100 = [r["deadline_100hz_pct"] for _, r in d_rows]
    bh = 0.36
    ax2.barh(yd - bh / 2, c50, height=bh, color=C_BLUE, alpha=0.92, label="50 Hz Deadline (<=20 ms)")
    ax2.barh(yd + bh / 2, c100, height=bh, color=C_YELLOW, alpha=0.88, label="100 Hz Deadline (<=10 ms)")

    for i, (v50, v100) in enumerate(zip(c50, c100)):
        ax2.text(v50 + 0.5, i - bh / 2, f"{v50:.1f}%", va="center", ha="left", fontsize=5.8, fontweight="bold" if i < 3 else "normal", color=C_DARK)
        ax2.text(v100 + 0.5, i + bh / 2, f"{v100:.1f}%", va="center", ha="left", fontsize=5.6, color="#6B7280")

    ax2.set_yticks(yd)
    ax2.set_yticklabels([lbl for lbl, _ in d_rows], fontsize=6.1)
    ax2.invert_yaxis()
    ax2.set_xlim(78, 108.5)
    ax2.set_xlabel("Control-Step Deadline Compliance (%)")
    ax2.set_title("(b) Hard Real-Time & CPU-Edge Deadlines")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=5.7)

    fig.tight_layout(w_pad=1.6)
    _save_fig(fig, fig_dir, "fig5_sim2real_hil_stress")


def make_fig6_qualitative_keypoints(fig_dir: Path) -> None:
    """4-panel real qualitative figure: PushT rollout + N=8 flows & High-Res 240x320 ALOHA keypoints."""
    from lerobot.envs import close_envs, make_env, make_env_config

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pusht_pol = CoFlowPolicy.from_pretrained("outputs/sota/pusht_coflow_d100pct/seed_42/ema_checkpoint", device=device)
    infer_cfg = CoFlowInferConfig(
        num_candidates=8, h_nom=8, h_min=8, h_max=8, adaptive_horizon=False,
        overlap_weight=1.0, jerk_weight=0.05, consensus_weight=0.5, blend_steps=0,
        dispersion_adaptive=True, disp_gate_center=0.025, num_steps=4, solver="midpoint",
    )
    env_cfg = make_env_config("pusht", task="PushT-v0")
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    _, group = next(iter(envs.items()))
    _, env = next(iter(group.items()))

    best_snaps: list[dict] = []
    try:
        for ep_seed in range(42, 65):
            torch.manual_seed(ep_seed)
            obs, _ = env.reset(seed=[ep_seed])
            img_hist: list[torch.Tensor] = []
            st_hist: list[torch.Tensor] = []
            prev_ov = None
            act_q: list[np.ndarray] = []
            snaps: list[dict] = []
            max_r = 0.0
            for step in range(280):
                raw_img = obs["observation.image"][0] if "observation.image" in obs else obs["pixels"][0]
                if raw_img.shape[0] == 3 and raw_img.shape[2] != 3:
                    raw_img = np.transpose(raw_img, (1, 2, 0))
                img_t = torch.from_numpy(np.ascontiguousarray(raw_img)).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32)
                if img_t.max() > 1.5:
                    img_t = img_t / 255.0
                raw_state = obs.get("observation.state", obs.get("agent_pos"))
                st_t = torch.from_numpy(np.asarray(raw_state[0], dtype=np.float32)).unsqueeze(0).to(device)
                if not img_hist:
                    img_hist, st_hist = [img_t, img_t], [st_t, st_t]
                else:
                    img_hist, st_hist = [img_hist[-1], img_t], [st_hist[-1], st_t]

                if not act_q:
                    imgs_seq = torch.stack(img_hist, dim=1)
                    st_seq = torch.stack(st_hist, dim=1)
                    cands_raw = pusht_pol.sample_candidates(imgs_seq, st_seq, num_candidates=8, num_steps=4, solver="midpoint")
                    cands_norm = pusht_pol.normalize_action(cands_raw)
                    chosen_norm, exec_h, _ = select_coherent_chunk(cands_norm, prev_ov, infer_cfg)
                    chosen_raw = pusht_pol.unnormalize_action(chosen_norm)
                    prev_ov = chosen_norm[exec_h:].detach().clone()

                    imgs_norm = pusht_pol._preprocess_images(imgs_seq[:, -1:], training=False).squeeze(1)
                    kp2, kp3 = pusht_pol.vision_encoder.extract_keypoints(imgs_norm)
                    snaps.append(
                        {
                            "step": step,
                            "frame": raw_img.copy(),
                            "cands": cands_raw.cpu().numpy(),
                            "chosen": chosen_raw.cpu().numpy(),
                            "kp2": kp2[0].cpu().numpy(),
                            "kp3": kp3[0].cpu().numpy(),
                            "reward": 0.0,
                        }
                    )
                    for k in range(exec_h):
                        act_q.append(chosen_raw[k : k + 1].cpu().numpy())

                obs, rew, term, trunc, _ = env.step(act_q.pop(0))
                rv = float(rew[0])
                snaps[-1]["reward"] = max(snaps[-1]["reward"], rv)
                if rv > max_r:
                    max_r = rv
                if bool(term[0] or trunc[0]):
                    break
            if max_r >= 0.999 and len(snaps) >= 6:
                best_snaps = snaps
                print(f"  Captured successful PushT rollout on seed={ep_seed} (steps={step}, max_r={max_r:.3f})", flush=True)
                break
    finally:
        close_envs(envs)

    assert best_snaps
    picks = [best_snaps[0], best_snaps[len(best_snaps) // 2], best_snaps[-1]]
    titles = [
        f"(a) PushT Approach (t={picks[0]['step']})",
        f"(b) Contact Push (t={picks[1]['step']})",
        f"(c) Goal Lock (t={picks[2]['step']}, R={picks[2]['reward']:.2f})",
    ]

    # --- Capture 1 High-Res 240x320 ALOHA Insertion frame + learned keypoints ---
    aloha_ckpt = Path("outputs/sota_v2/aloha_240p_coflow/seed_42/ema_checkpoint")
    use_hires = aloha_ckpt.exists()
    if not use_hires:
        aloha_ckpt = Path("outputs/sota/aloha_insertion_coflow/seed_42/ema_checkpoint")
    aloha_pol = CoFlowPolicy.from_pretrained(aloha_ckpt, device=device)
    res_hw = (240, 320) if use_hires else (120, 160)
    crop_hw = (216, 288) if use_hires else (108, 144)

    a_cfg = make_env_config("aloha", task="AlohaInsertion-v0")
    a_envs = make_env(a_cfg, n_envs=1, use_async_envs=False)
    _, a_group = next(iter(a_envs.items()))
    _, a_env = next(iter(a_group.items()))
    try:
        a_obs, _ = a_env.reset(seed=[42])
        a_img_hist: list[torch.Tensor] = []
        a_st_hist: list[torch.Tensor] = []
        a_act_q: list[np.ndarray] = []
        a_snap = None
        for step in range(130):
            if "observation.images.top" in a_obs:
                raw_a = a_obs["observation.images.top"][0]
            else:
                px = a_obs["pixels"]
                raw_a = px["top"][0] if isinstance(px, dict) else px[0]
            if raw_a.shape[0] == 3 and raw_a.shape[2] != 3:
                raw_a = np.transpose(raw_a, (1, 2, 0))
            res_a = cv2.resize(raw_a, (res_hw[1], res_hw[0]), interpolation=cv2.INTER_AREA)
            img_t = torch.from_numpy(np.ascontiguousarray(res_a)).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32)
            if img_t.max() > 1.5:
                img_t = img_t / 255.0
            a_state = a_obs.get("observation.state", a_obs.get("agent_pos"))
            st_t = torch.from_numpy(np.asarray(a_state[0], dtype=np.float32)).unsqueeze(0).to(device)
            if not a_img_hist:
                a_img_hist, a_st_hist = [img_t, img_t], [st_t, st_t]
            else:
                a_img_hist, a_st_hist = [a_img_hist[-1], img_t], [a_st_hist[-1], st_t]
            if not a_act_q:
                imgs_seq = torch.stack(a_img_hist, dim=1)
                st_seq = torch.stack(a_st_hist, dim=1)
                cands = aloha_pol.sample_candidates(imgs_seq, st_seq, num_candidates=1, num_steps=4, solver="midpoint")[0]
                for k in range(32):
                    a_act_q.append(cands[k : k + 1].cpu().numpy())
            a_obs, a_rew, _, _, _ = a_env.step(a_act_q.pop(0))
            if step == 100 or float(a_rew[0]) >= 2.0:
                imgs_norm = aloha_pol._preprocess_images(torch.stack([img_t], dim=1), training=False).squeeze(1)
                akp2, akp3 = aloha_pol.vision_encoder.extract_keypoints(imgs_norm)
                a_snap = {"frame": raw_a.copy(), "kp2": akp2[0].cpu().numpy(), "kp3": akp3[0].cpu().numpy(), "step": step}
                if float(a_rew[0]) >= 2.0:
                    break
    finally:
        close_envs(a_envs)

    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.15))
    for ax, snap, title in zip(axes[:3], picks, titles):
        ax.imshow(snap["frame"])
        kp2_px = (snap["kp2"] + 1.0) * 0.5 * 84.0 + 6.0
        kp3_px = (snap["kp3"] + 1.0) * 0.5 * 84.0 + 6.0
        ax.scatter(kp2_px[:, 0], kp2_px[:, 1], s=7, c="#FACC15", alpha=0.80, edgecolor="#111827", linewidth=0.25)
        ax.scatter(kp3_px[:, 0], kp3_px[:, 1], s=11, c="#38BDF8", alpha=0.82, edgecolor="#111827", linewidth=0.25, marker="^")
        scale = 96.0 / 512.0
        for n_i in range(snap["cands"].shape[0]):
            tr = snap["cands"][n_i] * scale
            ax.plot(tr[:, 0], tr[:, 1], color="#06B6D4", lw=0.85, alpha=0.60)
        ch = snap["chosen"] * scale
        ax.plot(ch[:8, 0], ch[:8, 1], color="#DC2626", lw=1.85)
        ax.plot(ch[7:, 0], ch[7:, 1], color="#DC2626", lw=1.15, linestyle="--", alpha=0.90)
        ax.set_xlim(0, 96)
        ax.set_ylim(96, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#D1D5DB")
            sp.set_linewidth(0.8)
        ax.set_title(title, fontsize=7.4)

    ax4 = axes[3]
    assert a_snap is not None
    h_a, w_a = a_snap["frame"].shape[:2]
    ax4.imshow(a_snap["frame"])
    off_x = (res_hw[1] - crop_hw[1]) * 0.5
    off_y = (res_hw[0] - crop_hw[0]) * 0.5
    akp2_x = ((a_snap["kp2"][:, 0] + 1.0) * 0.5 * crop_hw[1] + off_x) * (w_a / res_hw[1])
    akp2_y = ((a_snap["kp2"][:, 1] + 1.0) * 0.5 * crop_hw[0] + off_y) * (h_a / res_hw[0])
    akp3_x = ((a_snap["kp3"][:, 0] + 1.0) * 0.5 * crop_hw[1] + off_x) * (w_a / res_hw[1])
    akp3_y = ((a_snap["kp3"][:, 1] + 1.0) * 0.5 * crop_hw[0] + off_y) * (h_a / res_hw[0])
    ax4.scatter(akp2_x, akp2_y, s=8, c="#FACC15", alpha=0.82, edgecolor="#111827", linewidth=0.25)
    ax4.scatter(akp3_x, akp3_y, s=12, c="#38BDF8", alpha=0.85, edgecolor="#111827", linewidth=0.25, marker="^")
    ax4.set_xlim(0, w_a)
    ax4.set_ylim(h_a, 0)
    ax4.set_xticks([])
    ax4.set_yticks([])
    for sp in ax4.spines.values():
        sp.set_visible(True)
        sp.set_color("#D1D5DB")
        sp.set_linewidth(0.8)
    ax4.set_title(f"(d) ALOHA 240p (t={a_snap['step']})", fontsize=7.4)

    legend_elems = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#FACC15", markeredgecolor="#111827", markersize=4.8, label="L2 Keypoints"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#38BDF8", markeredgecolor="#111827", markersize=5.2, label="L3 Keypoints"),
        Line2D([0], [0], color="#06B6D4", lw=1.0, label="N=8 Candidate Flows"),
        Line2D([0], [0], color="#DC2626", lw=1.8, label="Selected Chunk [0:8]"),
        Line2D([0], [0], color="#DC2626", lw=1.2, linestyle="--", label="Overlap Tail [8:16]"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=5, frameon=True, fontsize=6.5, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(w_pad=0.6)
    _save_fig(fig, fig_dir, "fig6_qualitative_keypoints")


def main() -> None:
    stats = json.loads(Path("results/sota/ieee_master_stats.json").read_text(encoding="utf-8"))
    fig_dir = Path("paper_ieee/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    # Remove obsolete old figure names if present
    for old_name in ("fig3_ablations.pdf", "fig4_aloha_and_plugin.pdf", "fig5_qualitative_keypoints.pdf"):
        old_p = fig_dir / old_name
        if old_p.exists():
            old_p.unlink()
    print("Generating 6 camera-ready IEEE figures...", flush=True)
    make_fig1_architecture(fig_dir)
    make_fig2_scaling_pareto(stats, fig_dir)
    make_fig3_fast_baselines_ablations(stats, fig_dir)
    make_fig4_aloha_libero40(stats, fig_dir)
    make_fig5_sim2real_hil(stats, fig_dir)
    make_fig6_qualitative_keypoints(fig_dir)
    print("All 6 camera-ready IEEE figures generated!", flush=True)


if __name__ == "__main__":
    main()
