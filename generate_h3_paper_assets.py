#!/usr/bin/env python3
"""
F3-Edge (Hypothesis H3) — Publication-Grade Vector Figure Generator (v1.1.0-rc1).

Reads verified multi-seed JSON outputs:
  - ./data/processed/h3_real_ons_benchmark_results.json
  - ./data/processed/real_ons_data_manifest_h3.json
  - ./data/processed/h3_mobility_benchmark_results.json

Generates 4 publication-grade vector (.pdf) and raster (300 DPI .png) figures
in ./paper/figures/ using the headless Agg backend and colorblind-safe Okabe-Ito
palette:
  1. fig1_pareto_frugality_stability.{pdf,png}
  2. fig2_ablation_decomposition.{pdf,png}
  3. fig3_redata_economic_oracle.{pdf,png}
  4. fig4_multi_horizon_and_cross_domain.{pdf,png}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np


# ---------------------------------------------------------------------------
# Colorblind-Safe Okabe-Ito Palette & Academic Typography
# ---------------------------------------------------------------------------

OKABE_ITO: Dict[str, str] = {
    "black": "#111111",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#D6B600",  # slightly darkened for white-background legibility
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "gray": "#6E6E6E",
    "slate": "#4A5568",
}

METHOD_STYLES: Dict[str, Dict[str, Any]] = {
    "Naive-Persistence": {
        "color": OKABE_ITO["black"],
        "marker": "o",
        "ls": ":",
        "short": "Naive\nPersist.",
        "label": "Naive-Persistence",
    },
    "Online-Linear-Ridge": {
        "color": OKABE_ITO["yellow"],
        "marker": "h",
        "ls": (0, (2, 2)),
        "short": "Linear\nRidge",
        "label": "Online-Linear-Ridge",
    },
    "Static-Holdout": {
        "color": OKABE_ITO["gray"],
        "marker": "s",
        "ls": ":",
        "short": "Static\nHoldout",
        "label": "Static-Holdout",
    },
    "Periodic-Retrain": {
        "color": OKABE_ITO["orange"],
        "marker": "^",
        "ls": "--",
        "short": "Periodic\nRetrain",
        "label": "Periodic-Retrain",
    },
    "Online-Adam": {
        "color": OKABE_ITO["vermillion"],
        "marker": "v",
        "ls": "-.",
        "short": "Online\nAdam",
        "label": "Online-Adam",
    },
    "Online-EWC": {
        "color": OKABE_ITO["reddish_purple"],
        "marker": "D",
        "ls": (0, (3, 1, 1, 1)),
        "short": "Online\nEWC",
        "label": "Online-EWC",
    },
    "Experience-Replay-500": {
        "color": OKABE_ITO["bluish_green"],
        "marker": "P",
        "ls": "--",
        "short": "ER-500\n(Replay)",
        "label": "Experience-Replay-500",
    },
    "F3-Metabolic-Optim": {
        "color": OKABE_ITO["blue"],
        "marker": "*",
        "ls": "-",
        "short": "F3-Metab.\n(Ours)",
        "label": "F3-Metabolic-Optim (Ours)",
    },
}

LEARNED_BASELINE_ORDER: Tuple[str, ...] = (
    "Online-Linear-Ridge",
    "Static-Holdout",
    "Periodic-Retrain",
    "Online-Adam",
    "Online-EWC",
    "Experience-Replay-500",
    "F3-Metabolic-Optim",
)

ALL_PLOT_ORDER: Tuple[str, ...] = (
    "Naive-Persistence",
    "Online-Linear-Ridge",
    "Static-Holdout",
    "Periodic-Retrain",
    "Online-Adam",
    "Online-EWC",
    "Experience-Replay-500",
    "F3-Metabolic-Optim",
)

ABLATION_ORDER: Tuple[str, ...] = (
    "F3-Metabolic-Optim",
    "F3-No-Gating",
    "F3-No-ATP",
    "F3-Random-Gating",
    "F3-Periodic-Gating",
    "F3-No-Fisher-Precond",
    "F3-No-Anchors",
    "F3-Naive-Global-Threshold",
)

ABLATION_SHORT: Dict[str, str] = {
    "F3-Metabolic-Optim": "Full F3\n(Ours)",
    "F3-No-Gating": "No\nGating",
    "F3-No-ATP": "No\nATP",
    "F3-Random-Gating": "Random\nGate",
    "F3-Periodic-Gating": "Periodic\nGate",
    "F3-No-Fisher-Precond": "No\nFisher",
    "F3-No-Anchors": "No\nAnchors",
    "F3-Naive-Global-Threshold": "Naive\nGlobal",
}


def configure_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.9,
            "figure.titlesize": 11.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.85,
            "grid.linewidth": 0.55,
            "grid.alpha": 0.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    return pdf_path, png_path


# ---------------------------------------------------------------------------
# Figure 1: Pareto Tradeoff — Frugality vs. Accuracy & Stability (Plant & State)
# ---------------------------------------------------------------------------


def make_fig1_pareto(ons_data: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    plant_m = ons_data["results_by_method"]
    plant_s = ons_data["results_by_method_std"]
    sec = ons_data["secondary_granularity_comparison"]
    state_m = sec["results_by_method"]
    state_s = sec["results_by_method_std"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.85))

    # --- Panel (a): Active-Regime MAE vs. Plasticity Cost M1 (log x) ---
    # Reference dashed line for Naive-Persistence (M1 = 0, cannot plot on log x)
    np_plant = plant_m["Naive-Persistence"]["predictive_metrics"]["active_regime_mae_ratio"]
    ax1.axhline(
        np_plant, color=OKABE_ITO["black"], ls=":", lw=1.15, alpha=0.75, zorder=1,
    )
    ax1.text(
        110.0, np_plant - 0.0022,
        f"Naive-Persistence ref. (Plant MAE = {np_plant:.4f}, $M_1 = 0$)",
        fontsize=7.3, color="#222222", style="italic", va="top", ha="left",
    )

    offsets_a: Dict[str, Tuple[float, float]] = {
        "F3-Metabolic-Optim": (-10, 22),
        "Static-Holdout": (12, -16),
        "Experience-Replay-500": (-16, -24),
        "Online-Linear-Ridge": (-68, 12),
        "Online-EWC": (-74, -22),
        "Online-Adam": (10, 12),
        "Periodic-Retrain": (-46, -22),
    }

    for m in LEARNED_BASELINE_ORDER:
        st = METHOD_STYLES[m]
        ms = 11.0 if m == "F3-Metabolic-Optim" else 7.2
        zord = 6 if m == "F3-Metabolic-Optim" else 4

        px = plant_m[m]["frugality_and_telemetry"]["plasticity_cost_m1"]
        px_e = plant_s[m]["frugality_and_telemetry"]["plasticity_cost_m1"]
        py = plant_m[m]["predictive_metrics"]["active_regime_mae_ratio"]
        py_e = plant_s[m]["predictive_metrics"]["active_regime_mae_ratio"]
        p_j = plant_m[m]["frugality_and_telemetry"]["estimated_joules"]

        sx = state_m[m]["frugality_and_telemetry"]["plasticity_cost_m1"]
        sx_e = state_s[m]["frugality_and_telemetry"]["plasticity_cost_m1"]
        sy = state_m[m]["predictive_metrics"]["active_regime_mae_ratio"]
        sy_e = state_s[m]["predictive_metrics"]["active_regime_mae_ratio"]

        ax1.plot([px, sx], [py, sy], color=st["color"], lw=0.9, ls=":", alpha=0.55, zorder=2)

        ax1.errorbar(
            px, py, xerr=px_e, yerr=py_e,
            fmt=st["marker"], color=st["color"], markersize=ms,
            markeredgecolor="white", markeredgewidth=0.6,
            ecolor=st["color"], elinewidth=1.0, capsize=2.5, zorder=zord,
        )
        ax1.errorbar(
            sx, sy, xerr=sx_e, yerr=sy_e,
            fmt=st["marker"], color=st["color"], markersize=ms * 0.86,
            markerfacecolor="white", markeredgecolor=st["color"], markeredgewidth=1.4,
            ecolor=st["color"], elinewidth=0.9, capsize=2.0, zorder=zord - 1,
        )

        dx, dy = offsets_a[m]
        short_name = (
            m.replace("Experience-Replay-500", "ER-500")
            .replace("Online-Linear-Ridge", "Linear-Ridge")
            .replace("F3-Metabolic-Optim", "F3-Metabolic")
        )
        tag = f"{short_name}\n({p_j:.0f} J proxy)"
        ax1.annotate(
            tag,
            xy=(px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            fontweight="bold" if m == "F3-Metabolic-Optim" else "normal",
            color=st["color"] if m == "F3-Metabolic-Optim" else "#222222",
            arrowprops={"arrowstyle": "-", "color": st["color"], "lw": 0.7, "alpha": 0.7},
            zorder=8,
        )

    ax1.set_xscale("log")
    ax1.set_xlim(95.0, 5.5e4)
    ax1.set_ylim(0.024, 0.118)
    ax1.set_xlabel(r"Cumulative Plasticity Cost $M_1 = \sum \|\Delta\theta_t\|_1$ (log scale)")
    ax1.set_ylabel("Active-Regime Curtailment MAE (ratio)")
    ax1.set_title("(a) Predictive Accuracy vs. Plasticity Cost & Energy Proxy")
    ax1.grid(True, which="both", ls="--", alpha=0.30)

    # --- Panel (b): RRF+ Forgetting (%) vs. Avoided Updates U_avoid (%) ---
    rect = mpatches.Rectangle(
        (50.0, -1.5), 55.0, 11.5,
        facecolor=OKABE_ITO["bluish_green"], alpha=0.11, edgecolor=OKABE_ITO["bluish_green"],
        lw=1.0, ls="--", zorder=0,
    )
    ax2.add_patch(rect)
    ax2.text(
        51.5, 4.4, "Gates 1 & 2 Zone\n" + r"($U_{\mathrm{avoid}} \geq 50\%$, $\mathrm{RRF}_+ \leq 10\%$)",
        fontsize=7.1, color="#006B4E", fontweight="bold", va="center", ha="left",
    )

    offsets_b: Dict[str, Tuple[float, float]] = {
        "Naive-Persistence": (-68, 10),
        "Static-Holdout": (-44, -15),
        "Periodic-Retrain": (-64, 10),
        "Online-Linear-Ridge": (12, 6),
        "Online-Adam": (12, 8),
        "Online-EWC": (12, -14),
        "Experience-Replay-500": (12, 2),
        "F3-Metabolic-Optim": (-118, 28),
    }

    for m in ALL_PLOT_ORDER:
        st = METHOD_STYLES[m]
        ms = 11.0 if m == "F3-Metabolic-Optim" else 7.0
        zord = 6 if m == "F3-Metabolic-Optim" else 4

        px = plant_m[m]["frugality_and_telemetry"]["avoided_updates_pct"]
        px_e = plant_s[m]["frugality_and_telemetry"]["avoided_updates_pct"]
        py = plant_m[m]["continual_stability"]["bwt_forgetting_pct"]
        py_e = plant_s[m]["continual_stability"]["bwt_forgetting_pct"]

        sx = state_m[m]["frugality_and_telemetry"]["avoided_updates_pct"]
        sx_e = state_s[m]["frugality_and_telemetry"]["avoided_updates_pct"]
        sy = state_m[m]["continual_stability"]["bwt_forgetting_pct"]
        sy_e = state_s[m]["continual_stability"]["bwt_forgetting_pct"]

        ax2.plot([px, sx], [py, sy], color=st["color"], lw=0.9, ls=":", alpha=0.55, zorder=2)
        ax2.errorbar(
            px, py, xerr=px_e, yerr=py_e,
            fmt=st["marker"], color=st["color"], markersize=ms,
            markeredgecolor="white", markeredgewidth=0.6,
            ecolor=st["color"], elinewidth=1.0, capsize=2.5, zorder=zord,
        )
        ax2.errorbar(
            sx, sy, xerr=sx_e, yerr=sy_e,
            fmt=st["marker"], color=st["color"], markersize=ms * 0.86,
            markerfacecolor="white", markeredgecolor=st["color"], markeredgewidth=1.4,
            ecolor=st["color"], elinewidth=0.9, capsize=2.0, zorder=zord - 1,
        )

        dx, dy = offsets_b[m]
        short_lbl = (
            m.replace("Experience-Replay-500", "ER-500")
            .replace("Online-Linear-Ridge", "Linear-Ridge")
            .replace("F3-Metabolic-Optim", "F3-Metabolic (0-Replay)")
        )
        ax2.annotate(
            short_lbl,
            xy=(px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            fontweight="bold" if m == "F3-Metabolic-Optim" else "normal",
            color=st["color"] if m == "F3-Metabolic-Optim" else "#222222",
            arrowprops={"arrowstyle": "-", "color": st["color"], "lw": 0.7, "alpha": 0.7},
            zorder=8,
        )

    ax2.set_xlim(-6.0, 108.0)
    ax2.set_ylim(-3.5, 36.5)
    ax2.set_xlabel(r"Avoided Gradient Updates $U_{\mathrm{avoid}}$ (%)")
    ax2.set_ylabel(r"Regime-Revisit Forgetting $\mathrm{RRF}_+$ (%)")
    ax2.set_title("(b) Continual Stability vs. Compute Avoidance")
    ax2.grid(True, ls="--", alpha=0.30)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Filled: Plant-Level ONS (98,080 blind steps)",
               markerfacecolor="#333333", markersize=6.6),
        Line2D([0], [0], marker="o", color="w", label="Hollow: State-Level ONS (145,397 blind steps)",
               markerfacecolor="white", markeredgecolor="#333333", markeredgewidth=1.4, markersize=6.6),
        Line2D([0], [0], marker="*", color="w", label="F3-Metabolic-Optim (0 Replay, 3,632 params)",
               markerfacecolor=OKABE_ITO["blue"], markersize=10.5),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=3,
        frameon=True, facecolor="white", edgecolor="#DDDDDD", bbox_to_anchor=(0.5, 1.03),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, out_dir, "fig1_pareto_frugality_stability")


# ---------------------------------------------------------------------------
# Figure 2: Ablation Decomposition (Table 2 — All 8 Variants)
# ---------------------------------------------------------------------------


def make_fig2_ablation(ons_data: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    rm = ons_data["results_by_method"]
    rs = ons_data["results_by_method_std"]

    variants = list(ABLATION_ORDER)
    x = np.arange(len(variants))
    labels = [ABLATION_SHORT[v] for v in variants]

    active_m = [rm[v]["predictive_metrics"]["active_regime_mae_ratio"] for v in variants]
    active_s = [rs[v]["predictive_metrics"]["active_regime_mae_ratio"] for v in variants]
    shock_m = [rm[v]["predictive_metrics"]["transition_shock_mae_ratio"] for v in variants]
    shock_s = [rs[v]["predictive_metrics"]["transition_shock_mae_ratio"] for v in variants]
    bwt_m = [rm[v]["continual_stability"]["bwt_forgetting_pct"] for v in variants]
    bwt_s = [rs[v]["continual_stability"]["bwt_forgetting_pct"] for v in variants]
    m1_m = [rm[v]["frugality_and_telemetry"]["plasticity_cost_m1"] for v in variants]
    m1_s = [rs[v]["frugality_and_telemetry"]["plasticity_cost_m1"] for v in variants]
    uav_m = [rm[v]["frugality_and_telemetry"]["avoided_updates_pct"] for v in variants]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.4))

    # --- Panel (a): Active MAE & Shock MAE ---
    w = 0.37
    b1 = ax1.bar(
        x - w / 2, active_m, width=w, yerr=active_s, capsize=2.2,
        color=OKABE_ITO["blue"], edgecolor="white", linewidth=0.5, label="Active-Regime MAE",
    )
    b2 = ax1.bar(
        x + w / 2, shock_m, width=w, yerr=shock_s, capsize=2.2,
        color=OKABE_ITO["orange"], edgecolor="white", linewidth=0.5, label="Transition Shock MAE",
    )
    ax1.annotate(
        "Random/Periodic:\n+17% Active MAE\nat equal 81% skip",
        xy=(3.5 - w / 2, max(active_m[3], active_m[4]) + 0.015),
        xytext=(3.2, 0.132),
        fontsize=7.0, fontweight="bold", color=OKABE_ITO["vermillion"],
        arrowprops={"arrowstyle": "->", "color": OKABE_ITO["vermillion"], "lw": 0.95},
    )
    for bar, val, sd in zip(b1, active_m, active_s):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.0025, f"{val:.3f}",
                 ha="center", va="bottom", fontsize=6.2, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.3)
    ax1.set_ylim(0, 0.158)
    ax1.set_ylabel("Curtailment Ratio MAE")
    ax1.set_title("(a) Predictive & Transition Shock Error")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.3)
    ax1.grid(axis="y", ls="--", alpha=0.30)

    # --- Panel (b): RRF+ Forgetting (%) ---
    bar_colors = [
        OKABE_ITO["blue"],       # Full F3
        OKABE_ITO["sky_blue"],   # No Gating
        OKABE_ITO["slate"],      # No ATP
        OKABE_ITO["yellow"],     # Random Gate
        OKABE_ITO["orange"],     # Periodic Gate
        OKABE_ITO["bluish_green"],  # No Fisher
        OKABE_ITO["vermillion"], # No Anchors (breaches Gate 2!)
        OKABE_ITO["gray"],       # Naive Global
    ]
    bars_b = ax2.bar(
        x, bwt_m, width=0.60, yerr=bwt_s, capsize=2.6,
        color=bar_colors, edgecolor="white", linewidth=0.5,
    )
    ax2.axhline(10.0, color="#333333", ls="--", lw=0.95, label="Gate 2 Limit (10%)")
    for i, (bar, val, sd) in enumerate(zip(bars_b, bwt_m, bwt_s)):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + sd + 0.35, f"{val:.1f}%",
            ha="center", va="bottom", fontsize=7.0,
            fontweight="bold" if i in (0, 6) else "normal",
        )
    ax2.annotate(
        "Removing anchors:\n+5.45 pp forgetting\n(breaches 10% gate)",
        xy=(6, bwt_m[6] + bwt_s[6] + 0.3), xytext=(2.4, 15.2),
        fontsize=7.2, fontweight="bold", color=OKABE_ITO["vermillion"],
        arrowprops={"arrowstyle": "->", "color": OKABE_ITO["vermillion"], "lw": 0.95},
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.3)
    ax2.set_ylim(0, 19.2)
    ax2.set_ylabel(r"Regime-Revisit Forgetting $\mathrm{RRF}_+$ (%)")
    ax2.set_title("(b) Continual Stability Decomposition")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.3)
    ax2.grid(axis="y", ls="--", alpha=0.30)

    # --- Panel (c): Plasticity Cost M1 & Avoided Updates ---
    bars_c = ax3.bar(
        x, m1_m, width=0.60, yerr=m1_s, capsize=2.6,
        color=bar_colors, edgecolor="white", linewidth=0.5,
    )
    for bar, val, sd, uav in zip(bars_c, m1_m, m1_s, uav_m):
        ax3.text(
            bar.get_x() + bar.get_width() / 2, val + sd + 9.0,
            f"{val:.0f}\n({uav:.0f}%)",
            ha="center", va="bottom", fontsize=6.6,
        )
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=7.3)
    ax3.set_ylim(0, max(m1_m) * 1.24)
    ax3.set_ylabel(r"Plasticity Cost $M_1$ (L1 units; label: $U_{\mathrm{avoid}}$)")
    ax3.set_title("(c) Metabolic Plasticity Cost & Update Avoidance")
    ax3.grid(axis="y", ls="--", alpha=0.30)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_ablation_decomposition")


# ---------------------------------------------------------------------------
# Figure 3: Illustrative Economic Evaluation (REDATA Context, Law 15.504/2026)
# ---------------------------------------------------------------------------


def make_fig3_redata(ons_data: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    rm = ons_data["results_by_method"]
    rs = ons_data["results_by_method_std"]
    num_entities = int(ons_data["metadata"].get("num_entities", 8))

    methods = list(ALL_PLOT_ORDER)
    x = np.arange(len(methods))
    short_labels = [METHOD_STYLES[m]["short"] for m in methods]
    bar_colors = [METHOD_STYLES[m]["color"] for m in methods]

    net_brl_m = [rm[m]["economic_dispatch_oracle"]["net_economic_value_brl"] / 1e6 for m in methods]
    net_brl_s = [rs[m]["economic_dispatch_oracle"]["net_economic_value_brl"] / 1e6 for m in methods]
    eff_pct = [rm[m]["economic_dispatch_oracle"]["oracle_capture_efficiency_pct"] for m in methods]
    oracle_brl_m = rm["F3-Metabolic-Optim"]["economic_dispatch_oracle"]["perfect_foresight_oracle"]["net_economic_value_brl"] / 1e6

    cap_mwh = [rm[m]["economic_dispatch_oracle"]["captured_curtailment_mwh"] / 1e3 for m in methods]
    cap_s = [rs[m]["economic_dispatch_oracle"]["captured_curtailment_mwh"] / 1e3 for m in methods]
    pen_mwh = [rm[m]["economic_dispatch_oracle"]["false_dispatch_penalty_mwh"] / 1e3 for m in methods]
    pen_s = [rs[m]["economic_dispatch_oracle"]["false_dispatch_penalty_mwh"] / 1e3 for m in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # --- Panel (a): Net Economic Value (Million BRL) ---
    bars = ax1.bar(
        x, net_brl_m, width=0.62, yerr=net_brl_s, capsize=3.0,
        color=bar_colors, edgecolor="white", linewidth=0.7, zorder=3,
    )
    ax1.axhline(0.0, color="#222222", lw=0.85, zorder=2)
    ax1.axhline(
        oracle_brl_m, color=OKABE_ITO["black"], ls="--", lw=1.15, zorder=4,
        label=f"Perfect-Foresight Oracle (BRL {oracle_brl_m:.2f}M fleet / BRL {oracle_brl_m/num_entities:.2f}M per complex)",
    )
    for i, (bar, val, sd, eff) in enumerate(zip(bars, net_brl_m, net_brl_s, eff_pct)):
        y_pos = val + sd + 0.65
        ax1.text(
            bar.get_x() + bar.get_width() / 2, y_pos,
            f"R$ {val:.1f}M\n({eff:.1f}%)",
            ha="center", va="bottom", fontsize=6.9,
            fontweight="bold" if methods[i] == "F3-Metabolic-Optim" else "normal",
            color=OKABE_ITO["blue"] if methods[i] == "F3-Metabolic-Optim" else "#222222",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=7.6)
    ax1.set_ylim(0.0, oracle_brl_m * 1.18)
    ax1.set_ylabel(f"Fleet Net Value (M BRL; {num_entities}x10 MW = {num_entities*10} MW)")
    ax1.set_title("(a) Illustrative REDATA Net Value (Realized GNRa$_{t+1}$)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.1)
    ax1.grid(axis="y", ls="--", alpha=0.30)

    # Secondary right axis for Per-Complex 10 MW Normalized Net Value
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_visible(True)
    ax1_r.set_ylim(0.0, (oracle_brl_m * 1.18) / num_entities)
    ax1_r.set_ylabel("Per-Complex 10 MW Avg. (M BRL)", fontsize=8.4, color="#444444")
    ax1_r.tick_params(axis="y", labelsize=7.8, colors="#444444")

    # --- Panel (b): Captured Curtailed Energy vs. False-Dispatch Penalty (GWh) ---
    w = 0.37
    b_cap = ax2.bar(
        x - w / 2, cap_mwh, width=w, yerr=cap_s, capsize=2.5,
        color=OKABE_ITO["bluish_green"], edgecolor="white", linewidth=0.55,
        label="Captured Curtailed Energy (R$ 180/MWh)",
    )
    b_pen = ax2.bar(
        x + w / 2, pen_mwh, width=w, yerr=pen_s, capsize=2.5,
        color=OKABE_ITO["vermillion"], edgecolor="white", linewidth=0.55,
        label="False-Dispatch Penalty (R$ 240/MWh)",
    )
    for bar, val, sd in zip(b_cap, cap_mwh, cap_s):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + sd + 2.2, f"{val:.1f}",
            ha="center", va="bottom", fontsize=6.6, color="#006B4E", fontweight="bold",
        )
    for bar, val, sd in zip(b_pen, pen_mwh, pen_s):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + sd + 2.2, f"{val:.1f}",
            ha="center", va="bottom", fontsize=6.6, color="#A84300", fontweight="bold",
        )

    f3_idx = methods.index("F3-Metabolic-Optim")
    adam_idx = methods.index("Online-Adam")
    ratio_pen = pen_mwh[adam_idx] / max(pen_mwh[f3_idx], 1e-6)
    ax2.annotate(
        f"F3-Metabolic: {pen_mwh[f3_idx]:.1f} GWh penalty\n({ratio_pen:.1f}x lower than Adam/EWC)",
        xy=(f3_idx + w / 2, pen_mwh[f3_idx] + 8.5), xytext=(3.65, 84.0),
        fontsize=7.3, fontweight="bold", color=OKABE_ITO["blue"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": OKABE_ITO["blue"], "alpha": 0.92, "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": OKABE_ITO["blue"], "lw": 1.05},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=7.6)
    ax2.set_ylim(0, max(cap_mwh) * 1.28)
    ax2.set_ylabel("Fleet Cumulative Energy Volume (GWh)")
    ax2.set_title("(b) Captured Frustrated Energy vs. False-Dispatch Penalty")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.2)
    ax2.grid(axis="y", ls="--", alpha=0.30)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_redata_economic_oracle")


# ---------------------------------------------------------------------------
# Figure 4: Multi-Horizon Degradation & Cross-Granularity / Synthetic Stress Test
# ---------------------------------------------------------------------------


def make_fig4_horizon_and_cross_domain(
    ons_data: Dict[str, Any],
    mob_data: Dict[str, Any],
    out_dir: Path,
) -> Tuple[Path, Path]:
    plant_m = ons_data["results_by_method"]
    plant_s = ons_data["results_by_method_std"]
    state_m = ons_data["secondary_granularity_comparison"]["results_by_method"]
    state_s = ons_data["secondary_granularity_comparison"]["results_by_method_std"]
    mob_m = mob_data["results_by_method"]
    mob_s = mob_data["results_by_method_std"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # --- Panel (a): Multi-horizon MAE from t+1 (30 min) to t+6 (180 min) ---
    lead_min = np.array([30, 60, 90, 120, 150, 180])
    for m in ALL_PLOT_ORDER:
        st = METHOD_STYLES[m]
        hm = np.array(plant_m[m]["predictive_metrics"]["horizon_mae_per_step"], dtype=float)
        hs = np.array(plant_s[m]["predictive_metrics"]["horizon_mae_per_step"], dtype=float)
        lw = 2.4 if m == "F3-Metabolic-Optim" else 1.4
        ms = 7.6 if m == "F3-Metabolic-Optim" else 5.0
        zord = 6 if m == "F3-Metabolic-Optim" else 3
        ax1.plot(
            lead_min, hm, label=st["label"], color=st["color"],
            linestyle=st["ls"], marker=st["marker"], linewidth=lw, markersize=ms, zorder=zord,
        )
        ax1.fill_between(
            lead_min, hm - hs, hm + hs, color=st["color"], alpha=0.13, zorder=zord - 1
        )

    ax1.set_xticks(lead_min)
    ax1.set_xticklabels([f"t+{k}\n({30*k}m)" for k in range(1, 7)])
    ax1.set_ylim(0.032, 0.145)
    ax1.set_xlabel("Forecast Lead Time (Delayed Causal 6-Step Feedback)")
    ax1.set_ylabel("Curtailment Ratio MAE")
    ax1.set_title("(a) Multi-Horizon Degradation on Real ONS Complexes")
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.0)
    ax1.grid(True, ls="--", alpha=0.30)

    # --- Panel (b): Real ONS (Plant, State) + Supplementary Synthetic Mobility ---
    domains = [
        ("ONS Power Grid\n(Plant-Level, Real)", plant_m, plant_s),
        ("ONS Power Grid\n(State-Level, Real)", state_m, state_s),
        ("Synthetic SPTrans\nCorridor Twin", mob_m, mob_s),
    ]
    focus_methods = [
        "Naive-Persistence",
        "Static-Holdout",
        "Online-Adam",
        "Online-EWC",
        "Experience-Replay-500",
        "F3-Metabolic-Optim",
    ]
    n_dom = len(domains)
    n_meth = len(focus_methods)
    x = np.arange(n_dom)
    w = 0.135

    for idx, m in enumerate(focus_methods):
        st = METHOD_STYLES[m]
        vals = [d[1][m]["predictive_metrics"]["active_regime_mae_ratio"] for d in domains]
        errs = [d[2][m]["predictive_metrics"]["active_regime_mae_ratio"] for d in domains]
        offset = (idx - (n_meth - 1) / 2.0) * w
        bars = ax2.bar(
            x + offset, vals, width=w * 0.92, yerr=errs, capsize=2.0,
            color=st["color"], edgecolor="white", linewidth=0.5,
            label=m.replace("Experience-Replay-500", "ER-500").replace("F3-Metabolic-Optim", "F3-Metabolic (Ours)"),
            zorder=4 if m == "F3-Metabolic-Optim" else 3,
        )
        if m == "F3-Metabolic-Optim":
            for d_i, (bar, v) in enumerate(zip(bars, vals)):
                uav = domains[d_i][1][m]["frugality_and_telemetry"]["avoided_updates_pct"]
                bwt = domains[d_i][1][m]["continual_stability"]["bwt_forgetting_pct"]
                ax2.text(
                    bar.get_x() + bar.get_width() / 2, v + errs[d_i] + 0.004,
                    f"{v:.3f}\n({uav:.0f}% skip\n{bwt:.1f}% RRF+)",
                    ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                    color=OKABE_ITO["blue"],
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels([d[0] for d in domains])
    max_y = max(
        d[1][m]["predictive_metrics"]["active_regime_mae_ratio"]
        + d[2][m]["predictive_metrics"]["active_regime_mae_ratio"]
        for d in domains
        for m in focus_methods
    )
    ax2.set_ylim(0.0, max_y * 1.22)
    ax2.set_ylabel("Active-Regime MAE (Ratio, Lower is Better)")
    ax2.set_title("(b) Cross-Granularity & Synthetic Mobility Stress Test")
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.0)
    ax2.grid(axis="y", ls="--", alpha=0.30)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_multi_horizon_and_cross_domain")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def generate_all_assets(
    ons_json: Path,
    manifest_json: Path,
    mobility_json: Path,
    output_dir: Path,
) -> Dict[str, List[str]]:
    configure_rcparams()

    ons_data = json.loads(ons_json.read_text(encoding="utf-8"))
    manifest_data = json.loads(manifest_json.read_text(encoding="utf-8"))
    mob_data = json.loads(mobility_json.read_text(encoding="utf-8"))

    # Sanity-check manifest reconciliation count matches paper claims
    assert int(manifest_data["total_reconciled_rows"]) == 4_032_432, (
        f"Unexpected reconciled rows: {manifest_data['total_reconciled_rows']}"
    )

    generated: Dict[str, List[str]] = {}
    for key, fn in (
        ("fig1", lambda: make_fig1_pareto(ons_data, output_dir)),
        ("fig2", lambda: make_fig2_ablation(ons_data, output_dir)),
        ("fig3", lambda: make_fig3_redata(ons_data, output_dir)),
        ("fig4", lambda: make_fig4_horizon_and_cross_domain(ons_data, mob_data, output_dir)),
    ):
        pdf_p, png_p = fn()
        generated[key] = [str(pdf_p), str(png_p)]

    return generated


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate F3-Edge (Hypothesis H3) publication figures (.pdf and 300 DPI .png)."
    )
    parser.add_argument(
        "--ons-json",
        type=str,
        default="./data/processed/h3_real_ons_benchmark_results.json",
    )
    parser.add_argument(
        "--manifest-json",
        type=str,
        default="./data/processed/real_ons_data_manifest_h3.json",
    )
    parser.add_argument(
        "--mobility-json",
        type=str,
        default="./data/processed/h3_mobility_benchmark_results.json",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./paper/figures",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out = generate_all_assets(
        ons_json=Path(args.ons_json),
        manifest_json=Path(args.manifest_json),
        mobility_json=Path(args.mobility_json),
        output_dir=Path(args.output_dir),
    )
    print(json.dumps({"status": "ok", "figures": out}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
