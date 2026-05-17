"""Figure 1 (polished): AUC vs gestational age window.

Reads results/B_ga_windows/auc_per_ga_window.csv and produces a
publication-quality plot suitable as Figure 1 of the manuscript.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "B_ga_windows" / "auc_per_ga_window.csv"
OUT_DIR = ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Shared palette across the paper ---------------------------------------
COLOR_STANFORD = "#1f3a5f"
COLOR_DETROIT  = "#c75d2c"
COLOR_ASPIRIN  = "#f6e8c8"
COLOR_GRID     = "#eef0f2"
COLOR_REF      = "#cfd2d6"
COLOR_MUTED    = "#9aa0a6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.color": "#333",
    "ytick.color": "#333",
    "axes.labelcolor": "#222",
    "axes.titlecolor": "#222",
})


def midpoint(row):
    return 0.5 * (row["ga_lo"] + row["ga_hi"])


def main() -> None:
    df = pd.read_csv(SRC)
    ok = df[df["status"] == "ok"].copy()
    ok["mid"] = ok.apply(midpoint, axis=1)

    fig, ax = plt.subplots(figsize=(8.6, 5.2))

    # --- Background bands -------------------------------------------------
    ax.axvspan(0, 16, color=COLOR_ASPIRIN, alpha=0.55, zorder=0)
    ax.axhline(0.5, color=COLOR_REF, linewidth=0.8,
               linestyle=(0, (3, 3)), zorder=1)
    ax.text(41.5, 0.49, "chance", fontsize=8, color=COLOR_MUTED,
            ha="right", va="top")
    # Soft reference at AUC 0.70 - a common "useful test" floor
    ax.axhline(0.70, color=COLOR_REF, linewidth=0.6,
               linestyle=(0, (1, 3)), zorder=1)
    ax.text(41.5, 0.706, "AUC 0.70", fontsize=7.5, color=COLOR_MUTED,
            ha="right", va="bottom")

    # --- Detroit (continuous curve) --------------------------------------
    det = ok[ok["cohort"] == "detroit"].sort_values("mid")
    ax.fill_between(det["mid"], det["ci_low"], det["ci_high"],
                    color=COLOR_DETROIT, alpha=0.16, zorder=2, linewidth=0)
    ax.plot(det["mid"], det["auc"], color=COLOR_DETROIT, marker="o",
            markersize=7.5, linewidth=2.4, zorder=4,
            markerfacecolor="white", markeredgewidth=2.0,
            markeredgecolor=COLOR_DETROIT)

    # --- Stanford (sparse, error-bars only, no connecting line) ----------
    stf = ok[ok["cohort"] == "stanford"].sort_values("mid")
    for _, row in stf.iterrows():
        ax.errorbar(
            row["mid"], row["auc"],
            yerr=[[row["auc"] - row["ci_low"]],
                  [row["ci_high"] - row["auc"]]],
            fmt="D", color=COLOR_STANFORD, ecolor=COLOR_STANFORD,
            elinewidth=1.6, capsize=4, markersize=9,
            markerfacecolor="white", markeredgewidth=2.0, zorder=5,
        )
        # AUC label beside each Stanford diamond
        ax.text(row["mid"] + 1.4, row["auc"],
                f"AUC {row['auc']:.2f}",
                fontsize=9.5, color=COLOR_STANFORD,
                va="center", ha="left", weight="bold")

    # --- Detroit peak annotation -----------------------------------------
    det_peak = det[det["ga_lo"] == 20].iloc[0]
    ax.annotate(
        f"peak\nAUC {det_peak['auc']:.2f}",
        xy=(22, det_peak["auc"]),
        xytext=(28.0, 0.86),
        fontsize=10, color=COLOR_DETROIT, ha="left", va="center",
        arrowprops=dict(arrowstyle="-|>", color=COLOR_DETROIT, lw=1.2,
                        connectionstyle="arc3,rad=-0.15"),
    )

    # --- Axes -------------------------------------------------------------
    ax.set_xlim(4, 42)
    ax.set_ylim(0.42, 0.98)
    ax.set_xticks(np.arange(4, 43, 4))
    ax.set_yticks(np.arange(0.5, 0.96, 0.1))
    ax.set_xlabel("Gestational age at sampling  (weeks)",
                  fontsize=11.5, labelpad=8)
    ax.set_ylabel("AUC-ROC", fontsize=11.5, labelpad=8)

    ax.yaxis.grid(True, color=COLOR_GRID, linewidth=0.9)
    ax.set_axisbelow(True)

    # --- Legend ----------------------------------------------------------
    handles = [
        Line2D([0], [0], color=COLOR_DETROIT, marker="o", markersize=7.5,
               linewidth=2.4, markerfacecolor="white",
               markeredgewidth=2.0, markeredgecolor=COLOR_DETROIT,
               label="Detroit  (n=166 women, 666 samples)"),
        Line2D([0], [0], color=COLOR_STANFORD, marker="D", markersize=9,
               markerfacecolor="white", markeredgewidth=2.0,
               linestyle="none",
               label="Stanford  (n=36 women, 98 samples)"),
        Patch(facecolor=COLOR_ASPIRIN, alpha=0.55,
              label="Aspirin prophylaxis window  (< 16 weeks)"),
    ]
    ax.legend(handles=handles, loc="lower left",
              bbox_to_anchor=(0.0, -0.28), frameon=False,
              fontsize=9.5, ncols=3, handletextpad=0.6,
              columnspacing=1.4)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure_ga_curve.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "figure_ga_curve.pdf", bbox_inches="tight")
    print("Saved:", OUT_DIR / "figure_ga_curve.png")
    print("Saved:", OUT_DIR / "figure_ga_curve.pdf")


if __name__ == "__main__":
    main()
