"""Figure 2 (polished): Decision-curve analysis (Vickers, 2006).

Reads results/C_clinical_translation/decision_curve.csv and plots net
benefit of the proteomic model versus 'treat all' and 'treat none'
for each early-trimester cohort.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "C_clinical_translation" / "decision_curve.csv"
OUT_DIR = ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLOR = {
    "stanford_early": "#1f3a5f",
    "detroit_early":  "#c75d2c",
}
TITLE = {
    "stanford_early": "Stanford early  (< 20 w)",
    "detroit_early":  "Detroit early  (< 20 w)",
}
PANEL = {"stanford_early": "a", "detroit_early": "b"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#333",
    "ytick.color": "#333",
    "axes.labelcolor": "#222",
    "axes.titlecolor": "#222",
})


def main():
    df = pd.read_csv(SRC)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.0), sharey=True)

    for ax, cohort in zip(axes, ["stanford_early", "detroit_early"]):
        sub = df[df["cohort"] == cohort].sort_values("threshold")
        c = COLOR[cohort]

        # Reference strategies
        ax.plot(sub["threshold"], sub["net_benefit_treat_all"],
                color="#9aa0a6", linestyle="--", linewidth=1.6,
                label="Treat all", zorder=3)
        ax.axhline(0, color="#9aa0a6", linestyle=":", linewidth=1.2,
                   label="Treat none", zorder=3)

        # Highlight clinical aspirin threshold range (5-10%)
        ax.axvspan(0.05, 0.10, color="#f6e8c8", alpha=0.45, zorder=0)

        # Model line + win region
        ax.plot(sub["threshold"], sub["net_benefit_model"],
                color=c, linewidth=2.6, label="SomaScan model",
                zorder=5)
        wins = (sub["net_benefit_model"] > sub["net_benefit_treat_all"]) & \
               (sub["net_benefit_model"] > 0)
        if wins.any():
            ax.fill_between(
                sub["threshold"],
                sub[["net_benefit_model", "net_benefit_treat_all"]].min(axis=1),
                sub["net_benefit_model"], where=wins,
                color=c, alpha=0.15, zorder=1,
            )

        # Y-axis: cap negative side for readability
        ax.set_xlim(0.0, 0.50)
        ax.set_ylim(-0.05, 0.55)
        ax.set_xticks(np.arange(0.0, 0.51, 0.1))
        ax.set_yticks(np.arange(0.0, 0.55, 0.1))
        ax.yaxis.grid(True, color="#eef0f2", linewidth=0.9)
        ax.set_axisbelow(True)
        ax.set_xlabel(r"Threshold probability  $p_t$",
                      fontsize=11.5, labelpad=8)
        ax.set_title(TITLE[cohort], fontsize=12, color=c,
                     weight="medium", pad=10)
        # Panel letter
        ax.text(-0.08, 1.06, PANEL[cohort], transform=ax.transAxes,
                fontsize=14, weight="bold", color="#222",
                va="top", ha="left")
        if cohort == "stanford_early":
            ax.set_ylabel("Net benefit", fontsize=11.5, labelpad=8)

    # Single legend at the top, applied to both panels
    handles, labels = axes[0].get_legend_handles_labels()
    # Insert "aspirin threshold" patch
    from matplotlib.patches import Patch
    handles.append(Patch(facecolor="#f6e8c8", alpha=0.45,
                         label="Aspirin threshold range  (5-10 %)"))
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(0.5, -0.05),
               frameon=False, fontsize=10, ncols=4,
               handletextpad=0.7, columnspacing=1.4)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure_decision_curve.png",
                dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "figure_decision_curve.pdf", bbox_inches="tight")
    print("Saved:", OUT_DIR / "figure_decision_curve.png")
    print("Saved:", OUT_DIR / "figure_decision_curve.pdf")


if __name__ == "__main__":
    main()
