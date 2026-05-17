"""Figure 3 (polished): pathway-level trajectories across gestation.

Reads the precomputed activation table that Analysis D saved at
`results/D_pathway_trajectories/pathway_activations_detroit.csv` so the
figure can be regenerated quickly without retraining PathwayNet.

Adds publication polish: panel letters, friendlier titles, tag arrows
in the panel headers, soft 16-week aspirin guide, consistent grid.
"""
from __future__ import annotations

import string
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "D_pathway_trajectories" / "pathway_activations_detroit.csv"
OUT_DIR = ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLOR_PE = "#c75d2c"
COLOR_CTRL = "#5a6675"
COLOR_ASPIRIN = "#f6e8c8"
COLOR_GRID = "#eef0f2"

# Curated pretty titles per Reactome ID (kept short for the panel header).
PRETTY_NAME = {
    "R-HSA-449147":  ("Signaling by Interleukins",                 "up"),
    "R-HSA-392499":  ("Metabolism of proteins",                    "up"),
    "R-HSA-168249":  ("Innate Immune System",                      "up"),
    "R-HSA-512988":  ("IL-3 / IL-5 / GM-CSF signaling",            "up"),
    "R-HSA-5621481": ("C-type lectin receptors (CLRs)",            "down"),
    "R-HSA-9013694": ("Signaling by NOTCH4",                       "down"),
    "R-HSA-9612973": ("Autophagy",                                 "down"),
    "R-HSA-5576891": ("Cardiac conduction",                        "down"),
}

BIN_EDGES = np.arange(8, 42, 2)


def group_bin_stats(ga, vals, edges):
    mids = 0.5 * (edges[:-1] + edges[1:])
    means = np.full_like(mids, np.nan, dtype=float)
    sems = np.full_like(mids, np.nan, dtype=float)
    for i in range(len(mids)):
        m = (ga >= edges[i]) & (ga < edges[i + 1])
        if m.sum() >= 3:
            v = vals[m]
            means[i] = v.mean()
            sems[i] = v.std(ddof=1) / np.sqrt(len(v))
    return mids, means, sems


def main():
    if not SRC.exists():
        raise FileNotFoundError(
            f"Missing {SRC}. Run scripts/analysis_D_pathway_trajectories.py "
            "at least once before regenerating Figure 3."
        )
    df = pd.read_csv(SRC)

    # The pathway columns are everything except metadata
    meta_cols = {"patient_id", "GA", "group"}
    pid_cols = [c for c in df.columns if c not in meta_cols]
    # Keep only the curated ones (in the same order)
    pid_cols = [c for c in PRETTY_NAME if c in pid_cols]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#333",
        "ytick.color": "#333",
        "axes.labelcolor": "#222",
        "axes.titlecolor": "#222",
    })

    ncols = 4
    nrows = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.0, 6.6),
                              sharex=True)
    axes = axes.flatten()

    letters = list(string.ascii_lowercase)

    for k, (pid, ax) in enumerate(zip(pid_cols, axes)):
        title, direction = PRETTY_NAME[pid]
        tag = "↑ in PE" if direction == "up" else "↓ in PE"
        tag_color = COLOR_PE if direction == "up" else COLOR_CTRL

        # Soft aspirin window
        ax.axvspan(0, 16, color=COLOR_ASPIRIN, alpha=0.40, zorder=0)

        # Per-patient thin lines
        for pid_sub, sub in df.groupby("patient_id"):
            sub_sorted = sub.sort_values("GA")
            col = COLOR_PE if sub_sorted["group"].iloc[0] == "PE" else COLOR_CTRL
            ax.plot(sub_sorted["GA"].values, sub_sorted[pid].values,
                    color=col, alpha=0.12, linewidth=0.8, zorder=2)

        # Group binned means
        mask_pe = df["group"] == "PE"
        mids_pe, mu_pe, se_pe = group_bin_stats(
            df.loc[mask_pe, "GA"].values, df.loc[mask_pe, pid].values, BIN_EDGES)
        mids_ct, mu_ct, se_ct = group_bin_stats(
            df.loc[~mask_pe, "GA"].values, df.loc[~mask_pe, pid].values, BIN_EDGES)

        ax.plot(mids_pe, mu_pe, color=COLOR_PE, linewidth=2.2, marker="o",
                markersize=4, zorder=5, label="PE")
        ax.fill_between(mids_pe, mu_pe - se_pe, mu_pe + se_pe,
                         color=COLOR_PE, alpha=0.18, zorder=3)
        ax.plot(mids_ct, mu_ct, color=COLOR_CTRL, linewidth=2.2, marker="o",
                markersize=4, zorder=5, label="Control")
        ax.fill_between(mids_ct, mu_ct - se_ct, mu_ct + se_ct,
                         color=COLOR_CTRL, alpha=0.18, zorder=3)

        # Title
        ax.set_title(title, fontsize=10.5, pad=14, color="#222")
        # Tag inside the panel (top-right) to save vertical space
        ax.text(0.97, 0.96, tag, transform=ax.transAxes,
                fontsize=9, color=tag_color, weight="bold",
                ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                          edgecolor="none", alpha=0.85))
        # Panel letter
        ax.text(-0.13, 1.10, letters[k], transform=ax.transAxes,
                fontsize=13, weight="bold", color="#222",
                ha="left", va="top")

        ax.yaxis.grid(True, color=COLOR_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(8, 41)
        ax.set_xticks([10, 16, 22, 28, 34, 40])

    # Axis labels (shared)
    for ax in axes[(nrows - 1) * ncols:]:
        ax.set_xlabel("Gestational age (weeks)", fontsize=10.5)
    for r in range(nrows):
        axes[r * ncols].set_ylabel("Pathway activation", fontsize=10.5)

    # Legend (just one, top-left of first panel)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9,
                   bbox_to_anchor=(0.0, 0.92))

    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure_pathway_trajectories.png",
                dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "figure_pathway_trajectories.pdf",
                bbox_inches="tight")
    print("Saved:", OUT_DIR / "figure_pathway_trajectories.png")
    print("Saved:", OUT_DIR / "figure_pathway_trajectories.pdf")


if __name__ == "__main__":
    main()
