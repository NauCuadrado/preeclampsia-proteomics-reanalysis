"""Analysis D — Pathway trajectories across gestation.

Trains a PathwayNet on the full Detroit cohort (largest, most stable),
extracts the high-pathway-layer activations for every sample, and
generates a multi-panel figure showing how each top discriminative
pathway changes across gestation in PE versus Control women.

Pathways are taken from the Analysis B-equivalent interpretability run
(`results/interpretability/top_pathways_*.csv`). We pick the most
distinctive ones by |Cohen's d| and by integrated-gradients attribution.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_all, common_proteins
from src.preprocessing.transforms import build_matrix
from src.data.torch_dataset import fit_log2_zscore, apply_log2_zscore
from src.models.pathway_net import (
    PathwayNet, PathwayNetConfig, somaid_to_protein_mask,
)

DATA_PATH = ROOT / "data" / "raw" / "registry_proteomic_models_preeclampsia.xlsx"
MASKS_PATH = ROOT / "data" / "processed" / "pathway_masks.npz"
SOMA_MAP_PATH = ROOT / "data" / "processed" / "soma_to_uniprot.npz"
INTERP_DIR = ROOT / "results" / "interpretability"
OUT_DIR = ROOT / "results" / "D_pathway_trajectories"
FIG_DIR = ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0

# 4 pathways UP in PE (highest integrated gradients) + 4 pathways DOWN in PE
# (most negative Cohen's d). We pick from the previously saved CSVs.
N_PATHWAYS_PER_DIRECTION = 4

# Binning for the smoothed mean per group
BIN_EDGES = np.arange(8, 42, 2)   # 2-week bins from 8 to 40 weeks

COLOR_PE = "#c75d2c"     # orange
COLOR_CTRL = "#5a6675"   # neutral slate-gray


# ---------------------------------------------------------------------------
def train_full(model, X, y, c, epochs=120, lr=1e-3, weight_decay=1e-4,
               batch_size=64):
    Xt = torch.from_numpy(X).float().to(DEVICE)
    yt = torch.from_numpy(y).float().to(DEVICE)
    ct = torch.from_numpy(c).float().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = len(Xt)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            logits = model(Xt[idx], ct[idx])
            loss = F.binary_cross_entropy_with_logits(logits, yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()


def get_high_activations(model, X, c):
    model.eval()
    with torch.no_grad():
        Xt = torch.from_numpy(X).float().to(DEVICE)
        out = model.encode(Xt)
        return out["high"].cpu().numpy()


def pick_top_pathways():
    cd = pd.read_csv(INTERP_DIR / "top_pathways_cohens_d.csv")
    ig = pd.read_csv(INTERP_DIR / "top_pathways_ig.csv")

    # "Down in PE": most negative Cohen's d
    down = (cd.sort_values("cohens_d", ascending=True)
              .head(N_PATHWAYS_PER_DIRECTION))
    # "Up in PE": top integrated gradients
    up = (ig.sort_values("ig_attribution", ascending=False)
            .head(N_PATHWAYS_PER_DIRECTION))

    # Deduplicate, preserving order (up first, then down).
    seen = set()
    ordered = []
    for _, r in up.iterrows():
        if r["reactome_id"] in seen: continue
        seen.add(r["reactome_id"])
        ordered.append((r["reactome_id"], r["name"], "up_in_PE"))
    for _, r in down.iterrows():
        if r["reactome_id"] in seen: continue
        seen.add(r["reactome_id"])
        ordered.append((r["reactome_id"], r["name"], "down_in_PE"))
    return ordered


def group_bin_stats(ga, vals, edges):
    """Mean and SEM of vals within GA bins; returns (mid, mean, sem, n)."""
    mids = 0.5 * (edges[:-1] + edges[1:])
    means = np.full_like(mids, np.nan, dtype=float)
    sems = np.full_like(mids, np.nan, dtype=float)
    counts = np.zeros_like(mids, dtype=int)
    for i in range(len(mids)):
        m = (ga >= edges[i]) & (ga < edges[i + 1])
        if m.sum() >= 3:
            v = vals[m]
            means[i] = v.mean()
            sems[i] = v.std(ddof=1) / np.sqrt(len(v))
            counts[i] = int(m.sum())
    return mids, means, sems, counts


# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f"Device: {DEVICE}")

    # ---- Load data + masks -------------------------------------------
    cohorts = load_all(DATA_PATH)
    common = common_proteins(cohorts)
    m_D = build_matrix(cohorts["detroit"], features=common)

    masks = np.load(MASKS_PATH, allow_pickle=True)
    smap = np.load(SOMA_MAP_PATH, allow_pickle=True)
    p2l_soma = somaid_to_protein_mask(
        protein_to_low=masks["protein_to_low"],
        soma_uniprot=list(smap["uniprots"]),
        ordered_uniprot=list(masks["uniprot_ids"]),
    )
    l2h = masks["low_to_high"]
    high_ids = list(masks["high_ids"])
    high_names = list(masks["high_names"])
    id_to_name = dict(zip(high_ids, high_names))

    # ---- Preprocess + train PathwayNet on Detroit --------------------
    X_raw = m_D.X.values.astype(np.float32)
    mean, std = fit_log2_zscore(X_raw)
    X = apply_log2_zscore(X_raw, mean, std)
    ga = m_D.ga.astype(np.float32)
    ga_z = ((ga - ga.mean()) / (ga.std() + 1e-6)).astype(np.float32).reshape(-1, 1)

    cfg = PathwayNetConfig(n_proteins=X.shape[1], n_low=p2l_soma.shape[1],
                            n_high=l2h.shape[1])
    model = PathwayNet(cfg, p2l_soma, l2h).to(DEVICE)
    print("Training PathwayNet on full Detroit cohort...")
    train_full(model, X, m_D.y.astype(np.float32), ga_z)

    # ---- Extract high-pathway activations ----------------------------
    H = get_high_activations(model, X, ga_z)             # (n_samples, n_high)
    print(f"High-pathway activation matrix: {H.shape}")

    # ---- Pick the pathways to plot -----------------------------------
    selected = pick_top_pathways()
    print(f"Selected {len(selected)} pathways for trajectory panel:")
    for pid, name, direction in selected:
        print(f"  [{direction:>10}]  {pid:<14}  {name}")

    # ---- Persist the per-sample activation table ----------------------
    samples_df = pd.DataFrame({
        "patient_id": m_D.groups,
        "GA": m_D.ga,
        "group": ["PE" if y == 1 else "Control" for y in m_D.y],
    })
    pathway_cols = [pid for pid, _, _ in selected]
    pathway_idx = [high_ids.index(pid) for pid in pathway_cols]
    for pid, j in zip(pathway_cols, pathway_idx):
        samples_df[pid] = H[:, j]
    samples_df.to_csv(OUT_DIR / "pathway_activations_detroit.csv", index=False)

    # ---- Plot --------------------------------------------------------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    n_panels = len(selected)
    ncols = 4
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.2 * nrows),
                              sharex=True)
    axes = axes.flatten()

    for ax, (pid, name, direction) in zip(axes, selected):
        j = high_ids.index(pid)
        act = H[:, j]
        # Per-patient thin lines
        for pid_sub, sub in samples_df.groupby("patient_id"):
            sub_sorted = sub.sort_values("GA")
            col = COLOR_PE if sub_sorted["group"].iloc[0] == "PE" else COLOR_CTRL
            ax.plot(sub_sorted["GA"].values, sub_sorted[pid].values,
                    color=col, alpha=0.12, linewidth=0.9, zorder=2)

        # Group binned mean ± SEM
        mask_pe = m_D.y == 1
        mids_pe, mu_pe, se_pe, _ = group_bin_stats(
            ga[mask_pe], act[mask_pe], BIN_EDGES)
        mids_ct, mu_ct, se_ct, _ = group_bin_stats(
            ga[~mask_pe], act[~mask_pe], BIN_EDGES)
        ax.plot(mids_pe, mu_pe, color=COLOR_PE, linewidth=2.4, zorder=5,
                marker="o", markersize=4, label="PE")
        ax.fill_between(mids_pe, mu_pe - se_pe, mu_pe + se_pe,
                         color=COLOR_PE, alpha=0.18, zorder=3)
        ax.plot(mids_ct, mu_ct, color=COLOR_CTRL, linewidth=2.4, zorder=5,
                marker="o", markersize=4, label="Control")
        ax.fill_between(mids_ct, mu_ct - se_ct, mu_ct + se_ct,
                         color=COLOR_CTRL, alpha=0.18, zorder=3)

        # Title with direction tag
        tag = "↑ in PE" if direction == "up_in_PE" else "↓ in PE"
        ax.set_title(f"{name}\n[{tag}]", fontsize=10, pad=6)
        ax.yaxis.grid(True, color="#eef0f2", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(8, 41)

    # Hide unused axes
    for ax in axes[n_panels:]:
        ax.axis("off")

    # Shared legend on the last visible panel
    axes[0].legend(loc="best", frameon=False, fontsize=9)

    # Shared axis labels
    for ax in axes[(nrows - 1) * ncols: nrows * ncols]:
        if ax.get_visible():
            ax.set_xlabel("Gestational age (weeks)", fontsize=10)
    for r in range(nrows):
        axes[r * ncols].set_ylabel("Pathway activation", fontsize=10)

    fig.suptitle("Pathway activation trajectories across gestation  "
                 "— Detroit cohort, PathwayNet high-layer outputs",
                 fontsize=12.5, y=1.005, weight="medium")
    fig.tight_layout()

    png = FIG_DIR / "figure_pathway_trajectories.png"
    pdf = FIG_DIR / "figure_pathway_trajectories.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"\nSaved: {png}")
    print(f"Saved: {pdf}")
    print(f"Saved: {OUT_DIR / 'pathway_activations_detroit.csv'}")


if __name__ == "__main__":
    main()
