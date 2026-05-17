"""Identify the Reactome pathways that drive PE prediction in PathwayNet.

Procedure:
  1. Train a PathwayNet on the full Detroit cohort (largest, most stable).
  2. Capture the high-pathway-layer activations for every sample.
  3. For each high pathway, compute (i) the mean activation in PE vs
     Control and (ii) integrated-gradients attribution toward the
     positive class.
  4. Rank pathways by an interpretability score and save a markdown table
     with biological names.
"""
from __future__ import annotations

import sys
from pathlib import Path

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
OUT_DIR = ROOT / "results" / "interpretability"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
TOP_K = 25


def train_full(model, X, y, c, epochs=150, lr=1e-3, batch_size=64,
               weight_decay=1e-4):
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
        high = out["high"].cpu().numpy()
    return high  # (n, n_high)


def integrated_gradients_high(model, X, c, baseline=None, steps=32):
    """IG attribution at the high-pathway layer level.

    We treat the high pathway activations as the input of interest and
    differentiate the positive logit with respect to them, integrated
    along a straight path from a zero baseline.
    """
    model.eval()
    Xt = torch.from_numpy(X).float().to(DEVICE)
    ct = torch.from_numpy(c).float().to(DEVICE)
    # Pre-compute the high activations once and treat them as the IG input.
    with torch.no_grad():
        low = model.block_low(Xt)
        high = model.block_high(low)
    baseline_h = torch.zeros_like(high) if baseline is None else baseline.to(DEVICE)

    total = torch.zeros_like(high)
    for k in range(1, steps + 1):
        alpha = k / steps
        h_k = (baseline_h + alpha * (high - baseline_h)).detach().clone()
        h_k.requires_grad_(True)
        emb = model.bottleneck(h_k)
        logits = model.classifier(torch.cat([emb, ct], dim=1)).squeeze(-1)
        grad = torch.autograd.grad(logits.sum(), h_k)[0]
        total = total + grad
    ig = (high - baseline_h) * total / steps
    return ig.detach().cpu().numpy()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f"Device: {DEVICE}")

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
    name_map = dict(zip(high_ids, high_names))

    # Preprocess Detroit fully using its own statistics.
    X_raw = m_D.X.values.astype(np.float32)
    mean, std = fit_log2_zscore(X_raw)
    X = apply_log2_zscore(X_raw, mean, std)
    ga = m_D.ga.astype(np.float32).reshape(-1, 1)
    ga_z = ((ga - ga.mean()) / (ga.std() + 1e-6)).astype(np.float32)

    cfg = PathwayNetConfig(n_proteins=X.shape[1], n_low=p2l_soma.shape[1], n_high=l2h.shape[1])
    model = PathwayNet(cfg, p2l_soma, l2h).to(DEVICE)
    print("Training PathwayNet on full Detroit cohort...")
    train_full(model, X, m_D.y.astype(np.float32), ga_z)

    # ---- Activation differences (PE - Control) -------------------------
    H = get_high_activations(model, X, ga_z)         # (n, H)
    is_pe = (m_D.y == 1)
    mean_pe = H[is_pe].mean(axis=0)
    mean_co = H[~is_pe].mean(axis=0)
    act_diff = mean_pe - mean_co
    pooled_std = H.std(axis=0) + 1e-9
    cohens_d = act_diff / pooled_std

    # ---- Integrated Gradients ------------------------------------------
    print("Computing integrated gradients...")
    ig = integrated_gradients_high(model, X, ga_z)   # (n, H)
    # Average absolute attribution per pathway across PE-positive samples.
    ig_pos = np.abs(ig[is_pe]).mean(axis=0)

    df = pd.DataFrame({
        "reactome_id": high_ids,
        "name": high_names,
        "mean_pe": mean_pe,
        "mean_ctrl": mean_co,
        "cohens_d": cohens_d,
        "ig_attribution": ig_pos,
    })
    df["abs_cohens_d"] = df["cohens_d"].abs()
    df_top_cd = df.sort_values("abs_cohens_d", ascending=False).head(TOP_K)
    df_top_ig = df.sort_values("ig_attribution", ascending=False).head(TOP_K)

    df.to_csv(OUT_DIR / "pathway_scores_all.csv", index=False)
    df_top_cd.to_csv(OUT_DIR / "top_pathways_cohens_d.csv", index=False)
    df_top_ig.to_csv(OUT_DIR / "top_pathways_ig.csv", index=False)

    md = ["# Pathway-level interpretability (Detroit-trained PathwayNet)\n",
          "Two complementary rankings of the 151 high-level Reactome pathways:",
          "- **Cohen's d** between PE and Control activations (population-level),",
          "- **Integrated gradients** attribution on PE samples (model-level).",
          "\n## Top pathways by |Cohen's d|\n",
          df_top_cd[["reactome_id", "name", "cohens_d"]].to_markdown(index=False),
          "\n\n## Top pathways by integrated gradients\n",
          df_top_ig[["reactome_id", "name", "ig_attribution"]].to_markdown(index=False),
          "\n"]
    (OUT_DIR / "interpretability_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved to {OUT_DIR}/")
    print("Top 5 by Cohen's d:")
    print(df_top_cd[["name", "cohens_d"]].head(5).to_string(index=False))
    print("\nTop 5 by integrated gradients:")
    print(df_top_ig[["name", "ig_attribution"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
