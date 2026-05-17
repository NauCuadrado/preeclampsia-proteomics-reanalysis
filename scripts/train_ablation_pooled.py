"""Ablation — joint training on pooled cohorts WITHOUT the IRM penalty.

Identical setup to scripts/train_stage3_irm.py, but the loss is just plain
binary cross-entropy. The only difference is the absence of the IRM
penalty term. Comparing this to Stage III isolates the contribution of
IRM beyond simply having more training data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_all, common_proteins
from src.data.torch_dataset import fit_log2_zscore, apply_log2_zscore
from src.preprocessing.transforms import build_matrix
from src.models.pathway_net import (
    PathwayNet, PathwayNetConfig, somaid_to_protein_mask,
)
from src.evaluation.metrics import patient_bootstrap_auc


DATA_PATH = ROOT / "data" / "raw" / "registry_proteomic_models_preeclampsia.xlsx"
MASKS_PATH = ROOT / "data" / "processed" / "pathway_masks.npz"
SOMA_MAP_PATH = ROOT / "data" / "processed" / "soma_to_uniprot.npz"
OUT_DIR = ROOT / "results" / "ablation_pooled"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
N_FOLDS = 5


def make_model(n_soma, p2l, l2h):
    cfg = PathwayNetConfig(n_proteins=n_soma, n_low=p2l.shape[1], n_high=l2h.shape[1])
    return PathwayNet(cfg, p2l, l2h).to(DEVICE)


def train_pooled(model, X, y, c, epochs=120, lr=1e-3, weight_decay=1e-4, batch_size=64):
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


def predict(model, X, c):
    model.eval()
    with torch.no_grad():
        Xt = torch.from_numpy(X).float().to(DEVICE)
        ct = torch.from_numpy(c).float().to(DEVICE)
        logits = model(Xt, ct).cpu().numpy()
    return 1.0 / (1.0 + np.exp(-logits))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f"Device: {DEVICE}")

    cohorts = load_all(DATA_PATH)
    common = common_proteins(cohorts)
    m_S = build_matrix(cohorts["stanford"], features=common)
    m_D = build_matrix(cohorts["detroit"], features=common)

    masks = np.load(MASKS_PATH, allow_pickle=True)
    smap = np.load(SOMA_MAP_PATH, allow_pickle=True)
    p2l_soma = somaid_to_protein_mask(
        protein_to_low=masks["protein_to_low"],
        soma_uniprot=list(smap["uniprots"]),
        ordered_uniprot=list(masks["uniprot_ids"]),
    )
    l2h = masks["low_to_high"]
    print(f"Masks: SOMAmer->low {p2l_soma.shape}, low->high {l2h.shape}")

    cv = GroupKFold(n_splits=N_FOLDS)
    folds_S = list(cv.split(m_S.X.values, m_S.y, groups=m_S.groups))
    folds_D = list(cv.split(m_D.X.values, m_D.y, groups=m_D.groups))

    pS, pD, yS_all, yD_all, gS_all, gD_all = [], [], [], [], [], []
    for k in range(N_FOLDS):
        print(f"\n[ablation fold {k}]")
        trS, teS = folds_S[k]
        trD, teD = folds_D[k]

        # Per-cohort standardization with cohort-specific train stats.
        XS_tr_raw = m_S.X.values[trS]; XS_te_raw = m_S.X.values[teS]
        XD_tr_raw = m_D.X.values[trD]; XD_te_raw = m_D.X.values[teD]
        mS, sS = fit_log2_zscore(XS_tr_raw)
        mD, sD = fit_log2_zscore(XD_tr_raw)
        XS_tr = apply_log2_zscore(XS_tr_raw, mS, sS)
        XD_tr = apply_log2_zscore(XD_tr_raw, mD, sD)
        XS_te = apply_log2_zscore(XS_te_raw, mS, sS)
        XD_te = apply_log2_zscore(XD_te_raw, mD, sD)

        gaS_tr = m_S.ga[trS]; gaS_te = m_S.ga[teS]
        gaD_tr = m_D.ga[trD]; gaD_te = m_D.ga[teD]
        gSm, gSs = gaS_tr.mean(), gaS_tr.std() + 1e-6
        gDm, gDs = gaD_tr.mean(), gaD_tr.std() + 1e-6
        cS_tr = ((gaS_tr - gSm) / gSs).reshape(-1, 1).astype(np.float32)
        cD_tr = ((gaD_tr - gDm) / gDs).reshape(-1, 1).astype(np.float32)
        cS_te = ((gaS_te - gSm) / gSs).reshape(-1, 1).astype(np.float32)
        cD_te = ((gaD_te - gDm) / gDs).reshape(-1, 1).astype(np.float32)

        # Pool train sets.
        X_tr = np.vstack([XS_tr.astype(np.float32), XD_tr.astype(np.float32)])
        y_tr = np.concatenate([m_S.y[trS], m_D.y[trD]]).astype(np.float32)
        c_tr = np.vstack([cS_tr, cD_tr])

        torch.manual_seed(SEED + k)
        model = make_model(X_tr.shape[1], p2l_soma, l2h)
        train_pooled(model, X_tr, y_tr, c_tr)

        p_s = predict(model, XS_te.astype(np.float32), cS_te)
        p_d = predict(model, XD_te.astype(np.float32), cD_te)
        try:
            aS = roc_auc_score(m_S.y[teS], p_s)
        except ValueError:
            aS = float("nan")
        try:
            aD = roc_auc_score(m_D.y[teD], p_d)
        except ValueError:
            aD = float("nan")
        print(f"  Stanford AUC = {aS:.3f}   Detroit AUC = {aD:.3f}")

        pS.append(p_s); pD.append(p_d)
        yS_all.append(m_S.y[teS]); yD_all.append(m_D.y[teD])
        gS_all.append(m_S.groups[teS]); gD_all.append(m_D.groups[teD])

    pS = np.concatenate(pS); pD = np.concatenate(pD)
    yS = np.concatenate(yS_all); yD = np.concatenate(yD_all)
    gS = np.concatenate(gS_all); gD = np.concatenate(gD_all)
    boot_S = patient_bootstrap_auc(yS, pS, gS, n_resamples=1000, random_state=SEED)
    boot_D = patient_bootstrap_auc(yD, pD, gD, n_resamples=1000, random_state=SEED)

    summary = {"stanford": boot_S, "detroit": boot_D}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame({
        "cohort": ["stanford"] * len(yS) + ["detroit"] * len(yD),
        "patient_id": list(gS) + list(gD),
        "y_true": list(yS) + list(yD),
        "y_score": list(pS) + list(pD),
    }).to_csv(OUT_DIR / "predictions.csv", index=False)

    print("\n=== Ablation (pooled training, no IRM) ===")
    print(f"Stanford: AUC {boot_S['auc']:.3f}  "
          f"(95 % CI {boot_S['ci_low']:.3f}-{boot_S['ci_high']:.3f})")
    print(f"Detroit : AUC {boot_D['auc']:.3f}  "
          f"(95 % CI {boot_D['ci_low']:.3f}-{boot_D['ci_high']:.3f})")
    print(f"\nResults saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
