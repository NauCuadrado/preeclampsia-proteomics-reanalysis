"""Stage III — joint training of PathwayNet under Invariant Risk Minimization.

Both cohorts are seen during training simultaneously, with the cohort label
acting as the IRM environment. We use 5-fold GroupKFold *per cohort*, so
that the AUC numbers are comparable to the internal validation of the
baseline (run_baseline.py) and Stage II (train_stage2.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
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
from src.models.irm import irm_loss
from src.evaluation.metrics import patient_bootstrap_auc


DATA_PATH = ROOT / "data" / "raw" / "registry_proteomic_models_preeclampsia.xlsx"
MASKS_PATH = ROOT / "data" / "processed" / "pathway_masks.npz"
SOMA_MAP_PATH = ROOT / "data" / "processed" / "soma_to_uniprot.npz"
OUT_DIR = ROOT / "results" / "stage3_irm"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
N_FOLDS = 5


def make_model(n_soma, p2l, l2h):
    cfg = PathwayNetConfig(n_proteins=n_soma, n_low=p2l.shape[1], n_high=l2h.shape[1])
    return PathwayNet(cfg, p2l, l2h).to(DEVICE)


def split_cohort_folds(matrix, seed):
    """Return list of (train_idx, test_idx) per fold for a single cohort."""
    cv = GroupKFold(n_splits=N_FOLDS)
    return list(cv.split(matrix.X.values, matrix.y, groups=matrix.groups))


def standardize(X_train_raw, X_test_raw):
    mean, std = fit_log2_zscore(X_train_raw)
    return apply_log2_zscore(X_train_raw, mean, std), apply_log2_zscore(X_test_raw, mean, std)


def train_joint_irm(
    model,
    X_S, y_S, c_S,
    X_D, y_D, c_D,
    epochs=120,
    lr=1e-3,
    weight_decay=1e-4,
    batch_size=32,
    lambda_start=0.1,
    lambda_end=10.0,
    anneal_epochs=50,
):
    """Train one model on both cohorts under IRM."""
    Xs = torch.from_numpy(X_S).float().to(DEVICE)
    ys = torch.from_numpy(y_S).float().to(DEVICE)
    cs = torch.from_numpy(c_S).float().to(DEVICE)
    Xd = torch.from_numpy(X_D).float().to(DEVICE)
    yd = torch.from_numpy(y_D).float().to(DEVICE)
    cd = torch.from_numpy(c_D).float().to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n_s, n_d = len(Xs), len(Xd)
    log = []
    for ep in range(1, epochs + 1):
        model.train()
        # Anneal lambda from low to high over the first ``anneal_epochs`` epochs.
        progress = min(ep / max(anneal_epochs, 1), 1.0)
        lam = lambda_start * (lambda_end / lambda_start) ** progress

        # Mini-batches: independent random orderings per cohort, same size.
        bs = min(batch_size, n_s)
        perm_s = torch.randperm(n_s, device=DEVICE)
        perm_d = torch.randperm(n_d, device=DEVICE)
        steps = max(1, min(n_s, n_d) // bs)
        ep_loss = 0.0
        for step in range(steps):
            i_s = perm_s[step * bs : (step + 1) * bs]
            i_d = perm_d[step * bs : (step + 1) * bs]
            logits_s = model(Xs[i_s], cs[i_s])
            logits_d = model(Xd[i_d], cd[i_d])
            loss, parts = irm_loss(
                env_logits=[logits_s, logits_d],
                env_targets=[ys[i_s], yd[i_d]],
                penalty_weight=lam,
            )
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += float(loss.detach())
        log.append({"epoch": ep, "lambda": lam, "loss": ep_loss / steps})
    return log


def predict(model, X, c):
    model.eval()
    with torch.no_grad():
        X_t = torch.from_numpy(X).float().to(DEVICE)
        c_t = torch.from_numpy(c).float().to(DEVICE)
        logits = model(X_t, c_t).cpu().numpy()
    return 1.0 / (1.0 + np.exp(-logits))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f"Device: {DEVICE}")

    # ---- Load -----------------------------------------------------------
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

    folds_S = split_cohort_folds(m_S, SEED)
    folds_D = split_cohort_folds(m_D, SEED)

    pred_S, pred_D = [], []
    yS_all, yD_all, gS_all, gD_all = [], [], [], []

    for k in range(N_FOLDS):
        print(f"\n[IRM fold {k}]")
        trS, teS = folds_S[k]
        trD, teD = folds_D[k]

        XS_tr, XS_te = standardize(m_S.X.values[trS], m_S.X.values[teS])
        XD_tr, XD_te = standardize(m_D.X.values[trD], m_D.X.values[teD])

        # Standardize GA per fold using train statistics of each cohort.
        gaS_tr = m_S.ga[trS]; gaS_te = m_S.ga[teS]
        gaD_tr = m_D.ga[trD]; gaD_te = m_D.ga[teD]
        gaS_m, gaS_s = gaS_tr.mean(), gaS_tr.std() + 1e-6
        gaD_m, gaD_s = gaD_tr.mean(), gaD_tr.std() + 1e-6
        cS_tr = ((gaS_tr - gaS_m) / gaS_s).reshape(-1, 1).astype(np.float32)
        cS_te = ((gaS_te - gaS_m) / gaS_s).reshape(-1, 1).astype(np.float32)
        cD_tr = ((gaD_tr - gaD_m) / gaD_s).reshape(-1, 1).astype(np.float32)
        cD_te = ((gaD_te - gaD_m) / gaD_s).reshape(-1, 1).astype(np.float32)

        torch.manual_seed(SEED + k)
        model = make_model(XS_tr.shape[1], p2l_soma, l2h)
        train_joint_irm(
            model,
            X_S=XS_tr.astype(np.float32),
            y_S=m_S.y[trS].astype(np.float32), c_S=cS_tr,
            X_D=XD_tr.astype(np.float32),
            y_D=m_D.y[trD].astype(np.float32), c_D=cD_tr,
        )
        pS = predict(model, XS_te.astype(np.float32), cS_te)
        pD = predict(model, XD_te.astype(np.float32), cD_te)

        aS = roc_auc_score(m_S.y[teS], pS) if len(set(m_S.y[teS])) > 1 else float("nan")
        aD = roc_auc_score(m_D.y[teD], pD) if len(set(m_D.y[teD])) > 1 else float("nan")
        print(f"  Stanford test AUC = {aS:.3f}   Detroit test AUC = {aD:.3f}")

        pred_S.append(pS); yS_all.append(m_S.y[teS]); gS_all.append(m_S.groups[teS])
        pred_D.append(pD); yD_all.append(m_D.y[teD]); gD_all.append(m_D.groups[teD])

    # ---- Aggregate ------------------------------------------------------
    pS = np.concatenate(pred_S); yS = np.concatenate(yS_all); gS = np.concatenate(gS_all)
    pD = np.concatenate(pred_D); yD = np.concatenate(yD_all); gD = np.concatenate(gD_all)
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

    print(f"\n=== Stage III (IRM, joint training) ===")
    print(f"Stanford: AUC {boot_S['auc']:.3f}  "
          f"(95 % CI {boot_S['ci_low']:.3f}-{boot_S['ci_high']:.3f})")
    print(f"Detroit : AUC {boot_D['auc']:.3f}  "
          f"(95 % CI {boot_D['ci_low']:.3f}-{boot_D['ci_high']:.3f})")
    print(f"\nResults saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
