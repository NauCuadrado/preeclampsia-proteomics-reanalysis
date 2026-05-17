"""Stage II — train PathwayNet on each cohort and across cohorts.

Same validation scheme as the elastic-net baseline (run_baseline.py):
    - Internal: 5-fold GroupKFold by patient, per cohort.
    - External: train on one cohort fully, evaluate on the other.

The Stage II model differs from the baseline in *what* it is, not in
*how* it is validated, so the numbers go straight into the comparison
table at the end of the project.
"""
from __future__ import annotations

import json
import sys
import time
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
from src.evaluation.metrics import patient_bootstrap_auc


DATA_PATH = ROOT / "data" / "raw" / "registry_proteomic_models_preeclampsia.xlsx"
MASKS_PATH = ROOT / "data" / "processed" / "pathway_masks.npz"
SOMA_MAP_PATH = ROOT / "data" / "processed" / "soma_to_uniprot.npz"
OUT_DIR = ROOT / "results" / "stage2_pathway"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------
def train_model(
    model: PathwayNet,
    X_train: np.ndarray, y_train: np.ndarray, c_train: np.ndarray,
    X_val: np.ndarray,   y_val: np.ndarray,   c_val: np.ndarray,
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 15,
) -> dict:
    """Train one fold and return the best-val state plus a small log."""
    Xt = torch.from_numpy(X_train).float()
    yt = torch.from_numpy(y_train).float()
    ct = torch.from_numpy(c_train).float()
    Xv = torch.from_numpy(X_val).float().to(DEVICE)
    yv = torch.from_numpy(y_val).float().to(DEVICE)
    cv = torch.from_numpy(c_val).float().to(DEVICE)

    ds = torch.utils.data.TensorDataset(Xt, yt, ct)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    bce = torch.nn.BCEWithLogitsLoss()

    best_auc, best_state, bad = -1.0, None, 0
    log = []
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb, cb in loader:
            xb, yb, cb = xb.to(DEVICE), yb.to(DEVICE), cb.to(DEVICE)
            logits = model(xb, cb)
            loss = bce(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()

        model.eval()
        with torch.no_grad():
            v_logits = model(Xv, cv).cpu().numpy()
        try:
            auc = roc_auc_score(y_val, v_logits)
        except ValueError:
            auc = float("nan")
        log.append({"epoch": ep, "val_auc": auc})

        if auc > best_auc + 1e-4:
            best_auc = auc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    return {"best_auc": best_auc, "log": log, "stopped_at": len(log)}


def predict(model: PathwayNet, X: np.ndarray, c: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        X_t = torch.from_numpy(X).float().to(DEVICE)
        c_t = torch.from_numpy(c).float().to(DEVICE)
        logits = model(X_t, c_t).cpu().numpy()
    return 1.0 / (1.0 + np.exp(-logits))


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def make_model(n_soma: int, p2l: np.ndarray, l2h: np.ndarray) -> PathwayNet:
    cfg = PathwayNetConfig(
        n_proteins=n_soma, n_low=p2l.shape[1], n_high=l2h.shape[1],
    )
    return PathwayNet(cfg, p2l, l2h).to(DEVICE)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f"Device: {DEVICE}")

    # ---- Load data + masks ---------------------------------------------
    cohorts = load_all(DATA_PATH)
    common = common_proteins(cohorts)
    matrices = {n: build_matrix(c, features=common) for n, c in cohorts.items()}

    masks = np.load(MASKS_PATH, allow_pickle=True)
    smap = np.load(SOMA_MAP_PATH, allow_pickle=True)
    ordered_uniprot = list(masks["uniprot_ids"])
    soma_uniprot = list(smap["uniprots"])
    soma_ids = list(smap["somaids"])
    assert soma_ids == common, "SomaId ordering mismatch — rebuild masks."

    # Lift the protein-to-low mask onto the 1116 SOMAmer space.
    p2l_soma = somaid_to_protein_mask(
        protein_to_low=masks["protein_to_low"],
        soma_uniprot=soma_uniprot,
        ordered_uniprot=ordered_uniprot,
    )
    l2h = masks["low_to_high"]
    print(f"Mask shapes: SOMAmer->low {p2l_soma.shape}, low->high {l2h.shape}")

    summary = {"internal": {}, "cross_cohort": {}}
    fold_records: list[dict] = []
    xc_records: list[dict] = []

    # ---- Internal cross-validation per cohort --------------------------
    for name, m in matrices.items():
        print(f"\n[internal CV] cohort = {name}  n={len(m)} samples")
        X_raw = m.X.values.astype(np.float32)
        y = m.y.astype(np.float32)
        groups = m.groups
        ga = m.ga.astype(np.float32).reshape(-1, 1)

        cv = GroupKFold(n_splits=5)
        fold_preds, fold_groups, fold_aucs = [], [], []
        for fold, (tr, te) in enumerate(cv.split(X_raw, y, groups=groups)):
            mean, std = fit_log2_zscore(X_raw[tr])
            X_tr = apply_log2_zscore(X_raw[tr], mean, std)
            X_te = apply_log2_zscore(X_raw[te], mean, std)
            ga_tr = (ga[tr] - ga[tr].mean()) / (ga[tr].std() + 1e-6)
            ga_te = (ga[te] - ga[tr].mean()) / (ga[tr].std() + 1e-6)

            # 80/20 split inside train for early stopping by val AUC.
            rng = np.random.default_rng(SEED + fold)
            idx = rng.permutation(len(tr))
            cut = int(0.8 * len(tr))
            ti, vi = idx[:cut], idx[cut:]

            torch.manual_seed(SEED + fold)
            model = make_model(X_raw.shape[1], p2l_soma, l2h)
            train_model(
                model,
                X_train=X_tr[ti], y_train=y[tr][ti], c_train=ga_tr[ti],
                X_val=X_tr[vi],   y_val=y[tr][vi],   c_val=ga_tr[vi],
            )
            prob = predict(model, X_te, ga_te)
            try:
                auc = roc_auc_score(y[te], prob)
            except ValueError:
                auc = float("nan")
            print(f"  fold {fold}: AUC = {auc:.3f}")
            fold_aucs.append(auc)
            fold_preds.append(prob); fold_groups.append(groups[te])
            for yt, p, g in zip(y[te], prob, groups[te]):
                fold_records.append({
                    "cohort": name, "fold": fold,
                    "patient_id": int(g), "y_true": int(yt), "y_score": float(p),
                })

        y_all = np.concatenate([y[gi] for gi in [t for _, t in GroupKFold(n_splits=5).split(X_raw, y, groups=groups)]])
        p_all = np.concatenate(fold_preds)
        g_all = np.concatenate(fold_groups)
        boot = patient_bootstrap_auc(y_all, p_all, g_all, n_resamples=1000,
                                     random_state=SEED)
        summary["internal"][name] = {
            "auc_per_fold": fold_aucs,
            "auc_mean": float(np.nanmean(fold_aucs)),
            "auc_std": float(np.nanstd(fold_aucs)),
            **boot,
        }
        print(f"  pooled AUC: {boot['auc']:.3f}  "
              f"(95 % CI {boot['ci_low']:.3f}-{boot['ci_high']:.3f})")

    # ---- Cross-cohort evaluation --------------------------------------
    for src, tgt in [("stanford", "detroit"), ("detroit", "stanford")]:
        print(f"\n[cross-cohort] train={src}, test={tgt}")
        msrc, mtgt = matrices[src], matrices[tgt]
        X_src = msrc.X.values.astype(np.float32)
        X_tgt = mtgt.X.values.astype(np.float32)

        mean, std = fit_log2_zscore(X_src)
        X_tr = apply_log2_zscore(X_src, mean, std)
        X_te = apply_log2_zscore(X_tgt, mean, std)
        ga_src = msrc.ga.astype(np.float32).reshape(-1, 1)
        ga_tgt = mtgt.ga.astype(np.float32).reshape(-1, 1)
        gmean, gstd = ga_src.mean(), ga_src.std() + 1e-6
        ga_tr = (ga_src - gmean) / gstd
        ga_te = (ga_tgt - gmean) / gstd

        rng = np.random.default_rng(SEED)
        idx = rng.permutation(len(X_tr))
        cut = int(0.8 * len(X_tr))
        ti, vi = idx[:cut], idx[cut:]

        torch.manual_seed(SEED)
        model = make_model(X_src.shape[1], p2l_soma, l2h)
        train_model(
            model,
            X_train=X_tr[ti], y_train=msrc.y[ti].astype(np.float32), c_train=ga_tr[ti],
            X_val=X_tr[vi],   y_val=msrc.y[vi].astype(np.float32),   c_val=ga_tr[vi],
        )
        prob = predict(model, X_te, ga_te)
        boot = patient_bootstrap_auc(mtgt.y, prob, mtgt.groups,
                                     n_resamples=1000, random_state=SEED)
        summary["cross_cohort"][f"{src}->{tgt}"] = boot
        print(f"  AUC: {boot['auc']:.3f}  "
              f"(95 % CI {boot['ci_low']:.3f}-{boot['ci_high']:.3f})")
        for yt, p, g in zip(mtgt.y, prob, mtgt.groups):
            xc_records.append({
                "train_cohort": src, "test_cohort": tgt,
                "patient_id": int(g), "y_true": int(yt), "y_score": float(p),
            })

    pd.DataFrame(fold_records).to_csv(OUT_DIR / "fold_predictions.csv", index=False)
    pd.DataFrame(xc_records).to_csv(OUT_DIR / "cross_cohort.csv", index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nResults saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
