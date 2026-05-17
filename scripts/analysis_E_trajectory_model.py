"""Analysis E — Trajectory transformer for per-patient PE prediction.

Each woman is treated as a variable-length sequence of plasma samples
ordered by gestational age. A small transformer (1 layer, 2 heads,
d_model=64) aggregates the sequence and predicts PE at the patient level.

We compare against the sample-level elastic-net baseline collapsed to
patient level by mean of per-sample probabilities. Same patient-grouped
5-fold CV as the rest of the project, so AUCs are directly comparable.

The script trains separately per cohort (Stanford and Detroit) and saves
out-of-fold per-patient predictions plus a summary JSON.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_all, common_proteins
from src.data.torch_dataset import fit_log2_zscore, apply_log2_zscore
from src.preprocessing.transforms import build_matrix, make_protein_pipeline
from src.models.trajectory_transformer import (
    TrajectoryTransformer, TrajectoryTransformerConfig,
)
from src.evaluation.metrics import patient_bootstrap_auc

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA_PATH = ROOT / "data" / "raw" / "registry_proteomic_models_preeclampsia.xlsx"
OUT_DIR = ROOT / "results" / "E_trajectory_model"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0


# ---------------------------------------------------------------------------
# Sequence assembly
# ---------------------------------------------------------------------------
def build_sequences(X_raw, y, groups, ga, mean, std,
                    ga_center, ga_scale, max_T=10):
    """Group samples into per-patient sequences and pad to max length."""
    X = apply_log2_zscore(X_raw, mean, std).astype(np.float32)
    ga_z = ((ga - ga_center) / (ga_scale + 1e-6)).astype(np.float32)

    pid_to_seq = {}
    for i, pid in enumerate(groups):
        pid_to_seq.setdefault(int(pid), []).append((float(ga_z[i]), X[i], int(y[i])))

    ids = sorted(pid_to_seq.keys())
    P = X.shape[1]
    n_pat = len(ids)
    T = min(max(len(pid_to_seq[i]) for i in ids), max_T)
    X_seq = np.zeros((n_pat, T, P), dtype=np.float32)
    ga_seq = np.zeros((n_pat, T, 1), dtype=np.float32)
    mask = np.ones((n_pat, T), dtype=bool)            # True = padding
    y_pat = np.zeros(n_pat, dtype=np.float32)

    for k, pid in enumerate(ids):
        samples = sorted(pid_to_seq[pid], key=lambda s: s[0])[:T]
        for t, (g, x, lab) in enumerate(samples):
            X_seq[k, t] = x
            ga_seq[k, t, 0] = g
            mask[k, t] = False
        y_pat[k] = lab
    return np.array(ids), X_seq, ga_seq, mask, y_pat


# ---------------------------------------------------------------------------
# Training a single fold
# ---------------------------------------------------------------------------
def train_transformer(model, X_tr, g_tr, m_tr, y_tr,
                      X_val, g_val, m_val, y_val,
                      epochs=80, lr=1e-3, weight_decay=1e-3,
                      batch_size=16, patience=15):
    """Trains until val AUC plateaus; returns the best state."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()
    n = len(y_tr)
    X_tr_t = torch.from_numpy(X_tr).to(DEVICE)
    g_tr_t = torch.from_numpy(g_tr).to(DEVICE)
    m_tr_t = torch.from_numpy(m_tr).to(DEVICE)
    y_tr_t = torch.from_numpy(y_tr).to(DEVICE)
    X_v_t = torch.from_numpy(X_val).to(DEVICE)
    g_v_t = torch.from_numpy(g_val).to(DEVICE)
    m_v_t = torch.from_numpy(m_val).to(DEVICE)

    best_auc, best_state, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            logits = model(X_tr_t[idx], g_tr_t[idx], m_tr_t[idx])
            loss = bce(logits, y_tr_t[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        # Validation
        model.eval()
        with torch.no_grad():
            v_logits = model(X_v_t, g_v_t, m_v_t).cpu().numpy()
        try:
            auc = roc_auc_score(y_val, v_logits)
        except ValueError:
            auc = float("nan")
        if auc > best_auc + 1e-4:
            best_auc = auc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_auc


def predict(model, X, g, m):
    model.eval()
    with torch.no_grad():
        X_t = torch.from_numpy(X).to(DEVICE)
        g_t = torch.from_numpy(g).to(DEVICE)
        m_t = torch.from_numpy(m).to(DEVICE)
        logits = model(X_t, g_t, m_t).cpu().numpy()
    return 1.0 / (1.0 + np.exp(-logits))


# ---------------------------------------------------------------------------
# Baseline collapsed to patient level
# ---------------------------------------------------------------------------
def baseline_patient_level(matrix):
    """Elastic-net 5-fold OOF, then average per-sample probs per patient."""
    X, y, groups, ga = matrix.X.values, matrix.y, matrix.groups, matrix.ga
    cv = GroupKFold(n_splits=5)
    yt, ys, gp = [], [], []
    for tr, te in cv.split(X, y, groups=groups):
        pipe = Pipeline([
            ("pre", make_protein_pipeline()),
            ("clf", LogisticRegression(penalty="elasticnet", solver="saga",
                                       l1_ratio=0.5, C=1.0, max_iter=5000,
                                       random_state=SEED)),
        ])
        pipe.fit(X[tr], y[tr])
        prob = pipe.predict_proba(X[te])[:, 1]
        yt.append(y[te]); ys.append(prob); gp.append(groups[te])
    yt = np.concatenate(yt); ys = np.concatenate(ys); gp = np.concatenate(gp)
    df = pd.DataFrame({"pid": gp, "y": yt, "p": ys})
    per_pat = (df.groupby("pid")
                 .agg(y=("y", "first"), p_mean=("p", "mean"))
                 .reset_index())
    return per_pat


# ---------------------------------------------------------------------------
# Per-cohort run
# ---------------------------------------------------------------------------
def run_cohort(name, matrix, summary, all_preds):
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f"\n=== {name} ===")
    print(f"  samples: {len(matrix)}  patients: {len(set(matrix.groups))}  "
          f"PE patients: {len({g for g, y in zip(matrix.groups, matrix.y) if y == 1})}")

    # ---- Trajectory transformer with 5-fold CV by patient -----------
    X_raw = matrix.X.values.astype(np.float32)
    y = matrix.y; groups = matrix.groups; ga = matrix.ga

    # Build a patient index list for CV
    pid_order = []
    pid_label = {}
    for g_i, y_i in zip(groups, y):
        if g_i not in pid_label:
            pid_label[g_i] = y_i
            pid_order.append(g_i)
    pid_arr = np.array(pid_order)
    y_pat_all = np.array([pid_label[p] for p in pid_arr])

    cv = GroupKFold(n_splits=5)
    fold_aucs = []
    per_pat_records = []

    # Split is over patients (groups == patient IDs)
    for fold, (tr_idx, te_idx) in enumerate(
        cv.split(pid_arr, y_pat_all, groups=pid_arr)
    ):
        train_pids = set(pid_arr[tr_idx])
        test_pids  = set(pid_arr[te_idx])

        tr_mask = np.array([g in train_pids for g in groups])
        te_mask = np.array([g in test_pids  for g in groups])

        # Standardisation using train statistics only
        mean, std = fit_log2_zscore(X_raw[tr_mask])
        ga_center = ga[tr_mask].mean()
        ga_scale  = ga[tr_mask].std()

        ids_tr, Xs_tr, gs_tr, ms_tr, ys_tr = build_sequences(
            X_raw[tr_mask], y[tr_mask], groups[tr_mask], ga[tr_mask],
            mean, std, ga_center, ga_scale,
        )
        ids_te, Xs_te, gs_te, ms_te, ys_te = build_sequences(
            X_raw[te_mask], y[te_mask], groups[te_mask], ga[te_mask],
            mean, std, ga_center, ga_scale,
        )

        # Internal 80/20 of train for early stopping
        rng = np.random.default_rng(SEED + fold)
        order = rng.permutation(len(ids_tr))
        cut = int(0.85 * len(order))
        ti, vi = order[:cut], order[cut:]

        cfg = TrajectoryTransformerConfig(n_proteins=X_raw.shape[1])
        model = TrajectoryTransformer(cfg).to(DEVICE)

        train_transformer(
            model,
            X_tr=Xs_tr[ti], g_tr=gs_tr[ti], m_tr=ms_tr[ti], y_tr=ys_tr[ti],
            X_val=Xs_tr[vi], g_val=gs_tr[vi], m_val=ms_tr[vi], y_val=ys_tr[vi],
        )
        probs = predict(model, Xs_te, gs_te, ms_te)
        try:
            fold_auc = roc_auc_score(ys_te, probs)
        except ValueError:
            fold_auc = float("nan")
        print(f"  fold {fold}: patient-level AUC = {fold_auc:.3f}")
        fold_aucs.append(fold_auc)
        for pid_i, yt, p in zip(ids_te, ys_te, probs):
            per_pat_records.append({
                "cohort": name, "fold": fold,
                "patient_id": int(pid_i),
                "y_true": int(yt), "y_score_transformer": float(p),
            })

    df = pd.DataFrame(per_pat_records)

    # Baseline collapsed to patient level
    base = baseline_patient_level(matrix)
    base = base.rename(columns={"pid": "patient_id",
                                 "y": "y_true_baseline",
                                 "p_mean": "y_score_baseline"})
    df = df.merge(base, on="patient_id", how="left")
    df.to_csv(OUT_DIR / f"per_patient_predictions_{name}.csv", index=False)

    # Compute aggregate metrics over all OOF patients
    auc_tx = roc_auc_score(df["y_true"], df["y_score_transformer"])
    auc_bl = roc_auc_score(df["y_true"], df["y_score_baseline"])
    boot_tx = patient_bootstrap_auc(
        df["y_true"].to_numpy(), df["y_score_transformer"].to_numpy(),
        df["patient_id"].to_numpy(), n_resamples=1000, random_state=SEED,
    )
    boot_bl = patient_bootstrap_auc(
        df["y_true"].to_numpy(), df["y_score_baseline"].to_numpy(),
        df["patient_id"].to_numpy(), n_resamples=1000, random_state=SEED,
    )

    summary[name] = {
        "n_patients": int(df["patient_id"].nunique()),
        "n_PE": int(df["y_true"].sum()),
        "transformer": {"auc": auc_tx, **boot_tx,
                         "auc_per_fold": fold_aucs},
        "baseline_patient_pool": {"auc": auc_bl, **boot_bl},
        "delta_auc_transformer_minus_baseline": auc_tx - auc_bl,
    }
    print(f"\n  Transformer AUC (patient-level): {auc_tx:.3f}  "
          f"CI [{boot_tx['ci_low']:.3f}, {boot_tx['ci_high']:.3f}]")
    print(f"  Baseline patient-mean AUC:        {auc_bl:.3f}  "
          f"CI [{boot_bl['ci_low']:.3f}, {boot_bl['ci_high']:.3f}]")
    print(f"  Delta (transformer - baseline):   {auc_tx - auc_bl:+.3f}")


def main():
    from torch import nn as _nn  # late import OK
    cohorts = load_all(DATA_PATH)
    common = common_proteins(cohorts)
    m_S = build_matrix(cohorts["stanford"], features=common)
    m_D = build_matrix(cohorts["detroit"],  features=common)

    summary = {"setup": {"device": DEVICE, "seed": SEED}}
    all_preds = []
    run_cohort("stanford", m_S, summary, all_preds)
    run_cohort("detroit",  m_D, summary, all_preds)

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nResults saved to {OUT_DIR}/")


# We need torch.nn imported under a name that the training function expects
import torch.nn as nn

if __name__ == "__main__":
    main()
