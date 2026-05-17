"""Analysis B — AUC per gestational age window.

Maps the predictive performance of the proteomic signature across
gestational age. For each 4-week window we train an elastic-net
classifier with 5-fold patient-grouped CV (when enough samples are
available) and report the AUC with patient-level bootstrap CI.

The resulting curve is the headline figure of the paper: it tells the
reader exactly when the signature becomes detectable and how it evolves
through pregnancy.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
try:
    from sklearn.exceptions import ConvergenceWarning
except ImportError:
    ConvergenceWarning = Warning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_all, common_proteins
from src.preprocessing.transforms import build_matrix, make_protein_pipeline
from src.evaluation.metrics import patient_bootstrap_auc

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA_PATH = ROOT / "data" / "raw" / "registry_proteomic_models_preeclampsia.xlsx"
OUT_DIR = ROOT / "results" / "B_ga_windows"

WINDOWS = [(4, 8), (8, 12), (12, 16), (16, 20),
           (20, 24), (24, 28), (28, 32), (32, 41)]

# Minimum sample counts required to actually train+evaluate.
MIN_SAMPLES = 25
MIN_PATIENTS = 8
MIN_PE_PATIENTS = 3
MIN_CTRL_PATIENTS = 3
SEED = 0


def make_baseline():
    """The same elastic-net pipeline used in run_baseline.py."""
    return Pipeline([
        ("pre", make_protein_pipeline()),
        ("clf", LogisticRegression(penalty="elasticnet", solver="saga",
                                   l1_ratio=0.5, C=1.0, max_iter=5000,
                                   random_state=SEED)),
    ])


def window_diagnostic(m, lo, hi):
    """Count samples / patients / PE patients inside [lo, hi)."""
    mask = (m.ga >= lo) & (m.ga < hi)
    if mask.sum() == 0:
        return mask, {"n_samples": 0, "n_patients": 0,
                       "n_pe": 0, "n_ctrl": 0}
    pids = m.groups[mask]; ys = m.y[mask]
    unique = set(pids)
    pe = {p for p, y in zip(pids, ys) if y == 1}
    ctrl = {p for p, y in zip(pids, ys) if y == 0}
    return mask, {"n_samples": int(mask.sum()),
                  "n_patients": len(unique),
                  "n_pe": len(pe),
                  "n_ctrl": len(ctrl)}


def evaluate_window(m, lo, hi, label):
    mask, d = window_diagnostic(m, lo, hi)
    n_folds_eff = min(5, d["n_pe"], d["n_ctrl"]) if d["n_pe"] and d["n_ctrl"] else 0
    info = {"cohort": label, "ga_lo": lo, "ga_hi": hi, **d,
            "n_folds_used": n_folds_eff}

    enough = (d["n_samples"] >= MIN_SAMPLES and
              d["n_patients"] >= MIN_PATIENTS and
              d["n_pe"] >= MIN_PE_PATIENTS and
              d["n_ctrl"] >= MIN_CTRL_PATIENTS and
              n_folds_eff >= 2)
    if not enough:
        info.update({"auc": None, "ci_low": None, "ci_high": None,
                     "auc_per_fold": [], "status": "skipped"})
        print(f"  [{label}] {lo}-{hi}w  SKIP  "
              f"(n={d['n_samples']}, PE={d['n_pe']}, Ctrl={d['n_ctrl']})")
        return info

    X = m.X.values[mask]; y = m.y[mask]; groups = m.groups[mask]
    cv = GroupKFold(n_splits=n_folds_eff)
    fold_aucs, all_y, all_p, all_g = [], [], [], []
    for fold, (tr, te) in enumerate(cv.split(X, y, groups=groups)):
        if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
            continue
        clf = make_baseline()
        clf.fit(X[tr], y[tr])
        prob = clf.predict_proba(X[te])[:, 1]
        try:
            auc = roc_auc_score(y[te], prob)
        except ValueError:
            continue
        fold_aucs.append(auc)
        all_y.append(y[te]); all_p.append(prob); all_g.append(groups[te])

    if not fold_aucs:
        info.update({"auc": None, "ci_low": None, "ci_high": None,
                     "auc_per_fold": [], "status": "no_valid_folds"})
        print(f"  [{label}] {lo}-{hi}w  no valid folds")
        return info

    yA = np.concatenate(all_y); pA = np.concatenate(all_p)
    gA = np.concatenate(all_g)
    boot = patient_bootstrap_auc(yA, pA, gA, n_resamples=1000,
                                 random_state=SEED)
    info.update({"auc": boot["auc"], "ci_low": boot["ci_low"],
                 "ci_high": boot["ci_high"],
                 "auc_per_fold": fold_aucs,
                 "auc_mean_folds": float(np.mean(fold_aucs)),
                 "status": "ok"})
    print(f"  [{label}] {lo}-{hi}w  n={d['n_samples']:4d}  "
          f"PE={d['n_pe']:3d}  AUC={boot['auc']:.3f}  "
          f"CI [{boot['ci_low']:.3f}, {boot['ci_high']:.3f}]  "
          f"({len(fold_aucs)} folds)")
    return info


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    cohorts = load_all(DATA_PATH)
    common = common_proteins(cohorts)
    matrices = {n: build_matrix(c, features=common) for n, c in cohorts.items()}

    print(f"Sliding window of 4 weeks. "
          f"Min sample/patient/PE/Ctrl per window: "
          f"{MIN_SAMPLES}/{MIN_PATIENTS}/{MIN_PE_PATIENTS}/{MIN_CTRL_PATIENTS}")
    print(f"Common SOMAmers: {len(common)}")

    rows = []
    for name, m in matrices.items():
        print(f"\n=== {name} ({len(m)} samples) ===")
        for lo, hi in WINDOWS:
            rows.append(evaluate_window(m, lo, hi, name))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "auc_per_ga_window.csv", index=False)

    print("\n=== Summary table ===")
    print(df[["cohort", "ga_lo", "ga_hi", "n_samples", "n_patients",
              "n_pe", "auc", "ci_low", "ci_high", "status"]].to_string(index=False))

    # Save a JSON for later figure generation.
    (OUT_DIR / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"\nResults saved to {OUT_DIR}/")
    print("Use auc_per_ga_window.csv to plot the headline figure (AUC vs GA).")


if __name__ == "__main__":
    main()
