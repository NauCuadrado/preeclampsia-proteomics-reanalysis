"""Analysis C — Decision-curve analysis and clinical operating characteristics.

Translates the headline AUC of Analysis A (Detroit early baseline, AUC 0.83, 95% CI 0.76-0.90)
into the numbers that obstetric reviewers actually want:

  - Operating characteristics (sensitivity, specificity, PPV, NPV) at
    clinically relevant cutoffs (Youden, fixed sens 0.80 and 0.90, F1).
  - Decision-curve analysis (Vickers 2006): net benefit of the model vs
    'treat all' and 'treat none' across thresholds 0.01 - 0.50.
  - Number-needed-to-treat to prevent one PE case assuming aspirin
    relative risk 0.70.
  - PPV / NPV / NNT recalibrated to a realistic population prevalence
    of preeclampsia (~4 %), since the cohorts are case-control enriched.

Runs per cohort (Stanford <20 w and Detroit <20 w) plus a pooled view.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_all, common_proteins
from src.preprocessing.transforms import build_matrix, make_protein_pipeline

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA_PATH = ROOT / "data" / "raw" / "registry_proteomic_models_preeclampsia.xlsx"
OUT_DIR = ROOT / "results" / "C_clinical_translation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 0
GA_CUTOFF = 20.0   # early-trimester restriction
ASPIRIN_RR = 0.70  # relative-risk reduction with low-dose aspirin
POPULATION_PREVALENCE = 0.04  # realistic global PE prevalence


# ---------------------------------------------------------------------------
# Modeling: replicate the early-prediction baseline to get OOF predictions
# ---------------------------------------------------------------------------
def filter_early(m):
    keep = m.ga < GA_CUTOFF
    from src.preprocessing.transforms import ModelingMatrix
    return ModelingMatrix(
        X=m.X.loc[keep].reset_index(drop=True),
        y=m.y[keep], groups=m.groups[keep], ga=m.ga[keep],
    )


def make_pipeline():
    return Pipeline([
        ("pre", make_protein_pipeline()),
        ("clf", LogisticRegression(penalty="elasticnet", solver="saga",
                                   l1_ratio=0.5, C=1.0, max_iter=5000,
                                   random_state=SEED)),
    ])


def oof_predictions(m, label):
    """5-fold patient-grouped CV; returns y_true, y_score, groups."""
    X, y, groups = m.X.values, m.y, m.groups
    cv = GroupKFold(n_splits=5)
    yt, ys, gp = [], [], []
    for fold, (tr, te) in enumerate(cv.split(X, y, groups=groups)):
        pipe = make_pipeline()
        pipe.fit(X[tr], y[tr])
        prob = pipe.predict_proba(X[te])[:, 1]
        yt.append(y[te]); ys.append(prob); gp.append(groups[te])
    return (np.concatenate(yt), np.concatenate(ys), np.concatenate(gp))


# ---------------------------------------------------------------------------
# Clinical operating characteristics
# ---------------------------------------------------------------------------
def metrics_at_cutoff(y_true, y_score, cutoff,
                      pop_prev: float | None = None) -> dict:
    """Confusion-derived metrics at a given probability cutoff."""
    yhat = (y_score >= cutoff).astype(int)
    tp = int(((yhat == 1) & (y_true == 1)).sum())
    fn = int(((yhat == 0) & (y_true == 1)).sum())
    fp = int(((yhat == 1) & (y_true == 0)).sum())
    tn = int(((yhat == 0) & (y_true == 0)).sum())

    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")

    # Apparent prevalence (case-control enriched)
    appr_prev = (tp + fn) / max(len(y_true), 1)
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")

    out = {
        "cutoff": float(cutoff),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "sensitivity": sens, "specificity": spec,
        "ppv_apparent": ppv, "npv_apparent": npv,
        "apparent_prevalence": appr_prev,
        "f1": (2 * sens * ppv / (sens + ppv)) if (sens and ppv) else float("nan"),
    }

    # Recalibrate PPV/NPV to a realistic population prevalence
    # Bayes: PPV* = sens*p / (sens*p + (1-spec)*(1-p))
    if pop_prev is not None and not (np.isnan(sens) or np.isnan(spec)):
        p = pop_prev
        denom_ppv = sens * p + (1 - spec) * (1 - p)
        ppv_pop = (sens * p / denom_ppv) if denom_ppv > 0 else float("nan")
        denom_npv = spec * (1 - p) + (1 - sens) * p
        npv_pop = (spec * (1 - p) / denom_npv) if denom_npv > 0 else float("nan")
        # NNT to prevent one PE case (aspirin RR=0.70 -> ARR = (1-0.70)*PPV_pop)
        arr = (1 - ASPIRIN_RR) * ppv_pop
        nnt = (1 / arr) if arr and arr > 0 else float("nan")
        out.update({
            "ppv_pop4pct": ppv_pop, "npv_pop4pct": npv_pop, "nnt_pop4pct": nnt,
        })
    return out


def youden_cutoff(y_true, y_score):
    fpr, tpr, thr = roc_curve(y_true, y_score)
    j = tpr - fpr
    k = int(np.argmax(j))
    return float(thr[k])


def cutoff_at_sensitivity(y_true, y_score, target_sens):
    """Smallest cutoff achieving sensitivity >= target_sens."""
    fpr, tpr, thr = roc_curve(y_true, y_score)
    # tpr is sensitivity; find first threshold meeting the target
    mask = tpr >= target_sens
    if not mask.any():
        return float(thr[-1])
    # Among thresholds meeting target, pick the one maximizing specificity
    # = smallest fpr; thresholds returned by roc_curve are in decreasing order
    idx = np.where(mask)[0]
    best = idx[np.argmin(fpr[idx])]
    return float(thr[best])


# ---------------------------------------------------------------------------
# Decision-curve analysis (Vickers, 2006)
# ---------------------------------------------------------------------------
def decision_curve(y_true, y_score, thresholds: np.ndarray) -> pd.DataFrame:
    n = len(y_true)
    prev = y_true.mean()
    rows = []
    for pt in thresholds:
        # Net benefit of using the model
        yhat = (y_score >= pt).astype(int)
        tp = ((yhat == 1) & (y_true == 1)).sum()
        fp = ((yhat == 1) & (y_true == 0)).sum()
        nb_model = (tp / n) - (fp / n) * (pt / (1 - pt))
        # Net benefit of 'treat all'
        nb_all = prev - (1 - prev) * (pt / (1 - pt))
        # Net benefit of 'treat none' = 0
        rows.append({"threshold": float(pt),
                     "net_benefit_model": float(nb_model),
                     "net_benefit_treat_all": float(nb_all),
                     "net_benefit_treat_none": 0.0})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_one(name: str, m_early, summary: dict, all_ops: list, all_dca: list):
    print(f"\n=== {name}  (n={len(m_early)} samples, "
          f"{len(set(m_early.groups))} patients, "
          f"PE patients = {len({g for g, y in zip(m_early.groups, m_early.y) if y == 1})}) ===")

    y_true, y_score, groups = oof_predictions(m_early, name)
    auc = roc_auc_score(y_true, y_score)
    print(f"  AUC out-of-fold: {auc:.3f}")

    # Cutoffs of interest
    cutoffs = {
        "Youden":        youden_cutoff(y_true, y_score),
        "Sens >= 0.80":  cutoff_at_sensitivity(y_true, y_score, 0.80),
        "Sens >= 0.90":  cutoff_at_sensitivity(y_true, y_score, 0.90),
    }

    print(f"  {'Cutoff':<14} {'Thr':>6} {'Sens':>6} {'Spec':>6} "
          f"{'PPV_app':>8} {'NPV_app':>8} {'PPV_4%':>8} {'NNT':>7}")
    for label, c in cutoffs.items():
        met = metrics_at_cutoff(y_true, y_score, c,
                                pop_prev=POPULATION_PREVALENCE)
        met["cohort"] = name; met["cutoff_label"] = label
        all_ops.append(met)
        print(f"  {label:<14} {c:6.3f} {met['sensitivity']:6.2f} "
              f"{met['specificity']:6.2f} {met['ppv_apparent']:8.2f} "
              f"{met['npv_apparent']:8.2f} {met['ppv_pop4pct']:8.3f} "
              f"{met['nnt_pop4pct']:7.1f}")

    # Decision-curve
    thr = np.linspace(0.01, 0.50, 50)
    dca = decision_curve(y_true, y_score, thr)
    dca.insert(0, "cohort", name)
    all_dca.append(dca)

    summary[name] = {
        "n_samples": int(len(m_early)),
        "n_patients": int(len(set(m_early.groups))),
        "auc": float(auc),
        "cutoffs": {k: float(v) for k, v in cutoffs.items()},
    }


def main():
    cohorts = load_all(DATA_PATH)
    common = common_proteins(cohorts)
    m_S = filter_early(build_matrix(cohorts["stanford"], features=common))
    m_D = filter_early(build_matrix(cohorts["detroit"], features=common))

    summary = {"setup": {"ga_cutoff": GA_CUTOFF,
                         "aspirin_rr": ASPIRIN_RR,
                         "population_prevalence": POPULATION_PREVALENCE,
                         "seed": SEED}}
    all_ops, all_dca = [], []

    run_one("stanford_early", m_S, summary, all_ops, all_dca)
    run_one("detroit_early",  m_D, summary, all_ops, all_dca)

    # ---- Save -----------------------------------------------------------
    pd.DataFrame(all_ops).to_csv(OUT_DIR / "operating_characteristics.csv",
                                 index=False)
    pd.concat(all_dca, ignore_index=True).to_csv(
        OUT_DIR / "decision_curve.csv", index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nResults saved to {OUT_DIR}/")
    print(" - operating_characteristics.csv")
    print(" - decision_curve.csv")
    print(" - summary.json")


if __name__ == "__ma