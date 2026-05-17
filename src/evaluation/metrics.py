"""Evaluation metrics with patient-aware bootstrap confidence intervals.

When a single woman contributes multiple plasma samples, a naive bootstrap
that resamples *samples* inflates effective sample size and yields confidence
intervals that are too narrow. Resampling *patients* (and then taking all of
that patient's samples) gives a valid CI.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def patient_bootstrap_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    groups: np.ndarray,
    n_resamples: int = 1000,
    random_state: int = 0,
) -> dict:
    """AUC with patient-level bootstrap 95 % CI.

    Returns
    -------
    dict with keys:
        - 'auc'    : point estimate on the full sample
        - 'mean'   : bootstrap mean
        - 'ci_low' : 2.5th percentile
        - 'ci_high': 97.5th percentile
        - 'n_resamples'
    """
    rng = np.random.default_rng(random_state)
    unique_patients = np.unique(groups)

    point = float(roc_auc_score(y_true, y_score))

    aucs = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        sampled = rng.choice(unique_patients, size=len(unique_patients), replace=True)
        # Build mask: include every sample whose group is in `sampled`.
        # Using a Counter-style approach to handle duplicated patients.
        idx_list = []
        for pid in sampled:
            idx_list.append(np.where(groups == pid)[0])
        idx = np.concatenate(idx_list)
        y_b = y_true[idx]
        s_b = y_score[idx]
        # Skip resamples without both classes (rare but possible with small n).
        if len(np.unique(y_b)) < 2:
            aucs[i] = np.nan
            continue
        aucs[i] = roc_auc_score(y_b, s_b)

    aucs = aucs[~np.isnan(aucs)]
    return {
        "auc": point,
        "mean": float(np.mean(aucs)),
        "ci_low": float(np.percentile(aucs, 2.5)),
        "ci_high": float(np.percentile(aucs, 97.5)),
        "n_resamples": int(len(aucs)),
    }


def summarize_folds(folds) -> dict:
    """Aggregate FoldResult objects into a single AUC summary across folds."""
    aucs = np.array([f.auc for f in folds])
    return {
        "auc_mean":   float(aucs.mean()),
        "auc_std":    float(aucs.std(ddof=1)) if len(aucs) > 1 else 0.0,
        "auc_per_fold": aucs.tolist(),
    }
