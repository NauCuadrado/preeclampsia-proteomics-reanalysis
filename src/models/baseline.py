"""Elastic-net baseline for the cross-cohort PE prediction task.

This module reproduces the baseline of Ghaemi et al. (2022) in a way that is
easy to compare against the deep-learning stages we develop later.

* Internal validation: GroupKFold by patient (no woman appears in both train
  and test).
* Hyperparameter search: an inner GridSearchCV over ``C`` and ``l1_ratio``.
* External validation: train on one cohort in full and evaluate on the other.

We deliberately keep the API thin so the same training/evaluation harness can
be reused by future, more complex models.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline

from src.preprocessing.transforms import make_protein_pipeline

# Silence deprecation noise from scikit-learn >= 1.8. The behaviour is
# unchanged for our use case; we will migrate to the new API when 1.10 lands.
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=ConvergenceWarning)


# Hyperparameter grid. Small on purpose — we want a reproducible reference,
# not a tuned-to-death number. Anything new we propose must beat this with
# the same level of search effort.
DEFAULT_GRID = {
    "clf__C":        [0.01, 0.1, 1.0, 10.0],
    "clf__l1_ratio": [0.1, 0.5, 0.9],
}


def make_elastic_net(random_state: int = 0) -> Pipeline:
    """Standard preprocessing + elastic-net logistic regression."""
    protein_pipe = make_protein_pipeline()
    clf = LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        l1_ratio=0.5,           # placeholder; overridden by GridSearchCV
        C=1.0,
        max_iter=5_000,
        random_state=random_state,
    )
    return Pipeline(steps=[("pre", protein_pipe), ("clf", clf)])


def tune_elastic_net(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    grid: dict | None = None,
    inner_splits: int = 3,
    random_state: int = 0,
) -> GridSearchCV:
    """Run an inner GroupKFold GridSearchCV and return the fitted searcher.

    The searcher's ``best_estimator_`` is the model to use on the held-out
    fold (or on the full training cohort for the cross-cohort evaluation).
    """
    grid = grid or DEFAULT_GRID
    cv = GroupKFold(n_splits=inner_splits)
    search = GridSearchCV(
        estimator=make_elastic_net(random_state=random_state),
        param_grid=grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y, groups=groups)
    return search


@dataclass
class FoldResult:
    """Per-fold record of the outer cross-validation."""

    fold: int
    best_params: dict
    auc: float
    y_true: np.ndarray = field(repr=False)
    y_score: np.ndarray = field(repr=False)
    test_groups: np.ndarray = field(repr=False)


def cross_validate_internal(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    outer_splits: int = 5,
    inner_splits: int = 3,
    grid: dict | None = None,
    random_state: int = 0,
) -> list[FoldResult]:
    """Nested GroupKFold cross-validation within a single cohort."""
    from sklearn.metrics import roc_auc_score

    outer_cv = GroupKFold(n_splits=outer_splits)
    out: list[FoldResult] = []

    for fold, (tr, te) in enumerate(outer_cv.split(X, y, groups=groups)):
        search = tune_elastic_net(
            X[tr], y[tr], groups[tr],
            grid=grid,
            inner_splits=inner_splits,
            random_state=random_state,
        )
        prob = search.predict_proba(X[te])[:, 1]
        out.append(
            FoldResult(
                fold=fold,
                best_params=search.best_params_,
                auc=roc_auc_score(y[te], prob),
                y_true=y[te],
                y_score=prob,
                test_groups=groups[te],
            )
        )
    return out


def cross_cohort_evaluate(
    train_X: np.ndarray,
    train_y: np.ndarray,
    train_groups: np.ndarray,
    test_X: np.ndarray,
    test_y: np.ndarray,
    grid: dict | None = None,
    inner_splits: int = 3,
    random_state: int = 0,
) -> dict:
    """Train on the full source cohort, evaluate on the target cohort."""
    from sklearn.metrics import roc_auc_score

    search = tune_elastic_net(
        train_X, train_y, train_groups,
        grid=grid,
        inner_splits=inner_splits,
        random_state=random_state,
    )
    prob = search.predict_proba(test_X)[:, 1]
    return {
        "best_params": search.best_params_,
        "auc": float(roc_auc_score(test_y, prob)),
        "y_true": test_y,
        "y_score": prob,
    }
