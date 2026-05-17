"""Preprocessing utilities for the proteomic samples."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.loader import Cohort

LOG_OFFSET = 1.0


def _safe_log2(x):
    return np.log2(np.clip(x, a_min=0.0, a_max=None) + LOG_OFFSET)


def make_protein_pipeline():
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    return Pipeline(steps=[
        ("log2", FunctionTransformer(_safe_log2, validate=False)),
        ("zscore", StandardScaler()),
    ])


@dataclass(frozen=True)
class ModelingMatrix:
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    ga: np.ndarray
    def __len__(self): return len(self.y)


def build_matrix(cohort: Cohort, features=None):
    patient_label = (
        cohort.patients.set_index("ID")["Group"]
        .map({"PE": 1, "Control": 0}).astype(int)
    )
    if patient_label.isna().any():
        bad = cohort.patients.loc[patient_label.isna(), "Group"].unique()
        raise ValueError(f"Unmapped patient group labels: {bad}")
    proteins = list(cohort.protein_meta.index) if features is None else features
    missing = [p for p in proteins if p not in cohort.samples.columns]
    if missing:
        raise KeyError(f"Cohort {cohort.name} missing proteins: {missing[:3]}...")
    samples = cohort.samples
    X = samples[proteins].copy()
    groups = samples["ID"].to_numpy()
    ga = samples["GA"].to_numpy()
    y = patient_label.loc[samples["ID"]].to_numpy()
    return ModelingMatrix(X=X, y=y, groups=groups, ga=ga)
