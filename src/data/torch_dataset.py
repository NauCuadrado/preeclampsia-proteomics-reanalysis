"""PyTorch Datasets for the proteomic samples.

ProteomicDataset returns standardized log2-transformed feature vectors. By
default it has *no* labels: the contrastive pre-training in Stage I uses
only the proteomic measurements.

A helper ``make_pretraining_dataset`` concatenates both cohorts and fits the
log2 + z-score pipeline on the union, which is what Stage I needs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass
class ProteomicDataset(Dataset):
    """A tensor view of a (samples x proteins) matrix.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_proteins)
        Already preprocessed (log2 + z-score). Float32.
    y : ndarray, optional
        Optional binary labels (used only for supervised stages).
    groups : ndarray, optional
        Patient IDs (used by GroupKFold-aware samplers downstream).
    """

    X: np.ndarray
    y: np.ndarray | None = None
    groups: np.ndarray | None = None

    def __post_init__(self):
        self.X = np.asarray(self.X, dtype=np.float32)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.X[idx])
        if self.y is None:
            return x
        return x, int(self.y[idx])


def fit_log2_zscore(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean, std) of log2(X+1) computed on the training rows."""
    Z = np.log2(np.clip(X_train, 0, None) + 1.0)
    return Z.mean(axis=0), Z.std(axis=0) + 1e-9


def apply_log2_zscore(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((np.log2(np.clip(X, 0, None) + 1.0) - mean) / std).astype(np.float32)


def make_pretraining_dataset(matrices: dict) -> tuple[ProteomicDataset, dict]:
    """Concatenate every cohort into a single unlabeled pre-training dataset.

    Returns
    -------
    dataset : ProteomicDataset
        All samples, log2 + z-scored using statistics fit on the union.
    stats : dict
        Mean and std vectors used, so downstream stages can reuse them.
    """
    X_parts = [m.X.values for m in matrices.values()]
    X_raw = np.concatenate(X_parts, axis=0)
    mean, std = fit_log2_zscore(X_raw)
    X = apply_log2_zscore(X_raw, mean, std)
    return ProteomicDataset(X=X), {"mean": mean, "std": std}
