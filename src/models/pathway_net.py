"""PathwayNet: a P-NET-style biologically informed neural network.

Stage II of the cross-cohort PE prediction pipeline. The architecture is a
shallow MLP whose connectivity between layers is constrained by the
Reactome pathway hierarchy:

    proteins  --(protein -> low_pathway mask)-->  low pathway nodes
              --(low -> high_pathway mask)----->  high pathway nodes
              --(dense)-----------------------> bottleneck
              --(concat with clinical)--------> classifier

Because the masks are sparse and biologically grounded, the model has
strong inductive bias and the intermediate activations are directly
interpretable as pathway-level signals.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


class MaskedLinear(nn.Module):
    """A linear layer whose weight matrix is element-wise masked.

    The mask is stored as a non-trainable buffer. During the forward pass
    we compute ``y = (W * mask) @ x + b`` so that gradients only flow
    through the connections allowed by the mask.
    """

    def __init__(self, mask: np.ndarray):
        super().__init__()
        # mask: (in_dim, out_dim), binary.
        m = torch.as_tensor(mask, dtype=torch.float32)
        in_dim, out_dim = m.shape
        self.in_features = in_dim
        self.out_features = out_dim
        # Glorot-style init scaled by fan-in via the mask itself.
        fan_in = m.sum(dim=0).clamp(min=1.0)  # active inputs per output
        std = (2.0 / fan_in).sqrt() * 0.5
        W = torch.randn(in_dim, out_dim) * std
        self.weight = nn.Parameter(W)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.register_buffer("mask", m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ (self.weight * self.mask) + self.bias

    def active_fraction(self) -> float:
        return float(self.mask.mean())


@dataclass
class PathwayNetConfig:
    n_proteins: int
    n_low: int
    n_high: int
    bottleneck: int = 32
    n_clinical: int = 1            # by default we use only GA
    dropout: float = 0.3


class PathwayNet(nn.Module):
    """Three-block hierarchy: protein -> low -> high -> bottleneck."""

    def __init__(
        self,
        cfg: PathwayNetConfig,
        protein_to_low_mask: np.ndarray,
        low_to_high_mask: np.ndarray,
    ):
        super().__init__()
        assert protein_to_low_mask.shape == (cfg.n_proteins, cfg.n_low)
        assert low_to_high_mask.shape == (cfg.n_low, cfg.n_high)

        self.block_low = nn.Sequential(
            MaskedLinear(protein_to_low_mask),
            nn.LayerNorm(cfg.n_low),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.block_high = nn.Sequential(
            MaskedLinear(low_to_high_mask),
            nn.LayerNorm(cfg.n_high),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.bottleneck = nn.Sequential(
            nn.Linear(cfg.n_high, cfg.bottleneck),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.classifier = nn.Linear(cfg.bottleneck + cfg.n_clinical, 1)
        self.cfg = cfg

    # Expose intermediate activations for interpretability later.
    def encode(self, x: torch.Tensor) -> dict:
        low_act = self.block_low(x)
        high_act = self.block_high(low_act)
        emb = self.bottleneck(high_act)
        return {"low": low_act, "high": high_act, "emb": emb}

    def forward(self, x: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        emb = self.encode(x)["emb"]
        logits = self.classifier(torch.cat([emb, clinical], dim=1)).squeeze(-1)
        return logits


def somaid_to_protein_mask(
    protein_to_low: np.ndarray,
    soma_uniprot: list[str],
    ordered_uniprot: list[str],
) -> np.ndarray:
    """Lift a (n_uniprot, n_low) mask to a (n_soma, n_low) one.

    Several SOMAmers may share a UniProt; each gets the same pathway row.
    """
    idx_by_uniprot = {u: i for i, u in enumerate(ordered_uniprot)}
    rows: list[np.ndarray] = []
    for u in soma_uniprot:
        if u in idx_by_uniprot:
            rows.append(protein_to_low[idx_by_uniprot[u]])
        else:
            rows.append(np.zeros(protein_to_low.shape[1], dtype=np.float32))
    return np.stack(rows, axis=0).astype(np.float32)
