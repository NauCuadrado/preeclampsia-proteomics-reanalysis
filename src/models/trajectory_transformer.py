"""Trajectory transformer for per-patient PE prediction.

Treats each woman's set of plasma samples as a variable-length sequence
ordered by gestational age. Gestational age serves as a continuous
positional encoding via a small MLP. A learnable [CLS] token aggregates
the sequence into a single per-patient embedding for classification.

Architecture is intentionally small (d_model=64, 1 encoder layer,
2 attention heads) given the modest patient counts in both cohorts.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class TrajectoryTransformerConfig:
    n_proteins: int
    d_model: int = 64
    n_heads: int = 2
    n_layers: int = 1
    ff_mult: int = 2
    dropout: float = 0.3


class TrajectoryTransformer(nn.Module):
    def __init__(self, cfg: TrajectoryTransformerConfig):
        super().__init__()
        self.cfg = cfg
        # Project the 1116-dim proteomic vector down to d_model
        self.protein_proj = nn.Sequential(
            nn.Linear(cfg.n_proteins, cfg.d_model * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
        )
        # Continuous GA positional encoding
        self.ga_proj = nn.Sequential(
            nn.Linear(1, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, cfg.d_model),
        )
        # Learnable [CLS] token for sequence aggregation
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.ff_mult * cfg.d_model,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer,
                                              num_layers=cfg.n_layers)
        self.classifier = nn.Linear(cfg.d_model, 1)

    def forward(self, X, ga, mask):
        """X: (B,T,P), ga: (B,T,1), mask: (B,T) True where padded."""
        h = self.protein_proj(X) + self.ga_proj(ga)               # (B,T,D)
        B = h.size(0)
        cls = self.cls_token.expand(B, 1, -1)
        h = torch.cat([cls, h], dim=1)                            # (B,T+1,D)
        # Pad mask extended with CLS (always unmasked)
        cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=mask.device)
        full_mask = torch.cat([cls_mask, mask], dim=1)
        h = self.encoder(h, src_key_padding_mask=full_mask)
        cls_out = h[:, 0, :]
        return self.classifier(cls_out).squeeze(-1)
