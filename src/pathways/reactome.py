"""Reactome pathway loader and mask builder.

Reads three Reactome flat files and produces binary adjacency matrices
ready to plug into a P-NET-style architecture:

- ``protein_to_low``  : (n_proteins x n_low_pathways)
- ``low_to_high``     : (n_low_pathways x n_high_pathways)

A "low" pathway is a leaf-ish pathway directly annotated to proteins. A
"high" pathway is a parent pathway in the Reactome hierarchy. We keep
two semantic levels in the network for interpretability without making
the graph too deep.

Expected input files (download once from https://reactome.org/download/):

- UniProt2Reactome_All_Levels.txt  (tab-separated, no header)
    columns: uniprot, reactome_id, url, name, evidence, species
- ReactomePathwaysRelation.txt     (tab-separated, no header)
    columns: parent_id, child_id
- ReactomePathways.txt             (tab-separated, no header)
    columns: reactome_id, name, species
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


SPECIES = "Homo sapiens"


@dataclass
class PathwayMasks:
    """Binary masks linking proteins -> low pathways -> high pathways."""

    uniprot_ids: list[str]            # proteins, ordered (length P)
    low_ids: list[str]                # low pathway Reactome IDs (length L)
    high_ids: list[str]               # high pathway Reactome IDs (length H)
    low_names: dict[str, str]         # Reactome ID -> human name
    high_names: dict[str, str]
    protein_to_low: np.ndarray        # (P, L) float32, 0/1
    low_to_high: np.ndarray           # (L, H) float32, 0/1

    @property
    def shape(self) -> dict:
        return {
            "P": len(self.uniprot_ids),
            "L": len(self.low_ids),
            "H": len(self.high_ids),
            "protein_to_low_density": float(self.protein_to_low.mean()),
            "low_to_high_density": float(self.low_to_high.mean()),
        }


def _read_uniprot_to_pathway(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, sep="\t", header=None,
        names=["uniprot", "reactome_id", "url", "name", "evidence", "species"],
        dtype=str, na_filter=False,
    )
    return df[df["species"] == SPECIES].reset_index(drop=True)


def _read_pathway_names(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, sep="\t", header=None,
        names=["reactome_id", "name", "species"], dtype=str, na_filter=False,
    )
    return df[df["species"] == SPECIES].reset_index(drop=True)


def _read_pathway_relations(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, sep="\t", header=None,
        names=["parent_id", "child_id"], dtype=str, na_filter=False,
    )
    return df[df["parent_id"].str.startswith("R-HSA")].reset_index(drop=True)


def build_pathway_masks(
    uniprot_ids: list[str],
    reactome_dir: str | Path,
    min_proteins_per_low: int = 3,
    min_low_per_high: int = 2,
) -> PathwayMasks:
    """Build (protein -> low) and (low -> high) masks for a given protein set.

    Filtering:
    - "low pathways" are pathways with no children in Reactome that have
      at least ``min_proteins_per_low`` proteins from our list annotated.
    - "high pathways" are parents of low pathways that collect at least
      ``min_low_per_high`` of those low pathways.
    """
    reactome_dir = Path(reactome_dir)
    up2pw = _read_uniprot_to_pathway(reactome_dir / "UniProt2Reactome_All_Levels.txt")
    names = _read_pathway_names(reactome_dir / "ReactomePathways.txt")
    rel = _read_pathway_relations(reactome_dir / "ReactomePathwaysRelation.txt")

    name_map = dict(zip(names["reactome_id"], names["name"]))

    # ---- Identify low (leaf) vs internal pathways -----------------------
    parents = set(rel["parent_id"])
    children = set(rel["child_id"])
    all_pw = set(names["reactome_id"])
    leaves = all_pw - parents

    # ---- Restrict annotations to our protein universe -------------------
    up_set = set(uniprot_ids)
    mask = up2pw["uniprot"].isin(up_set)
    up2pw = up2pw[mask].copy()

    # ---- Pick "low" pathways: leaves with enough proteins ---------------
    low_counts = up2pw.groupby("reactome_id")["uniprot"].nunique()
    low_candidates = [pw for pw in leaves
                      if low_counts.get(pw, 0) >= min_proteins_per_low]
    low_ids = sorted(low_candidates)

    # ---- Build (P, L) mask ----------------------------------------------
    protein_index = {u: i for i, u in enumerate(uniprot_ids)}
    low_index = {pw: j for j, pw in enumerate(low_ids)}
    P, L = len(uniprot_ids), len(low_ids)
    protein_to_low = np.zeros((P, L), dtype=np.float32)
    for u, pw in zip(up2pw["uniprot"], up2pw["reactome_id"]):
        if pw in low_index and u in protein_index:
            protein_to_low[protein_index[u], low_index[pw]] = 1.0

    # ---- "high" pathways: parents that have >= min_low_per_high low ----
    parent_of_low: dict[str, set[str]] = {}
    for parent, child in zip(rel["parent_id"], rel["child_id"]):
        if child in low_index:
            parent_of_low.setdefault(parent, set()).add(child)
    high_ids = sorted(p for p, kids in parent_of_low.items()
                      if len(kids) >= min_low_per_high)
    high_index = {pw: j for j, pw in enumerate(high_ids)}
    H = len(high_ids)

    # ---- Build (L, H) mask -----------------------------------------------
    low_to_high = np.zeros((L, H), dtype=np.float32)
    for parent, kids in parent_of_low.items():
        if parent not in high_index:
            continue
        j = high_index[parent]
        for child in kids:
            low_to_high[low_index[child], j] = 1.0

    return PathwayMasks(
        uniprot_ids=list(uniprot_ids),
        low_ids=low_ids,
        high_ids=high_ids,
        low_names={pw: name_map.get(pw, pw) for pw in low_ids},
        high_names={pw: name_map.get(pw, pw) for pw in high_ids},
        protein_to_low=protein_to_low,
        low_to_high=low_to_high,
    )


def save_masks(masks: PathwayMasks, out_path: str | Path) -> None:
    """Persist masks to a single .npz with metadata."""
    out_path = Path(out_path)
    np.savez(
        out_path,
        uniprot_ids=np.asarray(masks.uniprot_ids),
        low_ids=np.asarray(masks.low_ids),
        high_ids=np.asarray(masks.high_ids),
        low_names=np.asarray([masks.low_names[i] for i in masks.low_ids]),
        high_names=np.asarray([masks.high_names[i] for i in masks.high_ids]),
        protein_to_low=masks.protein_to_low,
        low_to_high=masks.low_to_high,
    )
