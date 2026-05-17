"""One-time build of Reactome-derived pathway masks for our protein set.

Reads the SOMAmer annotation block to obtain the UniProt IDs of the 1,116
proteins shared between the two cohorts, then queries Reactome to build:
  - protein -> low_pathway adjacency
  - low_pathway -> high_pathway adjacency

The masks are saved to ``data/processed/pathway_masks.npz`` together with
the ordered ID lists and human-readable pathway names. Stage II will load
this file directly.

Usage
-----
    python scripts/build_pathway_masks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_all, common_proteins
from src.pathways.reactome import build_pathway_masks, save_masks


DATA_PATH = ROOT / "data" / "raw" / "registry_proteomic_models_preeclampsia.xlsx"
REACTOME_DIR = ROOT / "data" / "external" / "reactome"
OUT_PATH = ROOT / "data" / "processed" / "pathway_masks.npz"


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    cohorts = load_all(DATA_PATH)
    common_somaids = common_proteins(cohorts)

    # UniProt for the common SOMAmers, taken from the Stanford annotation
    # block (both cohorts share the same UniProt for the same SomaId).
    meta = cohorts["stanford"].protein_meta.loc[common_somaids]
    # A single SomaId can map to multiple UniProt IDs separated by spaces
    # (e.g., complement subunits). Expand them and keep the first one for
    # simplicity, plus track the full mapping.
    uniprot_first: list[str] = []
    for entry in meta["UniProt"].astype(str).tolist():
        first = entry.strip().split()[0]
        uniprot_first.append(first)

    # Deduplicate while preserving order; remember which SomaIds map to
    # which UniProt so downstream code can re-align.
    seen, ordered_uniprot = set(), []
    soma_to_unip: dict[str, str] = {}
    for soma, unip in zip(common_somaids, uniprot_first):
        soma_to_unip[soma] = unip
        if unip not in seen:
            seen.add(unip)
            ordered_uniprot.append(unip)

    print(f"Common SOMAmers       : {len(common_somaids)}")
    print(f"Unique UniProt IDs    : {len(ordered_uniprot)}")
    print(f"Reactome dir          : {REACTOME_DIR}")

    masks = build_pathway_masks(
        uniprot_ids=ordered_uniprot,
        reactome_dir=REACTOME_DIR,
        min_proteins_per_low=3,
        min_low_per_high=2,
    )
    print("\nMask shapes:")
    for k, v in masks.shape.items():
        print(f"  {k:30s} {v}")

    # Also save the SomaId -> UniProt map so Stage II can reorder features.
    soma_unip_arr = np.asarray(
        [[s, soma_to_unip[s]] for s in common_somaids], dtype=object,
    )
    save_masks(masks, OUT_PATH)
    np.savez(OUT_PATH.with_name("soma_to_uniprot.npz"),
             somaids=np.asarray(common_somaids),
             uniprots=np.asarray([soma_to_unip[s] for s in common_somaids]))

    print(f"\nSaved masks to            {OUT_PATH}")
    print(f"Saved SomaId mapping to   {OUT_PATH.with_name('soma_to_uniprot.npz')}")

    # Sample low / high pathway names for sanity.
    print("\nSample low pathways (first 5):")
    for pid in masks.low_ids[:5]:
        print(f"  {pid}  {masks.low_names[pid]}")
    print("\nSample high pathways (first 5):")
    for pid in masks.high_ids[:5]:
        print(f"  {pid}  {masks.high_names[pid]}")


if __name__ == "__main__":
    main()
