"""Data-flow smoke test (no sklearn required).

Verifies that the loader + preprocessing pipeline produces well-formed
matrices for both cohorts. Run this once before installing heavier
dependencies, just to make sure the data path is right.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_all, common_proteins
from src.preprocessing.transforms import build_matrix


def main() -> None:
    cohorts = load_all(ROOT / "data" / "raw" /
                       "registry_proteomic_models_preeclampsia.xlsx")
    feats = common_proteins(cohorts)
    print(f"Common SOMAmers: {len(feats)}")

    for name, c in cohorts.items():
        m = build_matrix(c, features=feats)
        n_nan = int(np.isnan(m.X.values).sum())
        n_patients = len(set(m.groups))
        n_pe_patients = len({g for g, y in zip(m.groups, m.y) if y == 1})
        print(f"\n[{name}]")
        print(f"  X shape         : {m.X.shape}")
        print(f"  y balance       : PE={int(m.y.sum())} / Ctrl={int((1-m.y).sum())}")
        print(f"  patients        : {n_patients}  (PE={n_pe_patients})")
        print(f"  NaN cells in X  : {n_nan}")
        print(f"  GA range        : {m.ga.min():.1f} - {m.ga.max():.1f} weeks")
        print(f"  X stats (raw)   : min={m.X.values.min():.1f} "
              f"median={np.median(m.X.values):.1f} max={m.X.values.max():.1f}")
        # Apply log2 + manual z-score using numpy only.
        log2 = np.log2(np.clip(m.X.values, 0, None) + 1.0)
        z = (log2 - log2.mean(axis=0)) / (log2.std(axis=0) + 1e-9)
        print(f"  X stats (log2+z): mean={z.mean():.3f} std={z.std():.3f}")

    print("\nData flow OK. You can now `pip install -r requirements.txt` "
          "and run `python scripts/run_baseline.py`.")


if __name__ == "__main__":
    main()
