"""Run the elastic-net baseline: internal CV + cross-cohort evaluation.

Usage
-----
    python scripts/run_baseline.py

Outputs (under results/baseline/):
    - summary.json          : headline AUCs (internal & cross-cohort)
    - fold_predictions.csv  : per-sample probabilities from internal CV
    - cross_cohort.csv      : per-sample probabilities from cross-cohort runs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make the project importable when running from the repo root.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_all, common_proteins
from src.preprocessing.transforms import build_matrix
from src.models.baseline import (
    cross_validate_internal,
    cross_cohort_evaluate,
)
from src.evaluation.metrics import patient_bootstrap_auc, summarize_folds


DATA_PATH = ROOT / "data" / "raw" / "registry_proteomic_models_preeclampsia.xlsx"
RESULTS_DIR = ROOT / "results" / "baseline"
RANDOM_STATE = 0


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Load ----------------------------------------------------------
    cohorts = load_all(DATA_PATH)
    feats = common_proteins(cohorts)
    print(f"Using {len(feats)} SOMAmers common to both cohorts.")

    matrices = {name: build_matrix(c, features=feats) for name, c in cohorts.items()}

    summary: dict = {"n_common_proteins": len(feats), "internal": {}, "cross_cohort": {}}
    fold_records: list[dict] = []
    xc_records: list[dict] = []

    # ---- Internal cross-validation per cohort --------------------------
    for name, m in matrices.items():
        print(f"\n[internal CV] cohort = {name}  "
              f"n_samples={len(m)}, n_patients={len(set(m.groups))}")
        folds = cross_validate_internal(
            m.X.values, m.y, m.groups,
            outer_splits=5, inner_splits=3,
            random_state=RANDOM_STATE,
        )
        # Aggregate predictions across folds for a single bootstrap CI.
        y_true_all = np.concatenate([f.y_true for f in folds])
        y_score_all = np.concatenate([f.y_score for f in folds])
        groups_all = np.concatenate([f.test_groups for f in folds])
        boot = patient_bootstrap_auc(
            y_true_all, y_score_all, groups_all,
            n_resamples=1000, random_state=RANDOM_STATE,
        )
        fold_summary = summarize_folds(folds)
        summary["internal"][name] = {**fold_summary, **boot}
        print(f"  AUC: {boot['auc']:.3f}  "
              f"(95 % CI {boot['ci_low']:.3f}–{boot['ci_high']:.3f})")

        for f in folds:
            for yt, ys, g in zip(f.y_true, f.y_score, f.test_groups):
                fold_records.append({
                    "cohort": name, "fold": f.fold,
                    "patient_id": int(g), "y_true": int(yt), "y_score": float(ys),
                })

    # ---- Cross-cohort evaluation --------------------------------------
    pairs = [("stanford", "detroit"), ("detroit", "stanford")]
    for src, tgt in pairs:
        print(f"\n[cross-cohort] train={src}, test={tgt}")
        msrc, mtgt = matrices[src], matrices[tgt]
        res = cross_cohort_evaluate(
            msrc.X.values, msrc.y, msrc.groups,
            mtgt.X.values, mtgt.y,
            inner_splits=3, random_state=RANDOM_STATE,
        )
        boot = patient_bootstrap_auc(
            res["y_true"], res["y_score"], mtgt.groups,
            n_resamples=1000, random_state=RANDOM_STATE,
        )
        summary["cross_cohort"][f"{src}->{tgt}"] = {
            "best_params": res["best_params"],
            **boot,
        }
        print(f"  AUC: {boot['auc']:.3f}  "
              f"(95 % CI {boot['ci_low']:.3f}–{boot['ci_high']:.3f})")
        for yt, ys, g in zip(res["y_true"], res["y_score"], mtgt.groups):
            xc_records.append({
                "train_cohort": src, "test_cohort": tgt,
                "patient_id": int(g), "y_true": int(yt), "y_score": float(ys),
            })

    # ---- Persist ------------------------------------------------------
    pd.DataFrame(fold_records).to_csv(RESULTS_DIR / "fold_predictions.csv", index=False)
    pd.DataFrame(xc_records).to_csv(RESULTS_DIR / "cross_cohort.csv", index=False)
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nResults saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
