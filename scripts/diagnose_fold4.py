"""Diagnose why Stanford fold 4 collapses across every stage.

Cross-references the per-fold predictions saved by the three stages
against the clinical metadata of each Stanford patient. The output
markdown report lives in results/diagnostics/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_all

OUT_DIR = ROOT / "results" / "diagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def auc_per_patient(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate predictions to one row per patient (mean prob)."""
    return (
        df.groupby("patient_id")
        .agg(y_true=("y_true", "first"),
             y_score_mean=("y_score", "mean"),
             y_score_min=("y_score", "min"),
             y_score_max=("y_score", "max"),
             n_samples=("y_score", "size"))
        .reset_index()
    )


def main() -> None:
    cohorts = load_all(ROOT / "data" / "raw" /
                       "registry_proteomic_models_preeclampsia.xlsx")
    patients = cohorts["stanford"].patients.copy()

    # ---- Load per-fold predictions from each stage ---------------------
    baseline = pd.read_csv(ROOT / "results" / "baseline" / "fold_predictions.csv")
    stage2   = pd.read_csv(ROOT / "results" / "stage2_pathway" / "fold_predictions.csv")

    baseline = baseline[baseline["cohort"] == "stanford"].copy()
    stage2   = stage2[stage2["cohort"] == "stanford"].copy()

    # ---- Identify the patients in fold 4 -------------------------------
    f4_baseline = sorted(baseline.loc[baseline["fold"] == 4, "patient_id"].unique())
    f4_stage2   = sorted(stage2.loc[stage2["fold"] == 4, "patient_id"].unique())
    print(f"Stanford fold 4 baseline patients: {f4_baseline}")
    print(f"Stanford fold 4 stage II patients: {f4_stage2}")

    fold4 = sorted(set(f4_baseline) | set(f4_stage2))
    info = patients[patients["ID"].isin(fold4)].copy()
    info = info.sort_values("ID").reset_index(drop=True)

    # Per-patient aggregated predictions for fold 4
    bsl4 = auc_per_patient(baseline[baseline["fold"] == 4])
    s2_4 = auc_per_patient(stage2[stage2["fold"] == 4])
    bsl4 = bsl4.rename(columns={"y_score_mean": "baseline_score"})
    s2_4 = s2_4.rename(columns={"y_score_mean": "stage2_score"})

    diag = (info.merge(bsl4[["patient_id", "y_true", "baseline_score"]],
                       left_on="ID", right_on="patient_id", how="left")
            .merge(s2_4[["patient_id", "stage2_score"]],
                   on="patient_id", how="left"))
    diag["correct_baseline"] = (
        (diag["y_true"] == 1) & (diag["baseline_score"] >= 0.5)
    ) | (
        (diag["y_true"] == 0) & (diag["baseline_score"] < 0.5)
    )
    diag["correct_stage2"] = (
        (diag["y_true"] == 1) & (diag["stage2_score"] >= 0.5)
    ) | (
        (diag["y_true"] == 0) & (diag["stage2_score"] < 0.5)
    )

    print("\nFold 4 patient diagnostic:")
    print(diag.to_string(index=False))

    # ---- Compare to the rest of Stanford --------------------------------
    other = patients[~patients["ID"].isin(fold4)]
    cmp_rows = []
    for col in ["Age", "BMI", "Gravidity", "Parity"]:
        cmp_rows.append({
            "variable": col,
            "fold4_mean": float(info[col].mean()),
            "rest_mean":  float(other[col].mean()),
            "fold4_std":  float(info[col].std()),
            "rest_std":   float(other[col].std()),
        })
    cmp = pd.DataFrame(cmp_rows)
    print("\nClinical comparison fold 4 vs rest of Stanford:")
    print(cmp.to_string(index=False))

    # ---- Look at sample-level group labels (PE-early vs PE-late) -------
    samples = cohorts["stanford"].samples
    sub = samples[samples["ID"].isin(fold4)]
    print("\nSample-level Group distribution within fold 4 patients:")
    print(sub.groupby(["ID", "Group"]).size().unstack(fill_value=0))

    # ---- Persist the report --------------------------------------------
    diag.to_csv(OUT_DIR / "stanford_fold4_patients.csv", index=False)
    cmp.to_csv(OUT_DIR / "stanford_fold4_vs_rest.csv", index=False)
    with open(OUT_DIR / "stanford_fold4_report.md", "w", encoding="utf-8") as f:
        f.write("# Stanford fold 4 — failure diagnostic\n\n")
        f.write("## Patients in fold 4\n\n")
        f.write(diag.to_markdown(index=False))
        f.write("\n\n## Clinical comparison vs the rest of Stanford\n\n")
        f.write(cmp.to_markdown(index=False))
        f.write("\n\n## Sample-level group composition\n\n```\n")
        f.write(str(sub.groupby(["ID", "Group"]).size().unstack(fill_value=0)))
        f.write("\n```\n")

    print(f"\nDiagnostic saved to {OUT_DIR}/stanford_fold4_report.md")


if __name__ == "__main__":
    main()
