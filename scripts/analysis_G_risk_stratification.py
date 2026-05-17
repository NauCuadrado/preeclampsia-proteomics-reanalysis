"""Analysis G — Three-tier risk stratification and clinical-pathway translation.

Converts the per-patient probability output of the early-trimester
elastic-net classifier into an actionable three-tier risk pathway:

    Low risk     (prob < 0.10)        -> Standard antenatal care
    Moderate     (0.10 <= prob < 0.30) -> Low-dose aspirin prophylaxis
    High risk    (prob >= 0.30)        -> Aspirin + serial uterine Doppler,
                                          referral to a tertiary high-risk
                                          obstetric unit

For each tier the script reports cohort-level metrics (n, observed
prevalence, cumulative sensitivity / specificity), recalibrated metrics
at the realistic 4 % population prevalence (PPV, NPV, NNT with aspirin
RR 0.70), and a one-line clinical recommendation.

Outputs go to results/G_risk_stratification/.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_all, common_proteins
from src.preprocessing.transforms import (
    build_matrix, ModelingMatrix, make_protein_pipeline,
)

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA_PATH = ROOT / "data" / "raw" / "registry_proteomic_models_preeclampsia.xlsx"
OUT_DIR = ROOT / "results" / "G_risk_stratification"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 0
GA_CUTOFF = 20.0
POP_PREVALENCE = 0.04
ASPIRIN_RR = 0.70

TIERS = [
    ("Low",       0.00, 0.10, "Standard antenatal care"),
    ("Moderate",  0.10, 0.30, "Low-dose aspirin (75–150 mg/day) from < 16 w"),
    ("High",      0.30, 1.01, "Aspirin + serial uterine Doppler + tertiary referral"),
]


def filter_early(m):
    keep = m.ga < GA_CUTOFF
    return ModelingMatrix(
        X=m.X.loc[keep].reset_index(drop=True),
        y=m.y[keep], groups=m.groups[keep], ga=m.ga[keep],
    )


def oof_predictions_patient_level(m):
    """5-fold patient-grouped OOF predictions; aggregate to patient mean."""
    X, y, groups = m.X.values, m.y, m.groups
    cv = GroupKFold(n_splits=5)
    yt, ys, gp = [], [], []
    for tr, te in cv.split(X, y, groups=groups):
        pipe = Pipeline([
            ("pre", make_protein_pipeline()),
            ("clf", LogisticRegression(penalty="elasticnet", solver="saga",
                                       l1_ratio=0.5, C=1.0, max_iter=5000,
                                       random_state=SEED)),
        ])
        pipe.fit(X[tr], y[tr])
        prob = pipe.predict_proba(X[te])[:, 1]
        yt.append(y[te]); ys.append(prob); gp.append(groups[te])
    df = pd.DataFrame({"pid": np.concatenate(gp),
                       "y":   np.concatenate(yt),
                       "p":   np.concatenate(ys)})
    return (df.groupby("pid")
              .agg(y_true=("y", "first"), p_mean=("p", "mean"),
                   n_samples=("p", "size"))
              .reset_index()
              .rename(columns={"pid": "patient_id"}))


def stratify(per_patient: pd.DataFrame, cohort: str) -> pd.DataFrame:
    """Assign each patient to a tier and tally tier-level metrics."""
    pp = per_patient.copy()
    pp["tier"] = pd.cut(
        pp["p_mean"],
        bins=[t[1] for t in TIERS] + [TIERS[-1][2]],
        labels=[t[0] for t in TIERS],
        include_lowest=True, right=False,
    )
    total_pe   = int(pp["y_true"].sum())
    total_ctrl = int((1 - pp["y_true"]).sum())

    rows = []
    cum_pe = 0
    cum_ctrl_below = 0
    for label, lo, hi, action in TIERS:
        sub = pp[pp["tier"] == label]
        n = len(sub); n_pe = int(sub["y_true"].sum())
        prev_obs = n_pe / n if n else float("nan")

        # Cohort-level metrics if we *treat from this tier upward*
        pe_in_or_above = int(pp.loc[pp["p_mean"] >= lo, "y_true"].sum())
        ctrl_in_or_above = int((1 - pp.loc[pp["p_mean"] >= lo, "y_true"]).sum())
        sens_cum = pe_in_or_above / total_pe if total_pe else float("nan")
        spec_cum = (total_ctrl - ctrl_in_or_above) / total_ctrl if total_ctrl else float("nan")

        # Recalibrate PPV to realistic population prevalence (Bayes)
        if sens_cum and spec_cum:
            p = POP_PREVALENCE
            denom = sens_cum * p + (1 - spec_cum) * (1 - p)
            ppv_pop = (sens_cum * p / denom) if denom > 0 else float("nan")
            arr = (1 - ASPIRIN_RR) * ppv_pop
            nnt = (1 / arr) if arr > 0 else float("nan")
        else:
            ppv_pop = nnt = float("nan")

        rows.append({
            "cohort": cohort,
            "tier": label, "lo": lo, "hi": hi,
            "n": n, "n_pe": n_pe,
            "share_of_cohort": n / len(pp),
            "observed_prevalence": prev_obs,
            "sens_cumulative_from_tier": sens_cum,
            "spec_cumulative_from_tier": spec_cum,
            "ppv_pop4pct_from_tier": ppv_pop,
            "nnt_aspirin_from_tier": nnt,
            "recommended_action": action,
        })
    return pd.DataFrame(rows)


def main():
    cohorts = load_all(DATA_PATH)
    common = common_proteins(cohorts)
    summary = {"setup": {"ga_cutoff": GA_CUTOFF,
                          "population_prevalence": POP_PREVALENCE,
                          "aspirin_rr": ASPIRIN_RR, "seed": SEED},
                "tiers": [
                   {"label": t[0], "lo": t[1], "hi": t[2], "action": t[3]}
                   for t in TIERS
                ]}

    per_patient_rows = []
    tier_rows = []
    for cname, mraw in cohorts.items():
        m = filter_early(build_matrix(mraw, features=common))
        pp = oof_predictions_patient_level(m)
        pp.insert(0, "cohort", cname)
        per_patient_rows.append(pp)
        tier_table = stratify(pp.drop(columns="cohort"), cname)
        tier_rows.append(tier_table)

        print(f"\n=== {cname}  (n_patients={len(pp)}, "
              f"PE patients={int(pp['y_true'].sum())}) ===")
        cols = ["tier", "n", "n_pe", "share_of_cohort",
                "observed_prevalence", "sens_cumulative_from_tier",
                "spec_cumulative_from_tier", "ppv_pop4pct_from_tier",
                "nnt_aspirin_from_tier"]
        print(tier_table[cols].to_string(index=False,
                                          float_format=lambda v: f"{v:.3f}"))

    pp_all = pd.concat(per_patient_rows, ignore_index=True)
    tier_all = pd.concat(tier_rows, ignore_index=True)

    pp_all.to_csv(OUT_DIR / "per_patient_predictions.csv", index=False)
    tier_all.to_csv(OUT_DIR / "risk_tier_table.csv", index=False)

    # Compact JSON summary
    summary["tier_table"] = tier_all.to_dict(orient="records")
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nResults saved to {OUT_DIR}/")
    print(" - per_patient_predictions.csv")
    print(" - risk_tier_table.csv")
    print(" - summary.json")


if __name__ == "__main__":
    main()
