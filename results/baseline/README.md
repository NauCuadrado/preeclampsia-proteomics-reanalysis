# Baseline — Elastic-net replication of Ghaemi et al. (2022)

Reference numbers for the cross-cohort PE prediction task. Every model
proposed in this project must be benchmarked against this table.

## Setup

- **Features:** 1,116 SOMAmers common to both cohorts (matched by SomaId).
- **Preprocessing:** log2 transform + z-score, fitted on train only.
- **Model:** L1+L2 logistic regression (elastic net), `saga` solver.
- **Hyperparameter grid:** C ∈ {0.01, 0.1, 1, 10} × l1_ratio ∈ {0.1, 0.5, 0.9}.
- **Internal CV:** nested GroupKFold (5 outer × 3 inner), grouped by patient.
- **External CV:** train on one cohort in full, test on the other.
- **CI 95%:** patient-level bootstrap (1,000 resamples).
- **Seed:** 0.

## Internal validation (within-cohort)

| Cohort   | AUC pooled | 95 % CI       | AUC mean ± std (per fold)     |
|----------|-----------:|---------------|-------------------------------|
| Stanford |  **0.823** | 0.681 – 0.929 | 0.810 ± 0.190                 |
| Detroit  |  **0.672** | 0.601 – 0.742 | 0.732 ± 0.095                 |

Stanford per-fold AUCs: 0.845, 0.923, 0.909, 0.897, 0.474.
Detroit per-fold AUCs: 0.721, 0.573, 0.764, 0.785, 0.817.

> One Stanford fold collapses to 0.47. With 36 patients split into 5 groups,
> each test fold holds ~7 women, which yields very unstable AUC estimates.
> The pooled value is the more reliable summary of internal performance.

## External validation (cross-cohort)

| Train → Test         | AUC       | 95 % CI       | Best hyperparams      |
|----------------------|----------:|---------------|-----------------------|
| Stanford → Detroit   | **0.529** | 0.434 – 0.615 | C=10,  l1_ratio=0.1   |
| Detroit  → Stanford  | **0.547** | 0.377 – 0.715 | C=0.01, l1_ratio=0.9  |

Both confidence intervals overlap 0.5, so the cross-cohort models are
statistically indistinguishable from random guessing — the core
generalization failure reported by Ghaemi et al. is reproduced.

## Transportability gaps (Δ AUC = internal − external)

| Cohort   | Internal | External (as test) | Gap     |
|----------|---------:|-------------------:|--------:|
| Stanford |   0.823  |              0.547 | **0.28** |
| Detroit  |   0.672  |              0.529 | **0.14** |

These are the numbers to beat with the deep-learning pipeline. A successful
SCARF + pathway-aware + IRM model is one that **narrows these gaps**, even at
the cost of slightly lower internal AUC.

## Reproducing this table

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\run_baseline.py
```

Outputs: `summary.json`, `fold_predictions.csv`, `cross_cohort.csv`.

## Reference

Ghaemi MS, Tarca AL, Romero R, et al. Proteomic signatures predict
preeclampsia in individual cohorts but not across cohorts – implications
for clinical biomarker studies. *J Matern Fetal Neonatal Med.*
2022;35(25):5621–8.
