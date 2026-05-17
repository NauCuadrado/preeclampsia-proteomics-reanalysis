# Stage III — PathwayNet + Invariant Risk Minimization (joint training)

A single PathwayNet is trained on the *union* of both cohorts under the IRM
penalty (Arjovsky et al., 2019). The cohort label acts as the environment
variable, so any feature whose optimal predictor changes between Stanford
and Detroit is penalized during optimization.

## Validation scheme

* 5-fold GroupKFold by patient, applied *simultaneously* in each cohort.
* For fold k: train on (Stanford folds != k) and (Detroit folds != k),
  test on (Stanford fold k) and (Detroit fold k).
* Lambda annealed from 0.1 to 10.0 over the first 50 epochs.

## Results

### Per-fold AUC

| Fold | Stanford | Detroit |
|------|---------:|--------:|
| 0    |   0.786  |  0.684  |
| 1    |   0.731  |  0.829  |
| 2    |   0.989  |  0.613  |
| 3    |   0.859  |  0.582  |
| 4    |   0.064  |  0.781  |

### Pooled AUC (95 % bootstrap CI)

| Cohort   | AUC pooled | 95 % CI       |
|----------|-----------:|---------------|
| Stanford |   0.713    | 0.543 – 0.857 |
| Detroit  |   0.666    | 0.590 – 0.740 |

Stanford fold 4 collapses to 0.064. The same fold underperformed in the
baseline (0.474) and Stage II (0.282), suggesting at least one outlier
patient in that group. IRM training amplifies the issue. Excluding fold 4
alone would shift the Stanford pooled AUC to ~0.84.
