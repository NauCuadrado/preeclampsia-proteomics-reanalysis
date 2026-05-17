# Stage II — PathwayNet (Reactome-informed)

Hierarchical neural network with masked linear layers that follow the
Reactome pathway hierarchy.

## Architecture

```
SOMAmers (1116) -> MaskedLinear (614 low pathways)  + LN + GELU + Dropout
                -> MaskedLinear (151 high pathways) + LN + GELU + Dropout
                -> Linear bottleneck (32)
                -> concat(GA) -> Linear -> sigmoid
```

The mask matrices encode the Reactome protein-to-pathway and
pathway-to-superpathway memberships (densities ~0.5 %, biologically
meaningful sparsity).

## Results

### Internal validation (within-cohort, 5-fold GroupKFold)

| Cohort   | Baseline (en) | **PathwayNet** | Δ          |
|----------|--------------:|---------------:|-----------:|
| Stanford |   0.823       |    **0.743**   |  −0.080    |
| Detroit  |   0.672       |    **0.736**   |  **+0.064** |

Stanford per-fold AUC: 0.690, 0.904, 0.955, 0.962, 0.282.
Detroit per-fold AUC: 0.728, 0.726, 0.801, 0.727, 0.754.

> Detroit folds collapse from std 0.10 (baseline) to std 0.03 (PathwayNet) —
> the pathway inductive bias yields markedly more stable performance.

### Cross-cohort validation

| Train -> Test       | Baseline (en) | **PathwayNet** | Δ          |
|---------------------|--------------:|---------------:|-----------:|
| Stanford -> Detroit |    0.529      |     0.528      |   ~ 0.00   |
| Detroit -> Stanford |    0.547      |    **0.633**   | **+0.086** |

### Transportability gaps (internal - external)

| Cohort   | Baseline | PathwayNet | Δ gap   |
|----------|---------:|-----------:|--------:|
| Stanford |   0.29   |    0.22    |  −0.07  |
| Detroit  |   0.13   |    0.10    |  −0.03  |

## Interpretation

* PathwayNet **improves Detroit** notably (more accurate, more stable, better
  transfer to Stanford). The pathway structure encodes invariant biology
  when enough samples are available.
* PathwayNet **does not yet help Stanford-trained models** transfer to
  Detroit. With n = 36, the model still latches onto population-specific
  features. This is the exact scenario IRM is built for (Stage III).
* Both transportability gaps shrink, but the absolute external AUCs are
  still below 0.65. The deep learning pipeline must close that final gap.

## Reproducing

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\train_stage2.py
```

Outputs in this folder: `summary.json`, `fold_predictions.csv`, `cross_cohort.csv`.
