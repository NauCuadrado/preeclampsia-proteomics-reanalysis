# Analysis G — Three-tier clinical risk stratification

Translates per-patient probabilities from the early-trimester
(< 20 weeks) elastic-net classifier into an actionable three-tier
prenatal-care pathway.

## Tier definition and recommended action

| Tier        | Probability    | Recommended action                                              |
|-------------|---------------:|-----------------------------------------------------------------|
| Low         | < 0.10         | Standard antenatal care                                         |
| Moderate    | 0.10 – 0.30    | Low-dose aspirin (75–150 mg/day) from before 16 weeks           |
| High        | ≥ 0.30         | Aspirin + serial uterine Doppler + tertiary referral            |

## Per-cohort tier table

### Detroit  (n = 149 patients, 59 PE)

| Tier        | n   | n_PE | Share of cohort | Observed prevalence | Sens (cum.) | Spec (cum.) | PPV @ pop 4 % | NNT (aspirin) |
|-------------|----:|-----:|----------------:|--------------------:|------------:|------------:|--------------:|--------------:|
| Low         |  50 |   6  | 0.336           | 0.120               | 1.00        | 0.00        |   —           |   —           |
| Moderate    |  29 |   4  | 0.195           | 0.138               | 0.90        | 0.49        | 6.8 %         | 49            |
| **High**    |  70 |  49  | 0.470           | **0.70**            | **0.83**    | **0.77**    | **12.9 %**    | **26**        |

### Stanford  (n = 36 patients, 18 PE)

| Tier        | n   | n_PE | Share of cohort | Observed prevalence | Sens (cum.) | Spec (cum.) | PPV @ pop 4 % | NNT (aspirin) |
|-------------|----:|-----:|----------------:|--------------------:|------------:|------------:|--------------:|--------------:|
| Low         |   6 |   0  | 0.167           | 0.000               | 1.00        | 0.00        |  —            |  —            |
| Moderate    |  10 |   4  | 0.278           | 0.400               | 1.00        | 0.33        | 5.9 %         | 57            |
| **High**    |  20 |  14  | 0.556           | **0.70**            | 0.78        | 0.67        | 8.9 %         | 38            |

## Clinical reading

* Treating only the **High** tier (≈ 47 % of women in Detroit) would
  capture **83 % of future PE cases** with NNT = 26 — operationally
  competitive with current screening pathways (FMF combined-test
  NNT 30–50).
* Expanding to **Moderate + High** captures **≈ 90 % of cases** at
  the cost of doubling the NNT (≈ 49). This trade-off is the
  clinically meaningful sensitivity-vs-treatment-burden choice the
  pathway exposes.
* Both cohorts showed a similar High-tier observed prevalence of 70 %,
  suggesting a comparable risk-tier pattern across cohorts. This is not
  external validation: Stanford has only 36 women, and both cohorts are
  drawn from the same original registry.

## Suggested manuscript paragraph

> *Stratifying women by the model-derived probability of preeclampsia
> into Low (< 0.10), Moderate (0.10–0.30), and High (≥ 0.30) tiers
> produces an interpretable clinical pathway. In Detroit, the High
> tier comprises 47 % of women and concentrates 83 % of future PE
> cases (observed prevalence 70 %); applied at a realistic 4 %
> population prevalence, treating this tier with low-dose aspirin
> (assuming RR = 0.70) yields a number-needed-to-treat of 26 to
> prevent one case of preeclampsia. Both cohorts showed a similar
> High-tier observed prevalence of 70 %, suggesting a comparable
> risk-tier pattern across cohorts; however, this should not be
> interpreted as external validation because Stanford is small (n = 36)
> and both cohorts come from the original registry.*

## Reproducing

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\analysis_G_risk_stratification.py
```

Outputs in this folder:
- `per_patient_predictions.csv` — every patient, both cohorts, OOF probability + tier
- `risk_tier_table.csv` — the tables above in CSV form
- `summary.json`
