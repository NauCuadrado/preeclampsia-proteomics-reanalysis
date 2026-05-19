# Analysis C — Clinical translation and decision-curve analysis

Converts the headline AUC from Analysis A (Detroit early, AUC 0.83, 95% CI 0.76–0.90) into
clinically actionable metrics: sensitivity, specificity, positive and
negative predictive values, number-needed-to-treat with aspirin, and the
Vickers decision-curve net benefit.

## Setup

* Out-of-fold predictions from a patient-grouped 5-fold CV of the
  elastic-net baseline (same model as Analysis A).
* Samples restricted to <20 weeks of gestation.
* PPV / NPV / NNT recalibrated to a realistic population prevalence of
  preeclampsia (~4 %) using Bayes' rule.
* Aspirin assumed to reduce PE risk by 30 % (RR 0.70, consensus from
  meta-analyses).

## AUC (out-of-fold, sample-level)

| Cohort           | AUC   |
|------------------|------:|
| Stanford early   | 0.77  |
| Detroit early    | 0.79  |

These AUC values correspond to the out-of-fold sample-level predictions
used here for operating-characteristic and decision-curve calculations.
They differ from the manuscript headline AUCs, which are patient-level
estimates reported in Analysis A: Detroit 0.83 (95% CI 0.76–0.90) and
Stanford 0.80 (95% CI 0.62–0.93).

## Operating characteristics at three clinically relevant cutoffs

### Stanford early (n=62 samples, 18 PE patients)

| Cutoff          | Threshold | Sens | Spec | PPV (cohort) | NPV (cohort) | PPV @ pop 4 % | NNT (aspirin) |
|-----------------|----------:|-----:|-----:|-------------:|-------------:|--------------:|--------------:|
| Youden          | 0.336     | 0.74 | 0.74 | 0.74         | 0.74         | **10.7 %**    | **31**        |
| Sens >= 0.80    | 0.234     | 0.81 | 0.68 | 0.71         | 0.78         | 9.4 %         | 35            |
| Sens >= 0.90    | 0.079     | 0.90 | 0.29 | 0.56         | 0.75         | 5.0 %         | 66            |

### Detroit early (n=221 samples, 59 PE patients)

| Cutoff          | Threshold | Sens | Spec | PPV (cohort) | NPV (cohort) | PPV @ pop 4 % | NNT (aspirin) |
|-----------------|----------:|-----:|-----:|-------------:|-------------:|--------------:|--------------:|
| Youden          | 0.315     | 0.75 | 0.75 | 0.67         | 0.82         | **11.2 %**    | **30**        |
| Sens >= 0.80    | 0.188     | 0.81 | 0.62 | 0.58         | 0.83         | 8.1 %         | 41            |
| Sens >= 0.90    | 0.055     | 0.91 | 0.36 | 0.48         | 0.86         | 5.6 %         | 60            |

## Key clinical findings

1. **The model nearly triples the post-test probability of PE.** At the
   Youden cutoff, a Detroit-early-positive woman has 11.2 % probability
   of PE vs the 4 % pre-test baseline — a clinically meaningful LR+ of
   ~3 (Bayes-adjusted).

2. **NNT with aspirin ≈ 30 women to prevent one PE case.** This is
   competitive with the FMF combined first-trimester screening
   (reported NNT 30-50 in randomized aspirin trials such as ASPRE).

3. **Stanford and Detroit show similar operating characteristics.**
   Despite different demographic composition (Stanford predominantly
   White, n=36; Detroit predominantly African American, n=166), the
   operating characteristics at the Youden cutoff are similar
   (Sens 0.74-0.75, Spec 0.74-0.75, PPV_pop 10.7-11.2 %, NNT 30-31).
   This is a consistent pattern across cohorts within the same
   registry; it does not constitute external validation, as both
   cohorts derive from the original Ghaemi 2022 dataset and Stanford
   is small (n=36).

4. **Sensitivity 0.90 trades off too much specificity** (drops to
   0.29-0.36). For a prenatal screening test, the Youden or
   "Sens >= 0.80" cutoff is the operating point that makes clinical
   sense.

## Suggested abstract sentence

> *In a population with 4 % preeclampsia prevalence, a SomaScan-based
> first-half-pregnancy classifier at the Youden cutoff (sensitivity 0.75,
> specificity 0.75) raises the post-test probability of preeclampsia
> from 4 % to 11 %, with a number-needed-to-treat of 30 women with
> low-dose aspirin to prevent one case (assuming aspirin RR 0.70).
> Both cohorts (Stanford n=36, Detroit n=166) yield similar operating
> characteristics despite different demographic composition, a
> consistent pattern that is hypothesis-generating but not external
> validation, since both cohorts are drawn from the original Ghaemi
> 2022 registry.*

## Reproducing

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\analysis_C_clinical_translation.py
python scripts\figure_decision_curve.py
```

Outputs in this folder:
- `operating_characteristics.csv` — table above as CSV
- `decision_curve.csv` — net benefit vs threshold
- `summary.json` — headline numbers
- `../figures/figure_decision_curve.png/.pdf` — Vickers DCA panel

## Caveats for the discussion

* Both cohorts are case-control sampled; the apparent prevalences (29 %
  Stanford, 27 % Detroit) are inflated. Recalibration assumes a 4 %
  population prevalence and uses Bayes' rule, which carries the implicit
  assumption that sensitivity and specificity are transportable to that
  population.
* NNT is back-of-envelope: assumes aspirin RR 0.70 (point estimate from
  ASPRE-type trials) and full adherence.
* External validation in a non-Wayne-State, non-Stanford cohort is the
  obvious next step (Analysi