# Analysis H — FCM causal map and counterfactual interventions

A regression-derived, signed-weighted directed graph (presented in the
Fuzzy Cognitive Map idiom) connecting clinical covariates → Reactome
super-pathway nodes → preeclampsia. Edges quantify standardised
associations and are interpretable in sign and magnitude. The same
model is then used to simulate single-pathway perturbations and
identify candidate intervention targets.

## Map structure

* **13 nodes**: 4 clinical (Age, BMI, Gravidity, Parity), 8 Reactome
  super-pathways (the same set used in Analysis D), and 1 outcome
  (preeclampsia).
* Pathway and clinical → PE edges: standardised coefficients of a
  joint L2-penalised logistic regression of PE on all 12 features
  (Detroit, n = 166 patients).
* Clinical → pathway edges: standardised coefficients of one linear
  regression per (pathway, clinical-variable) pair.

## Top edges (|weight| descending)

| Source                          | Target          | Weight    | Direction |
|---------------------------------|-----------------|----------:|-----------|
| Signaling by NOTCH4             | PE              | **−1.86** | protective |
| Protein metabolism              | PE              | **+1.39** | risk      |
| IL-3 / IL-5 / GM-CSF signaling  | PE              |  +0.95    | risk      |
| Autophagy                       | PE              |  −0.93    | protective |
| C-type lectin receptors (CLRs)  | PE              |  −0.80    | protective |
| Signaling by Interleukins       | PE              |  +0.79    | risk      |
| Innate Immune System            | PE              |  +0.73    | risk      |
| Cardiac conduction              | PE              |  −0.55    | protective |
| Gravidity                       | NOTCH4 signaling|  +0.38    |           |
| Gravidity                       | C-type lectin   |  +0.37    |           |

All signs are biologically coherent: vascular development (NOTCH4),
autophagy, lectin-mediated immune sensing, and maternal hemodynamic
adaptation (cardiac conduction) are *protective*; inflammatory /
innate-immune signaling is *risk-raising*.

## Counterfactual interventions (±1 SD at cohort mean, baseline P(PE) = 0.32)

| Pathway                          | Perturbation | Resulting P(PE) | Δ      |
|----------------------------------|-------------|----------------:|-------:|
| **Signaling by NOTCH4**          | **+1 SD**   | **0.07**        | **−0.25** |
| Protein metabolism               | −1 SD       | 0.11            | −0.22 |
| IL-3 / IL-5 / GM-CSF signaling   | −1 SD       | 0.16            | −0.17 |
| Autophagy                        | +1 SD       | 0.16            | −0.16 |
| C-type lectin receptors          | +1 SD       | 0.17            | −0.15 |
| Signaling by Interleukins        | −1 SD       | 0.18            | −0.14 |
| Innate Immune System             | −1 SD       | 0.18            | −0.14 |
| Cardiac conduction               | +1 SD       | 0.22            | −0.11 |

Top three risk-reducing interventions:
1. **Increase NOTCH4 signaling by 1 SD**: predicted risk 0.32 → 0.07 (−78 %).
2. **Decrease Protein metabolism by 1 SD**: 0.32 → 0.11.
3. **Decrease IL-3 / IL-5 / GM-CSF signaling by 1 SD**: 0.32 → 0.16.

## Manuscript paragraph (prescriptive interpretation)

> *Treating the standardised logistic coefficients of the PE outcome
> node as a fuzzy cognitive map allowed us to simulate single-pathway
> interventions. Restoring trophoblastic NOTCH4 signaling by one
> standard deviation reduced the simulated probability of
> preeclampsia from 0.32 to 0.07 in the average Detroit patient — the
> largest single counterfactual effect among the eight pathways
> examined. Suppressing aberrant protein-metabolism activation and
> dampening myeloid IL-3 / IL-5 / GM-CSF signaling were the next two
> most impactful interventions. These are necessarily hypothetical
> projections of a regression model and should be interpreted as
> testable, mechanism-anchored therapeutic hypotheses rather than
> validated effects, but they prioritise targets that align with
> independent obstetric literature on preeclampsia pathophysiology.*

## Caveats

* Edge weights come from a standardised regression on observational
  data. They are associational, not causal in the strict sense — a
  proper causal claim would require interventional data or strong
  identification assumptions.
* The simulation assumes that perturbing one pathway leaves all other
  pathways at their cohort means. In reality the pathways co-vary;
  full dynamic FCM iteration with pathway–pathway edges would relax
  this assumption.
* "± 1 SD" perturbations are convenient comparators but do not map to
  any specific real-world intervention without additional translation.

## Reproducing

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\analysis_H_fcm_causal_map.py
```

Outputs:
- `edge_weights.csv` — all signed edges
- `counterfactual_table.csv` — all 16 perturbations
- `summary.json`
- `../figures/figure_fcm_causal_map.png/.pdf` — Figure 4 of the paper
