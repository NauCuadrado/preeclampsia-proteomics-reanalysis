# Analysis D — Pathway trajectories across gestation

Visualizes how the activations of the most discriminative Reactome
pathways evolve through pregnancy in women who develop preeclampsia
versus controls.

## Setup

* PathwayNet trained on the full Detroit cohort (n=166 patients,
  666 plasma samples). Detroit was chosen over Stanford because of
  its larger size and the higher number of samples per patient,
  which is what makes trajectory visualisation possible.
* High-layer activations (151 Reactome super-pathways) extracted per
  sample.
* Eight pathways selected: 4 with the highest integrated-gradients
  attribution toward PE ("up in PE") and 4 with the most negative
  Cohen's d in PE samples ("down in PE"). Both rankings come from
  the prior interpretability analysis.
* Mean and ±SEM computed in 2-week gestational bins, with a minimum
  of 3 samples per bin to avoid noise.

## Selected pathways

| Direction   | Reactome ID    | Pathway name                               |
|-------------|----------------|--------------------------------------------|
| ↑ in PE     | R-HSA-449147   | Signaling by Interleukins                  |
| ↑ in PE     | R-HSA-392499   | Metabolism of proteins                     |
| ↑ in PE     | R-HSA-168249   | Innate Immune System                       |
| ↑ in PE     | R-HSA-512988   | Interleukin-3, Interleukin-5 and GM-CSF    |
| ↓ in PE     | R-HSA-5621481  | C-type lectin receptors (CLRs)             |
| ↓ in PE     | R-HSA-9013694  | Signaling by NOTCH4                        |
| ↓ in PE     | R-HSA-9612973  | Autophagy                                  |
| ↓ in PE     | R-HSA-5576891  | Cardiac conduction                         |

## Biological interpretation

The "up in PE" set is a coherent inflammatory / innate-immune block —
exactly what the obstetric literature predicts for early preeclampsia
pathophysiology. Toll-like receptor cascades and complement activation
(captured implicitly through the parent "Innate Immune System" node)
are activated as the placenta interfaces with maternal blood.

The "down in PE" set captures the disrupted vascular-developmental
program: NOTCH4 governs trophoblast invasion and spiral-artery
remodeling; Autophagy normally clears placental debris and is
suppressed in pre-eclamptic placentas; Cardiac conduction reflects
maternal hemodynamic adaptation.

The fact that the model picked these specific pathways through
purely data-driven masked-linear attribution — without being told
anything about preeclampsia biology — is one of the strongest
biological-validity arguments in the manuscript.

## Reproducing

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\analysis_D_pathway_trajectories.py
```

Outputs:
- `pathway_activations_detroit.csv` — per-sample activations of the
  selected pathways with patient ID, GA and group.
- `../figures/figure_pathway_trajectories.png/.pdf` — 2x4 panel
  trajectory figure.

## Figure caption (draft for the paper)

> *Pathway activation trajectories across gestation in the Detroit
> cohort (n=166 women, 666 plasma samples). Each thin line is one
> participant, color-coded by eventual outcome (PE: orange, Control:
> gray); thick lines and shaded bands show group means ± SEM in
> 2-week gestational bins. The four upper panels show pathways
> selected for highest integrated-gradients attribution toward
> preeclampsia; the four lower panels show pathways with the most
> negative Cohen's d in PE samples. Activations were extracted from
> the high-layer of a Reactome-informed PathwayNet trained on the
> full Detroit cohort.*

## Caveats

* This figure is exploratory / hypothesis-generating, not a formal
  statistical test. P-values per bin can be added but the multiplicity
  is large (8 pathways × 16 bins). For the paper we report effect
  sizes (Cohen's d, IG attribution) rather than per-bin p-values.
* Trajectories are smoothed across patients with very different
  sampling schedules (some have 4 samples in the first half, others
  in the second half). The figure communicates group-level patterns,
  not individual-level prediction.
