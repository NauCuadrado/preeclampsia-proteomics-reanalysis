# Figure captions (publication-ready, English)

These are the captions to drop into the manuscript. They include all
methodological details required to interpret each figure on its own.

---

## Figure 1. Proteomic discrimination of preeclampsia across gestational age

> Area under the receiver-operating-characteristic curve (AUC-ROC) of an
> elastic-net classifier trained per cohort within consecutive 4-week
> gestational-age windows, evaluated by patient-grouped 5-fold
> cross-validation. **Filled orange circles**: Detroit cohort
> (n = 166 women, 666 plasma samples), connecting line with shaded
> 95 % bootstrap confidence band. **Open blue diamonds with whiskers**:
> Stanford cohort (n = 36 women, 98 samples), shown only for windows that
> satisfied the minimum-sample criterion (≥ 25 samples, ≥ 3 preeclampsia
> patients, ≥ 3 controls); whiskers denote the 95 % bootstrap CI. The
> dashed horizontal line at AUC = 0.5 marks chance discrimination; the
> dotted line at AUC = 0.70 marks a conventional threshold for "useful"
> screening tests. The cream band identifies the < 16-week window in
> which low-dose aspirin prophylaxis is most effective. The Detroit
> classifier reaches its peak AUC of 0.73 (95 % CI 0.62–0.84) in the
> 20–24-week window. The Stanford classifier achieves AUC 0.89 (95 % CI
> 0.71–1.00) already at 8–12 weeks of gestation, demonstrating that
> preeclampsia-associated proteomic alterations are detectable from the
> first trimester onward.

---

## Figure 2. Clinical net benefit of the proteomic classifier

> Decision-curve analysis (Vickers, 2006) for the early-trimester
> (< 20 weeks) elastic-net classifier in the Stanford cohort (panel a)
> and Detroit cohort (panel b). Net benefit is plotted as a function of
> the threshold probability $p_t$ at which a clinician would recommend
> aspirin prophylaxis. The solid coloured line is the SomaScan-based
> proteomic model evaluated on out-of-fold predictions; the dashed grey
> line shows the strategy of treating every woman with aspirin; the
> dotted grey horizontal line corresponds to treating no one. The cream
> band highlights the clinically relevant aspirin recommendation range
> (5–10 %). Shading between the model line and the next-best strategy
> identifies the threshold range in which the model is the preferred
> decision rule. The model provides positive net benefit relative to
> "treat none" across the entire range of clinically plausible
> thresholds in both cohorts and dominates "treat all" beyond
> $p_t \approx 0.20$ in Detroit and $p_t \approx 0.25$ in Stanford.

---

## Figure 3. Pathway activation trajectories across gestation

> Eight Reactome super-pathway nodes from the PathwayNet high layer,
> shown as activation versus gestational age in the Detroit cohort
> (n = 166 women, 666 samples). Each thin line is one participant
> (orange: women who developed preeclampsia; gray: controls). Thick
> lines and shaded bands show group means ± SEM in 2-week gestational
> bins (≥ 3 samples per bin). The top row (a–d) displays pathways
> selected by the highest integrated-gradients attribution toward the
> preeclampsia class (↑ in PE): Signaling by Interleukins, Metabolism
> of proteins, Innate Immune System, and IL-3 / IL-5 / GM-CSF
> signaling. The bottom row (e–h) displays pathways selected by the
> most negative Cohen's d in preeclampsia samples (↓ in PE): C-type
> lectin receptors, Signaling by NOTCH4, Autophagy, and Cardiac
> conduction. Mean group activations show visible separation between PE
> and Control trajectories from early gestation, including the 8–12 week
> interval in multiple panels; the cream band
> marks the aspirin prophylaxis window (< 16 weeks). The model
> recovered these pathways from the data alone, without prior
> knowledge of preeclampsia biology; the recovered signature combines
> inflammatory / innate-immune activation with disrupted vascular
> development (NOTCH4), placental autophagy and maternal hemodynamic
> adaptation — all biologically congruent with the prevailing
> pathophysiological model of preeclampsia.

---

## Suggested figure order in the manuscript

1. **Figure 1** — gestational-age curve (headline result).
2. **Figure 2** — decision-curve analysis (clinical translation).
3. **Figure 3** — pathway trajectories (biological narrative).

*(Optional supplementary figures: ROC curves per stage, calibration
plots, and the per-fold