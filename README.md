# preeclampsia-proteomics-reanalysis

Code and analytical traceability for a secondary reanalysis of the public
*Proteomic Models in Preeclampsia* registry (Ghaemi et al., 2022;
Figshare DOI [10.6084/m9.figshare.7962998](https://doi.org/10.6084/m9.figshare.7962998)).
The repository contains the source code, analysis scripts, intermediate
results (per-fold predictions, calibration tables, decision-curve values,
risk-tier grids, FCM edge weights, integrated-gradient pathway
attributions) and the publication figures generated from those results.

## Contents

```
src/                         Reusable Python modules
  data/                       Cohort loader and torch Dataset
  evaluation/                 Metrics and patient-level bootstrap
  models/                     Elastic-net, PathwayNet, IRM, transformer, SCARF
  pathways/                   Reactome mask construction
  preprocessing/              Log/centring transforms

scripts/                     One entry point per analysis
  run_baseline.py             Elastic-net replication of Ghaemi et al.
  train_stage2.py             PathwayNet, per cohort
  train_stage3_irm.py         PathwayNet + IRM, joint training
  train_ablation_pooled.py    PathwayNet pooled, no IRM
  train_scarf.py              SCARF self-supervised pre-training
  build_pathway_masks.py      Reactome -> protein-by-pathway masks
  diagnose_fold4.py           Stanford fold-4 robustness check
  interpret_pathways.py       Integrated gradients and Cohen's d
  analysis_A_early_prediction.py   <20-week elastic-net
  analysis_B_ga_windows.py         AUC per gestational window
  analysis_C_clinical_translation.py  Decision-curve and clinical metrics
  analysis_D_pathway_trajectories.py  Pathway activation over gestation
  analysis_E_trajectory_model.py      Trajectory transformer
  analysis_G_risk_stratification.py   Three-tier clinical pathway
  analysis_H_fcm_causal_map.py        Signed pathway graph + counterfactual
  analysis_J_calibration_and_tiers.py Calibration metrics, tier sensitivity
  analysis_K_pop_dca.py               Multi-prevalence DCA (2 / 4 / 8 %)
  figure_*.py                 Manuscript and supplementary figures

results/                     Per-analysis outputs and README per folder
  baseline/  stage2_pathway/  stage3_irm/  ablation_pooled/
  diagnostics/  interpretability/  stage1_scarf/
  A_early_prediction/  B_ga_windows/  C_clinical_translation/
  D_pathway_trajectories/  E_trajectory_model/  G_risk_stratification/
  H_fcm_causal/  J_calibration/  K_pop_dca/
  figures/                   Final publication PNG + PDF

data/external/reactome/      Public Reactome flat files
data/processed/              Pathway masks and SOMA -> UniProt map
data/raw/                    See README inside; the Excel is hosted on Figshare

requirements.txt             Pinned dependencies (CPU-only)
index.html                   Browseable summary of every analysis
```

## Reproducing the analyses

```bash
# Build a clean CPU-only environment
python -m venv .venv
source .venv/bin/activate          # PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Place the Ghaemi registry Excel into data/raw/
# (download from the Figshare DOI above)
#   data/raw/registry_proteomic_models_preeclampsia.xlsx

# Sanity check the loader
python scripts/smoke_test_data.py

# Run any analysis directly; each writes to its own results/ folder
python scripts/run_baseline.py
python scripts/analysis_A_early_prediction.py
python scripts/analysis_B_ga_windows.py
python scripts/analysis_C_clinical_translation.py
python scripts/analysis_D_pathway_trajectories.py
python scripts/analysis_E_trajectory_model.py
python scripts/analysis_G_risk_stratification.py
python scripts/analysis_H_fcm_causal_map.py
python scripts/analysis_J_calibration_and_tiers.py
python scripts/analysis_K_pop_dca.py
```

## Data availability

The two-cohort registry of plasma proteomic measurements analysed here is
public and was deposited by Ghaemi et al. on Figshare:
**doi: 10.6084/m9.figshare.7962998**. The Excel file is not redistributed
inside this repository; download it from Figshare and place it under
`data/raw/`. Reactome flat files (`ReactomePathways.txt`,
`ReactomePathwaysRelation.txt`, `UniProt2Reactome_All_Levels.txt`) are
included from the public Reactome release and are licensed under
Creative Commons CC BY 4.0.

## Reproducibility notes

- All analyses use a fixed random seed (`SEED = 0` unless otherwise
  noted in the script) and 5-fold cross-validation grouped by patient.
- 95 % confidence intervals are obtained from a patient-level
  non-parametric bootstrap with 1,000 resamples.
- All results were produced on a CPU-only environment (Python 3.10 /
  3.13) with the versions pinned in `requirements.txt`.

## Citation

If you use the code, please cite the dataset's original publication
(Ghaemi et al., 2022) and reference this repository.
