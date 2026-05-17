# Pathway-level interpretability (Detroit-trained PathwayNet)

Two complementary rankings of the 151 high-level Reactome pathways:
- **Cohen's d** between PE and Control activations (population-level),
- **Integrated gradients** attribution on PE samples (model-level).

## Top pathways by |Cohen's d|

| reactome_id   | name                                                   |   cohens_d |
|:--------------|:-------------------------------------------------------|-----------:|
| R-HSA-5621481 | C-type lectin receptors (CLRs)                         |   -1.57086 |
| R-HSA-9013694 | Signaling by NOTCH4                                    |   -1.54124 |
| R-HSA-9612973 | Autophagy                                              |   -1.38776 |
| R-HSA-5576891 | Cardiac conduction                                     |   -1.38344 |
| R-HSA-187037  | Signaling by NTRK1 (TRKA)                              |   -1.33331 |
| R-HSA-2980766 | Nuclear Envelope Breakdown                             |   -1.28607 |
| R-HSA-4086400 | PCP/CE pathway                                         |   -1.28121 |
| R-HSA-212436  | Generic Transcription Pathway                          |   -1.24333 |
| R-HSA-4420097 | VEGFA-VEGFR2 Pathway                                   |   -1.23207 |
| R-HSA-877300  | Interferon gamma signaling                             |   -1.23158 |
| R-HSA-69052   | Switching of origins to a post-replicative state       |   -1.20398 |
| R-HSA-3108232 | SUMO E3 ligases SUMOylate target proteins              |   -1.1932  |
| R-HSA-76005   | Response to elevated platelet cytosolic Ca2+           |   -1.1723  |
| R-HSA-9769740 | Coagulation pathway                                    |   -1.13754 |
| R-HSA-983169  | Class I MHC mediated antigen processing & presentation |   -1.12365 |
| R-HSA-1169410 | Antimicrobial mechanism of IFN-stimulated genes        |   -1.10986 |
| R-HSA-76002   | Platelet activation, signaling and aggregation         |   -1.10905 |
| R-HSA-1280218 | Adaptive Immune System                                 |   -1.09825 |
| R-HSA-5633007 | Regulation of TP53 Activity                            |   -1.07127 |
| R-HSA-8875878 | MET promotes cell motility                             |   -1.05602 |
| R-HSA-2995410 | Nuclear Envelope (NE) Reassembly                       |   -1.04292 |
| R-HSA-162909  | Host Interactions of HIV factors                       |   -1.03959 |
| R-HSA-5602358 | Diseases associated with the TLR signaling cascade     |   -1.03132 |
| R-HSA-166658  | Complement cascade                                     |   -1.01554 |
| R-HSA-5668541 | TNFR2 non-canonical NF-kB pathway                      |   -1.01215 |


## Top pathways by integrated gradients

| reactome_id   | name                                                                    |   ig_attribution |
|:--------------|:------------------------------------------------------------------------|-----------------:|
| R-HSA-449147  | Signaling by Interleukins                                               |         0.932263 |
| R-HSA-392499  | Metabolism of proteins                                                  |         0.83084  |
| R-HSA-168249  | Innate Immune System                                                    |         0.756244 |
| R-HSA-512988  | Interleukin-3, Interleukin-5 and GM-CSF signaling                       |         0.589185 |
| R-HSA-168898  | Toll-like Receptor Cascades                                             |         0.54185  |
| R-HSA-8878171 | Transcriptional regulation by RUNX1                                     |         0.492356 |
| R-HSA-2173782 | Binding and Uptake of Ligands by Scavenger Receptors                    |         0.444027 |
| R-HSA-2980736 | Peptide hormone metabolism                                              |         0.44384  |
| R-HSA-69275   | G2/M Transition                                                         |         0.396863 |
| R-HSA-1474228 | Degradation of the extracellular matrix                                 |         0.378279 |
| R-HSA-2454202 | Fc epsilon receptor (FCERI) signaling                                   |         0.367659 |
| R-HSA-1227990 | Signaling by ERBB2 in Cancer                                            |         0.308283 |
| R-HSA-8848021 | Signaling by PTK6                                                       |         0.29784  |
| R-HSA-5654708 | Downstream signaling of activated FGFR3                                 |         0.295559 |
| R-HSA-447115  | Interleukin-12 family signaling                                         |         0.284145 |
| R-HSA-109582  | Hemostasis                                                              |         0.277948 |
| R-HSA-9909396 | Circadian clock                                                         |         0.253818 |
| R-HSA-6802957 | Oncogenic MAPK signaling                                                |         0.243815 |
| R-HSA-159854  | Gamma-carboxylation, transport, and amino-terminal cleavage of proteins |         0.237872 |
| R-HSA-3906995 | Diseases associated with O-glycosylation of proteins                    |         0.212372 |
| R-HSA-2029480 | Fcgamma receptor (FCGR) dependent phagocytosis                          |         0.206001 |
| R-HSA-4420097 | VEGFA-VEGFR2 Pathway                                                    |         0.192957 |
| R-HSA-446652  | Interleukin-1 family signaling                                          |         0.192719 |
| R-HSA-1793185 | Chondroitin sulfate/dermatan sulfate metabolism                         |         0.191159 |
| R-HSA-5688426 | Deubiquitination                                                        |         0.19109  |

