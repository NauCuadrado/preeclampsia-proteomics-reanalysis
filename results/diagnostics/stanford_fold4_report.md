# Stanford fold 4 — failure diagnostic

## Patients in fold 4

|   ID | Group   |   Age |      BMI | Race      |   Gravidity |   Parity |   patient_id |   y_true |   baseline_score |   stage2_score | correct_baseline   | correct_stage2   |
|-----:|:--------|------:|---------:|:----------|------------:|---------:|-------------:|---------:|-----------------:|---------------:|:-------------------|:-----------------|
|    1 | PE      |    38 |  26.0668 | Caucasian |           2 |        2 |            1 |        1 |         0.16707  |       0.430316 | False              | False            |
|    8 | Control |    29 |  25.7157 | Caucasian |           2 |        1 |            8 |        0 |         0.213607 |       0.345399 | True               | True             |
|   10 | Control |    28 | nan      | Caucasian |           1 |        1 |           10 |        0 |         0.103461 |       0.421537 | True               | True             |
|   16 | PE      |    38 |  23.2434 | Caucasian |           1 |        1 |           16 |        1 |         0.46269  |       0.400577 | False              | False            |
|   21 | Control |    30 |  28.5238 | Caucasian |           3 |        1 |           21 |        0 |         0.980613 |       0.511337 | False              | False            |
|   22 | Control |    29 |  22.3863 | Caucasian |           1 |        1 |           22 |        0 |         0.42966  |       0.55541  | True               | False            |
|   26 | Control |    37 |  18.5185 | Caucasian |           2 |        2 |           26 |        0 |         0.318455 |       0.533666 | True               | False            |

## Clinical comparison vs the rest of Stanford

| variable   |   fold4_mean |   rest_mean |   fold4_std |   rest_std |
|:-----------|-------------:|------------:|------------:|-----------:|
| Age        |     32.7143  |    31.5517  |    4.68025  |    5.76682 |
| BMI        |     24.0758  |    25.0253  |    3.48908  |    5.78112 |
| Gravidity  |      1.71429 |     2.2069  |    0.755929 |    1.83963 |
| Parity     |      1.28571 |     1.72414 |    0.48795  |    1.30648 |

## Sample-level group composition

```
Group  PE-early  PE-late  Term
ID                            
1             3        0     0
8             0        0     2
10            0        0     3
16            0        3     0
21            0        0     2
22            0        0     3
26            0        0     3
```
