"""Analysis A — Early-trimester preeclampsia prediction.

Restricts every cohort to plasma samples drawn before 20 weeks of
gestation and re-runs the three best models from the main study:

  - Elastic-net baseline (per cohort, 5-fold GroupKFold)
  - PathwayNet (per cohort, 5-fold GroupKFold)
  - PathwayNet (joint pooled, 5-fold GroupKFold)

The clinical motivation is straightforward: aspirin prophylaxis only works
when started before 16-20 weeks. A model that classifies PE accurately on
early samples opens the door to actual prevention.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_all, common_proteins
from src.data.torch_dataset import fit_log2_zscore, apply_log2_zscore
from src.preprocessing.transforms import build_matrix, make_protein_pipeline
from src.models.pathway_net import (
    PathwayNet, PathwayNetConfig, somaid_to_protein_mask,
)
from src.evaluation.metrics import patient_bootstrap_auc

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA_PATH = ROOT / "data" / "raw" / "registry_proteomic_models_preeclampsia.xlsx"
MASKS_PATH = ROOT / "data" / "processed" / "pathway_masks.npz"
SOMA_MAP_PATH = ROOT / "data" / "processed" / "soma_to_uniprot.npz"
OUT_DIR = ROOT / "results" / "A_early_prediction"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
GA_CUTOFF = 20.0   # weeks
N_FOLDS = 5


# ---------------------------------------------------------------------------
# Filtering and bookkeeping
# ---------------------------------------------------------------------------
def filter_early(m, cutoff: float = GA_CUTOFF):
    """Return a new ModelingMatrix containing only samples with GA < cutoff."""
    keep = m.ga < cutoff
    from src.preprocessing.transforms import ModelingMatrix
    return ModelingMatrix(
        X=m.X.loc[keep].reset_index(drop=True),
        y=m.y[keep],
        groups=m.groups[keep],
        ga=m.ga[keep],
    )


def cohort_diagnostic(name, m_full, m_early):
    n_full, n_early = len(m_full), len(m_early)
    pat_full = set(m_full.groups);  pat_early = set(m_early.groups)
    pe_full = len({g for g, y in zip(m_full.groups, m_full.y) if y == 1})
    pe_early = len({g for g, y in zip(m_early.groups, m_early.y) if y == 1})
    return {
        "cohort": name,
        "samples_full": n_full, "samples_early": n_early,
        "patients_full": len(pat_full), "patients_early": len(pat_early),
        "pe_patients_full": pe_full, "pe_patients_early": pe_early,
        "ga_range_early": (
            float(m_early.ga.min()) if n_early else None,
            float(m_early.ga.max()) if n_early else None,
        ),
    }


# ---------------------------------------------------------------------------
# Baseline (elastic-net) — internal CV
# ---------------------------------------------------------------------------
def baseline_internal(m, label):
    print(f"\n[baseline-early] {label}  n={len(m)}")
    X, y, groups = m.X.values, m.y, m.groups
    cv = GroupKFold(n_splits=N_FOLDS)
    fold_aucs, all_y, all_p, all_g = [], [], [], []
    for fold, (tr, te) in enumerate(cv.split(X, y, groups=groups)):
        pipe = Pipeline([
            ("pre", make_protein_pipeline()),
            ("clf", LogisticRegression(penalty="elasticnet", solver="saga",
                                       l1_ratio=0.5, C=1.0, max_iter=5000,
                                       random_state=SEED)),
        ])
        gs = GridSearchCV(
            pipe, {"clf__C": [0.01, 0.1, 1.0, 10.0],
                   "clf__l1_ratio": [0.1, 0.5, 0.9]},
            cv=GroupKFold(n_splits=3), scoring="roc_auc", n_jobs=-1, refit=True,
        )
        gs.fit(X[tr], y[tr], groups=groups[tr])
        prob = gs.predict_proba(X[te])[:, 1]
        try:
            auc = roc_auc_score(y[te], prob)
        except ValueError:
            auc = float("nan")
        fold_aucs.append(auc)
        all_y.append(y[te]); all_p.append(prob); all_g.append(groups[te])
        print(f"  fold {fold}: AUC = {auc:.3f}")
    yA, pA, gA = (np.concatenate(all_y), np.concatenate(all_p),
                  np.concatenate(all_g))
    boot = patient_bootstrap_auc(yA, pA, gA, n_resamples=1000, random_state=SEED)
    return {"auc_per_fold": fold_aucs, **boot}


# ---------------------------------------------------------------------------
# PathwayNet utilities
# ---------------------------------------------------------------------------
def make_pnet(n_soma, p2l, l2h):
    cfg = PathwayNetConfig(n_proteins=n_soma, n_low=p2l.shape[1], n_high=l2h.shape[1])
    return PathwayNet(cfg, p2l, l2h).to(DEVICE)


def train_pnet(model, X, y, c, epochs=120, lr=1e-3, weight_decay=1e-4,
               batch_size=32):
    Xt = torch.from_numpy(X).float().to(DEVICE)
    yt = torch.from_numpy(y).float().to(DEVICE)
    ct = torch.from_numpy(c).float().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = len(Xt)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            logits = model(Xt[idx], ct[idx])
            loss = F.binary_cross_entropy_with_logits(logits, yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()


def predict_pnet(model, X, c):
    model.eval()
    with torch.no_grad():
        Xt = torch.from_numpy(X).float().to(DEVICE)
        ct = torch.from_numpy(c).float().to(DEVICE)
        z = model(Xt, ct).cpu().numpy()
    return 1.0 / (1.0 + np.exp(-z))


def pnet_internal(m, p2l, l2h, label):
    print(f"\n[pnet-early] {label}  n={len(m)}")
    X_raw = m.X.values.astype(np.float32); y = m.y; groups = m.groups
    ga = m.ga.astype(np.float32).reshape(-1, 1)
    cv = GroupKFold(n_splits=N_FOLDS)
    fold_aucs, all_y, all_p, all_g = [], [], [], []
    for fold, (tr, te) in enumerate(cv.split(X_raw, y, groups=groups)):
        mean, std = fit_log2_zscore(X_raw[tr])
        Xtr = apply_log2_zscore(X_raw[tr], mean, std)
        Xte = apply_log2_zscore(X_raw[te], mean, std)
        gtr, gte = ga[tr], ga[te]
        gmean, gstd = gtr.mean(), gtr.std() + 1e-6
        ctr = ((gtr - gmean) / gstd).astype(np.float32)
        cte = ((gte - gmean) / gstd).astype(np.float32)
        torch.manual_seed(SEED + fold)
        model = make_pnet(Xtr.shape[1], p2l, l2h)
        train_pnet(model, Xtr.astype(np.float32),
                   y[tr].astype(np.float32), ctr)
        prob = predict_pnet(model, Xte.astype(np.float32), cte)
        try:
            auc = roc_auc_score(y[te], prob)
        except ValueError:
            auc = float("nan")
        fold_aucs.append(auc)
        all_y.append(y[te]); all_p.append(prob); all_g.append(groups[te])
        print(f"  fold {fold}: AUC = {auc:.3f}")
    yA, pA, gA = (np.concatenate(all_y), np.concatenate(all_p),
                  np.concatenate(all_g))
    boot = patient_bootstrap_auc(yA, pA, gA, n_resamples=1000, random_state=SEED)
    return {"auc_per_fold": fold_aucs, **boot}


def pnet_joint_pooled(mS, mD, p2l, l2h):
    """Train PathwayNet on pooled cohorts; 5-fold GKF, evaluate per cohort."""
    print("\n[pnet-early] joint pooled")
    folds_S = list(GroupKFold(n_splits=N_FOLDS).split(mS.X.values, mS.y,
                                                     groups=mS.groups))
    folds_D = list(GroupKFold(n_splits=N_FOLDS).split(mD.X.values, mD.y,
                                                     groups=mD.groups))
    pS, pD, yS_all, yD_all, gS_all, gD_all = [], [], [], [], [], []
    for k in range(N_FOLDS):
        trS, teS = folds_S[k]; trD, teD = folds_D[k]
        XS_tr_raw = mS.X.values[trS].astype(np.float32)
        XS_te_raw = mS.X.values[teS].astype(np.float32)
        XD_tr_raw = mD.X.values[trD].astype(np.float32)
        XD_te_raw = mD.X.values[teD].astype(np.float32)
        mS_mu, mS_sd = fit_log2_zscore(XS_tr_raw)
        mD_mu, mD_sd = fit_log2_zscore(XD_tr_raw)
        XS_tr = apply_log2_zscore(XS_tr_raw, mS_mu, mS_sd)
        XS_te = apply_log2_zscore(XS_te_raw, mS_mu, mS_sd)
        XD_tr = apply_log2_zscore(XD_tr_raw, mD_mu, mD_sd)
        XD_te = apply_log2_zscore(XD_te_raw, mD_mu, mD_sd)
        ga_S_tr = mS.ga[trS].astype(np.float32).reshape(-1, 1)
        ga_S_te = mS.ga[teS].astype(np.float32).reshape(-1, 1)
        ga_D_tr = mD.ga[trD].astype(np.float32).reshape(-1, 1)
        ga_D_te = mD.ga[teD].astype(np.float32).reshape(-1, 1)
        gSm, gSs = ga_S_tr.mean(), ga_S_tr.std() + 1e-6
        gDm, gDs = ga_D_tr.mean(), ga_D_tr.std() + 1e-6
        cS_tr = ((ga_S_tr - gSm) / gSs).astype(np.float32)
        cS_te = ((ga_S_te - gSm) / gSs).astype(np.float32)
        cD_tr = ((ga_D_tr - gDm) / gDs).astype(np.float32)
        cD_te = ((ga_D_te - gDm) / gDs).astype(np.float32)

        X_tr = np.vstack([XS_tr.astype(np.float32), XD_tr.astype(np.float32)])
        y_tr = np.concatenate([mS.y[trS], mD.y[trD]]).astype(np.float32)
        c_tr = np.vstack([cS_tr, cD_tr])
        torch.manual_seed(SEED + k)
        model = make_pnet(X_tr.shape[1], p2l, l2h)
        train_pnet(model, X_tr, y_tr, c_tr)
        p_s = predict_pnet(model, XS_te.astype(np.float32), cS_te)
        p_d = predict_pnet(model, XD_te.astype(np.float32), cD_te)
        try:
            aS = roc_auc_score(mS.y[teS], p_s)
        except ValueError:
            aS = float("nan")
        try:
            aD = roc_auc_score(mD.y[teD], p_d)
        except ValueError:
            aD = float("nan")
        print(f"  fold {k}: Stanford {aS:.3f}   Detroit {aD:.3f}")
        pS.append(p_s); pD.append(p_d)
        yS_all.append(mS.y[teS]); yD_all.append(mD.y[teD])
        gS_all.append(mS.groups[teS]); gD_all.append(mD.groups[teD])
    pS = np.concatenate(pS); pD = np.concatenate(pD)
    yS = np.concatenate(yS_all); yD = np.concatenate(yD_all)
    gS = np.concatenate(gS_all); gD = np.concatenate(gD_all)
    return {
        "stanford": patient_bootstrap_auc(yS, pS, gS, n_resamples=1000,
                                         random_state=SEED),
        "detroit":  patient_bootstrap_auc(yD, pD, gD, n_resamples=1000,
                                         random_state=SEED),
    }


# ---------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Device: {DEVICE}  GA cutoff: < {GA_CUTOFF} weeks")

    # ---- Load data + masks --------------------------------------------
    cohorts = load_all(DATA_PATH)
    common = common_proteins(cohorts)
    m_S_full = build_matrix(cohorts["stanford"], features=common)
    m_D_full = build_matrix(cohorts["detroit"], features=common)
    m_S = filter_early(m_S_full)
    m_D = filter_early(m_D_full)

    diag = [cohort_diagnostic("stanford", m_S_full, m_S),
            cohort_diagnostic("detroit",  m_D_full, m_D)]
    pd.DataFrame(diag).to_csv(OUT_DIR / "sample_diagnostic.csv", index=False)
    print("\nSample-size diagnostic:")
    for d in diag:
        print(f"  {d['cohort']}: full={d['samples_full']} samples / "
              f"{d['patients_full']} patients ; "
              f"early(<{GA_CUTOFF}w)={d['samples_early']} samples / "
              f"{d['patients_early']} patients "
              f"({d['pe_patients_early']} PE).  GA range {d['ga_range_early']}")

    if min(len(m_S), len(m_D)) == 0:
        raise RuntimeError("Empty early subset for one cohort. Aborting.")

    masks = np.load(MASKS_PATH, allow_pickle=True)
    smap = np.load(SOMA_MAP_PATH, allow_pickle=True)
    p2l_soma = somaid_to_protein_mask(
        protein_to_low=masks["protein_to_low"],
        soma_uniprot=list(smap["uniprots"]),
        ordered_uniprot=list(masks["uniprot_ids"]),
    )
    l2h = masks["low_to_high"]

    summary = {"setup": {"ga_cutoff": GA_CUTOFF, "seed": SEED},
               "diagnostic": diag,
               "baseline": {}, "pathway_per_cohort": {}, "pathway_joint": {}}

    # ---- Baseline elastic-net per cohort (early) ----------------------
    if len({y for y in m_S.y}) > 1:
        summary["baseline"]["stanford"] = baseline_internal(m_S, "stanford")
    else:
        summary["baseline"]["stanford"] = {"note": "single class only"}
    if len({y for y in m_D.y}) > 1:
        summary["baseline"]["detroit"] = baseline_internal(m_D, "detroit")
    else:
        summary["baseline"]["detroit"] = {"note": "single class only"}

    # ---- PathwayNet per cohort (early) --------------------------------
    if len({y for y in m_S.y}) > 1:
        summary["pathway_per_cohort"]["stanford"] = pnet_internal(
            m_S, p2l_soma, l2h, "stanford")
    if len({y for y in m_D.y}) > 1:
        summary["pathway_per_cohort"]["detroit"] = pnet_internal(
            m_D, p2l_soma, l2h, "detroit")

    # ---- PathwayNet joint (early) -------------------------------------
    summary["pathway_joint"] = pnet_joint_pooled(m_S, m_D, p2l_soma, l2h)

    # ---- Persist -------------------------------------------------------
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    # Pretty comparison vs full-GA numbers (the reference table)
    full = {
        "baseline_full":     {"stanford": 0.823, "detroit": 0.672},
        "pathway_pc_full":   {"stanford": 0.743, "detroit": 0.736},
        "pathway_joint_full":{"stanford": 0.714, "detroit": 0.730},
    }
    cmp_rows = []
    for cohort in ("stanford", "detroit"):
        cmp_rows.append({
            "cohort": cohort,
            "model": "baseline (elastic-net)",
            "auc_full":  full["baseline_full"][cohort],
            "auc_early": summary["baseline"].get(cohort, {}).get("auc"),
        })
        cmp_rows.append({
            "cohort": cohort,
            "model": "PathwayNet (per cohort)",
            "auc_full":  full["pathway_pc_full"][cohort],
            "auc_early": summary["pathway_per_cohort"].get(cohort, {}).get("auc"),
        })
        cmp_rows.append({
            "cohort": cohort,
            "model": "PathwayNet (joint pooled)",
            "auc_full":  full["pathway_joint_full"][cohort],
            "auc_early": summary["pathway_joint"].get(cohort, {}).get("auc"),
        })
    pd.DataFrame(cmp_rows).to_csv(OUT_DIR / "comparison_full_vs_early.csv",
                                  index=False)

    print("\n=== Analysis A — full vs early-only AUC ===")
    print(pd.DataFrame(cmp_rows).to_string(index=False))
    print(f"\nResults saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
