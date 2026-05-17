"""Analysis H — Fuzzy Cognitive Map (FCM) and counterfactual analysis.

Builds an interpretable, directed, signed-weighted graph that connects:

    [clinical covariates]  ->  [Reactome super-pathways]  ->  [Preeclampsia]

Edge weights are estimated from the Detroit cohort:
  * pathway -> PE and clinical -> PE come from one joint L2-penalised
    logistic regression of PE on standardised pathways + clinical
    covariates (its coefficients ARE the standardised effects);
  * clinical -> pathway weights come from one linear regression per
    (pathway, clinical) pair, again on standardised features.

We then run a counterfactual simulation: perturbing each pathway's
activation by +/- 1 standard deviation, hold everything else at the
cohort mean, and read the resulting change in predicted PE probability.
The pathways with the largest negative delta when *increased* are
candidate disease drivers; the largest positive delta when *decreased*
are protective candidates. This gives a prescriptive "what intervention
moves the needle most" interpretation.

Caveat: this is a regression-derived causal-pathway map, not a fully
dynamic Fuzzy Cognitive Map (no feedback iteration). The visual idiom
follows FCM conventions for readability.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_all

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA_PATH = ROOT / "data" / "raw" / "registry_proteomic_models_preeclampsia.xlsx"
ACT_PATH  = ROOT / "results" / "D_pathway_trajectories" / "pathway_activations_detroit.csv"
OUT_DIR   = ROOT / "results" / "H_fcm_causal"
FIG_DIR   = ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 0

PRETTY_PATHWAY = {
    "R-HSA-449147":  "IL signaling",
    "R-HSA-392499":  "Protein metabolism",
    "R-HSA-168249":  "Innate immune",
    "R-HSA-512988":  "IL-3/IL-5/GM-CSF",
    "R-HSA-5621481": "C-type lectin recept.",
    "R-HSA-9013694": "NOTCH4 signaling",
    "R-HSA-9612973": "Autophagy",
    "R-HSA-5576891": "Cardiac conduction",
}
CLINICAL = ["Age", "BMI", "Gravidity", "Parity"]

# Visual constants
COLOR_CLIN = "#4d7a90"
COLOR_PATH = "#5a6675"
COLOR_OUT  = "#c75d2c"
COLOR_POS  = "#c75d2c"   # edges that raise PE risk
COLOR_NEG  = "#3d6b3a"   # edges that lower PE risk


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------
def load_patient_table():
    cohorts = load_all(DATA_PATH)
    pat = cohorts["detroit"].patients.copy()
    pat["PE"] = (pat["Group"] == "PE").astype(int)

    act = pd.read_csv(ACT_PATH)
    pid_to_first_ga = act.groupby("patient_id")["GA"].min().rename("GA_first")
    pat = pat.merge(pid_to_first_ga, left_on="ID", right_index=True, how="inner")

    pathway_cols = [c for c in PRETTY_PATHWAY if c in act.columns]
    pmeans = act.groupby("patient_id")[pathway_cols].mean()
    pat = pat.merge(pmeans, left_on="ID", right_index=True, how="inner")

    pat["BMI"] = pat["BMI"].fillna(pat["BMI"].median())
    return pat, pathway_cols


def zscore(s):
    return (s - s.mean()) / (s.std(ddof=0) + 1e-9)


# ---------------------------------------------------------------------------
# Edge weight estimation
# ---------------------------------------------------------------------------
def fit_edges(pat: pd.DataFrame, pathway_cols: list[str]):
    """Return dict of standardised edge weights."""
    Z = pat.copy()
    feat_cols = CLINICAL + pathway_cols
    for c in feat_cols:
        Z[c] = zscore(pat[c].astype(float))

    # ---- features -> PE (joint logistic regression with L2) -----------
    X = Z[feat_cols].values
    y = Z["PE"].values.astype(int)
    log = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs",
                              max_iter=5000, random_state=SEED)
    log.fit(X, y)
    feat_to_pe = dict(zip(feat_cols, log.coef_[0]))
    intercept_pe = float(log.intercept_[0])

    # ---- clinical -> pathway (one linear regression per pair) ---------
    clin_to_path = {}
    Xc = Z[CLINICAL].values
    for p in pathway_cols:
        yp = Z[p].values
        lin = LinearRegression()
        lin.fit(Xc, yp)
        for c, w in zip(CLINICAL, lin.coef_):
            clin_to_path[(c, p)] = float(w)

    return {
        "feat_to_pe": feat_to_pe,
        "intercept_pe": intercept_pe,
        "clin_to_path": clin_to_path,
        "log_model": log,
        "feat_cols": feat_cols,
    }


# ---------------------------------------------------------------------------
# Counterfactual simulation
# ---------------------------------------------------------------------------
def counterfactual_table(pat: pd.DataFrame, pathway_cols: list[str],
                         fit: dict) -> pd.DataFrame:
    """Perturb each pathway by +/-1 SD and report change in PE risk."""
    Z = pat.copy()
    feat_cols = fit["feat_cols"]
    for c in feat_cols:
        Z[c] = zscore(pat[c].astype(float))

    base_X = Z[feat_cols].mean(axis=0).values.reshape(1, -1)  # cohort mean
    base_p = float(fit["log_model"].predict_proba(base_X)[0, 1])

    rows = []
    for p in pathway_cols:
        idx = feat_cols.index(p)
        for delta, tag in [(+1.0, "+1 SD"), (-1.0, "-1 SD")]:
            X = base_X.copy()
            X[0, idx] = delta            # since features are z-scored, +1 means +1 SD
            prob = float(fit["log_model"].predict_proba(X)[0, 1])
            rows.append({
                "pathway_id": p,
                "pathway_name": PRETTY_PATHWAY[p],
                "perturbation": tag,
                "baseline_risk": base_p,
                "counterfactual_risk": prob,
                "delta_risk": prob - base_p,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# FCM visualisation
# ---------------------------------------------------------------------------
def draw_fcm(fit: dict, pathway_cols: list[str], edge_threshold: float = 0.15):
    """Draws the causal map as a three-column figure.

    Clinical nodes on the left, pathway nodes in the middle, PE on the right.
    Edges shown only if |weight| >= edge_threshold.
    """
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    })
    fig, ax = plt.subplots(figsize=(11.5, 7.5))

    # ---- Lay out nodes -------------------------------------------------
    col_x = {"clin": 0.10, "path": 0.50, "out": 0.92}
    clin_y = np.linspace(0.85, 0.20, len(CLINICAL))
    path_y = np.linspace(0.93, 0.07, len(pathway_cols))
    out_y  = 0.50

    pos = {}
    for c, y in zip(CLINICAL, clin_y):       pos[c] = (col_x["clin"], y)
    for p, y in zip(pathway_cols, path_y):   pos[p] = (col_x["path"], y)
    pos["PE"] = (col_x["out"], out_y)

    # ---- Draw edges (under nodes) --------------------------------------
    def edge(src, dst, weight, lw_scale=4.0):
        if abs(weight) < edge_threshold: return
        x0, y0 = pos[src]; x1, y1 = pos[dst]
        col = COLOR_POS if weight > 0 else COLOR_NEG
        lw = 0.5 + lw_scale * abs(weight)
        alpha = min(0.85, 0.30 + 0.55 * abs(weight))
        ar = FancyArrowPatch(
            (x0 + 0.04, y0), (x1 - 0.04, y1),
            arrowstyle="-|>", mutation_scale=12,
            color=col, linewidth=lw, alpha=alpha,
            connectionstyle="arc3,rad=0.05", zorder=2,
        )
        ax.add_patch(ar)

    for c in CLINICAL:
        edge(c, "PE", fit["feat_to_pe"][c])
        for p in pathway_cols:
            edge(c, p, fit["clin_to_path"][(c, p)])
    for p in pathway_cols:
        edge(p, "PE", fit["feat_to_pe"][p])

    # ---- Draw nodes -----------------------------------------------------
    def node(label, xy, color, txt_color="#222", w=0.18, h=0.07):
        box = FancyBboxPatch(
            (xy[0] - w / 2, xy[1] - h / 2), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.020",
            facecolor=color, edgecolor="#222", linewidth=1.0, alpha=0.95, zorder=5,
        )
        ax.add_patch(box)
        ax.text(xy[0], xy[1], label, ha="center", va="center",
                fontsize=9, color=txt_color, zorder=6, weight="medium")

    for c in CLINICAL:
        node(c, pos[c], "#cfdce4")
    for p in pathway_cols:
        node(PRETTY_PATHWAY[p], pos[p], "#e2e5e9", w=0.20)
    node("PE", pos["PE"], COLOR_OUT, txt_color="white", w=0.12, h=0.09)

    # Column labels
    ax.text(col_x["clin"], 0.98, "Clinical", fontsize=11,
            color=COLOR_CLIN, ha="center", weight="bold")
    ax.text(col_x["path"], 0.99, "Pathway nodes  (Reactome)",
            fontsize=11, color=COLOR_PATH, ha="center", weight="bold")
    ax.text(col_x["out"], 0.62, "Outcome", fontsize=11,
            color=COLOR_OUT, ha="center", weight="bold")

    # Legend
    ax.plot([], [], color=COLOR_POS, linewidth=3,
            label="positive (raises PE risk)")
    ax.plot([], [], color=COLOR_NEG, linewidth=3,
            label="negative (protective)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.06),
              frameon=False, fontsize=10, ncols=2)

    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()

    png = FIG_DIR / "figure_fcm_causal_map.png"
    pdf = FIG_DIR / "figure_fcm_causal_map.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print("Saved:", png)
    print("Saved:", pdf)


# ---------------------------------------------------------------------------
def main():
    np.random.seed(SEED)
    pat, pathway_cols = load_patient_table()
    print(f"Detroit patients with both clinical + activation data: {len(pat)}")
    print(f"  PE patients: {int(pat['PE'].sum())}")
    print(f"  Pathway nodes: {len(pathway_cols)}")
    print(f"  Clinical nodes: {len(CLINICAL)}")

    fit = fit_edges(pat, pathway_cols)

    # ---- Persist edge table -------------------------------------------
    rows = []
    for c in CLINICAL:
        rows.append({"source": c, "target": "PE",
                     "weight": fit["feat_to_pe"][c]})
        for p in pathway_cols:
            rows.append({"source": c, "target": PRETTY_PATHWAY[p],
                         "weight": fit["clin_to_path"][(c, p)]})
    for p in pathway_cols:
        rows.append({"source": PRETTY_PATHWAY[p], "target": "PE",
                     "weight": fit["feat_to_pe"][p]})
    edge_df = pd.DataFrame(rows).sort_values("weight", key=abs, ascending=False)
    edge_df.to_csv(OUT_DIR / "edge_weights.csv", index=False)

    print("\nTop 10 edges by |weight|:")
    print(edge_df.head(10).to_string(index=False,
                                       float_format=lambda v: f"{v:+.3f}"))

    # ---- Counterfactual table -----------------------------------------
    cf = counterfactual_table(pat, pathway_cols, fit)
    cf.to_csv(OUT_DIR / "counterfactual_table.csv", index=False)
    print("\nCounterfactual perturbations (+/- 1 SD at cohort mean):")
    print(cf.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    # ---- Headline interventions: top 3 risk-reducing perturbations ----
    reduce = (cf[cf["delta_risk"] < 0]
              .sort_values("delta_risk")
              .head(3))
    print("\nTop 3 simulated risk-reducing interventions:")
    for _, r in reduce.iterrows():
        print(f"  {r['pathway_name']:<22}  {r['perturbation']:<6}  "
              f"baseline {r['baseline_risk']:.2f} -> "
              f"{r['counterfactual_risk']:.2f}  "
              f"(Δ {r['delta_risk']:+.3f})")

    # ---- Visualise -----------------------------------------------------
    draw_fcm(fit, pathway_cols)

    # ---- Save summary --------------------------------------------------
    summary = {
        "n_patients": int(len(pat)),
        "n_pe": int(pat["PE"].sum()),
        "intercept_PE": float(fit["intercept_pe"]),
        "feat_to_pe_weights": {k: float(v) for k, v in fit["feat_to_pe"].items()},
        "top_3_risk_reducing": reduce.to_dict(orient="records"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nResults saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
