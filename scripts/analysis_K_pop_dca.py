"""Analysis K - Net benefit at multiple population prevalences.

Uses out-of-fold per-patient predictions from G_risk_stratification to
estimate sensitivity and specificity at each candidate threshold, then
computes the population-prevalence-corrected net benefit by:

    NB_model     = sens.p - (1-spec).(1-p).(pt/(1-pt))
    NB_treat_all = p      - (1-p).(pt/(1-pt))

for p in {0.02, 0.04, 0.08} and pt in [0.01, 0.50]. This is the
recalibrated form of the decision-curve analysis that the reviewer
requested as a supplementary sensitivity analysis.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "G_risk_stratification" / "per_patient_predictions.csv"
OUT_DIR = ROOT / "results" / "K_pop_dca"
FIG_DIR = ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def sens_spec_at(p, y, thr):
    yhat = (p >= thr).astype(int)
    tp = ((yhat == 1) & (y == 1)).sum()
    fn = ((yhat == 0) & (y == 1)).sum()
    fp = ((yhat == 1) & (y == 0)).sum()
    tn = ((yhat == 0) & (y == 0)).sum()
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return sens, spec


def net_benefit(sens, spec, p, pt):
    if pt >= 1: return float("nan")
    if np.isnan(sens) or np.isnan(spec): return float("nan")
    return sens * p - (1 - spec) * (1 - p) * (pt / (1 - pt))


def net_benefit_treat_all(p, pt):
    if pt >= 1: return float("nan")
    return p - (1 - p) * (pt / (1 - pt))


def figure_pop_dca(curves, out_png, out_pdf):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    colors = {"stanford": "#1f3a5f", "detroit": "#c75d2c"}
    for ax, prev in zip(axes, [0.02, 0.04, 0.08]):
        ax.axhline(0, color="#9aa0a6", linestyle=":", linewidth=1.0,
                   label="Treat none")
        thr = curves["thr"]
        ax.plot(thr, curves["treat_all"][prev],
                color="#9aa0a6", linestyle="--", linewidth=1.4,
                label="Treat all")
        for c in ["stanford", "detroit"]:
            ax.plot(thr, curves[c][prev], color=colors[c], linewidth=2.0,
                    label=c.title())
        ax.axvspan(0.05, 0.10, color="#f6e8c8", alpha=0.45, zorder=0)
        ax.set_xlim(0, 0.5)
        ax.set_xlabel(r"Threshold probability  $p_t$", fontsize=10.5)
        ax.set_title(f"Population prevalence  {int(prev*100)} %",
                     fontsize=11, pad=8)
        ax.yaxis.grid(True, color="#eef0f2", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Net benefit", fontsize=10.5)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               bbox_to_anchor=(0.5, -0.04), frameon=False,
               fontsize=9.5, ncols=4)
    fig.suptitle("Decision-curve analysis recalibrated to population "
                 "prevalence (Supplementary)", fontsize=12,
                 weight="medium", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    df = pd.read_csv(SRC)
    thr = np.linspace(0.01, 0.50, 50)
    curves = {"thr": thr.tolist(), "treat_all": {}}
    for prev in [0.02, 0.04, 0.08]:
        curves["treat_all"][prev] = [net_benefit_treat_all(prev, t) for t in thr]
    rows_export = []
    for cohort in ["stanford", "detroit"]:
        sub = df[df["cohort"] == cohort]
        y = sub["y_true"].values
        p = sub["p_mean"].values
        curves[cohort] = {}
        for prev in [0.02, 0.04, 0.08]:
            nb = []
            for t in thr:
                sens, spec = sens_spec_at(p, y, t)
                nb.append(net_benefit(sens, spec, prev, t))
                rows_export.append({"cohort": cohort,
                                     "prevalence": prev,
                                     "threshold": float(t),
                                     "sens": float(sens) if not np.isnan(sens) else None,
                                     "spec": float(spec) if not np.isnan(spec) else None,
                                     "nb_model": float(nb[-1]) if not np.isnan(nb[-1]) else None,
                                     "nb_treat_all": net_benefit_treat_all(prev, t)})
            curves[cohort][prev] = nb

    pd.DataFrame(rows_export).to_csv(OUT_DIR / "net_benefit_by_prevalence.csv",
                                       index=False)
    figure_pop_dca(curves,
                   FIG_DIR / "Figure_S3.png",
                   FIG_DIR / "Figure_S3.pdf")

    # Headline NB at pt=0.10 (typical aspirin threshold)
    print("Net benefit at pt = 0.10 (aspirin threshold) by prevalence:")
    print(f"{'Cohort':<10} {'Prev':>6} {'Model':>8} {'Treat-all':>10}")
    for cohort in ["stanford", "detroit"]:
        for prev in [0.02, 0.04, 0.08]:
            i = int(0.10 / 0.01) - 1
            nbm = curves[cohort][prev][i]
            nba = curves["treat_all"][prev][i]
            print(f"{cohort:<10} {prev:>6.2%} {nbm:>8.3f} {nba:>10.3f}")
    print()
    print(f"Saved: {FIG_DIR / 'Figure_S3.png'}")
    print(f"Saved: {OUT_DIR / 'net_benefit_by_prevalence.csv'}")


if __name__ == "__main__":
    main()
