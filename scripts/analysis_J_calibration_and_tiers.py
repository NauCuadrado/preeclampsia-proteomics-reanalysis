"""Analysis J - Formal calibration metrics and tier sensitivity (R2 add).

Reads OOF per-patient probabilities from G_risk_stratification and:
  - computes Brier score, calibration slope/intercept, calibration-in-
    the-large, and a 10-bin calibration curve per cohort;
  - performs a sensitivity analysis of the Low/Moderate/High tier
    cutoffs on a 3x3 grid;
  - prints the full Low/Moderate/High confusion matrix per cohort;
  - produces a calibration figure (PNG + PDF) for the manuscript.
No external dependencies beyond numpy, pandas and matplotlib.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "G_risk_stratification" / "per_patient_predictions.csv"
OUT_DIR = ROOT / "results" / "J_calibration"
FIG_DIR = ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def safe_logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_logit(y, x):
    """Fit y ~ logistic(beta0 + beta1*x) via Newton-Raphson (no sklearn)."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    b0, b1 = 0.0, 1.0
    for _ in range(50):
        z = b0 + b1 * x
        p = 1.0 / (1.0 + np.exp(-z))
        w = p * (1 - p) + 1e-9
        X = np.column_stack([np.ones_like(x), x])
        W = np.diag(w)
        H = X.T @ W @ X
        g = X.T @ (y - p)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        b0 += step[0]; b1 += step[1]
        if abs(step[0]) + abs(step[1]) < 1e-8:
            break
    return b0, b1


def brier(y, p):
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


def calibration_in_the_large(y, p):
    return float(np.mean(p) - np.mean(y))


def calibration_table(y, p, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1]) if i < n_bins - 1 else \
            (p >= edges[i]) & (p <= edges[i + 1])
        if m.sum() < 2:
            continue
        rows.append({
            "bin_lo": float(edges[i]),
            "bin_hi": float(edges[i + 1]),
            "n": int(m.sum()),
            "mean_pred": float(p[m].mean()),
            "obs_freq":  float(y[m].mean()),
        })
    return pd.DataFrame(rows)


def confusion_3tier(df, lo=0.10, hi=0.30):
    out = df.copy()
    def bin_(v):
        if v < lo:  return "Low"
        if v < hi:  return "Moderate"
        return "High"
    out["tier"] = out["p_mean"].apply(bin_)
    return (out.groupby(["tier", "y_true"]).size()
              .unstack(fill_value=0)
              .reindex(["Low", "Moderate", "High"]))


def sensitivity_grid(df, lo_grid, hi_grid):
    rows = []
    n = len(df)
    total_pe = int(df["y_true"].sum())
    for lo in lo_grid:
        for hi in hi_grid:
            if hi <= lo: continue
            high_mask = df["p_mean"] >= hi
            mod_mask  = (df["p_mean"] >= lo) & (df["p_mean"] < hi)
            n_high = int(high_mask.sum()); n_mod = int(mod_mask.sum())
            n_low  = n - n_high - n_mod
            pe_high = int(df.loc[high_mask, "y_true"].sum())
            pe_mod  = int(df.loc[mod_mask, "y_true"].sum())
            pe_low  = total_pe - pe_high - pe_mod
            rows.append({
                "lo": lo, "hi": hi,
                "n_low": n_low, "n_mod": n_mod, "n_high": n_high,
                "pe_low": pe_low, "pe_mod": pe_mod, "pe_high": pe_high,
                "sens_high_only": pe_high / total_pe if total_pe else float("nan"),
                "sens_mod_or_high": (pe_mod + pe_high) / total_pe if total_pe else float("nan"),
                "ppv_high_obs":   pe_high / n_high if n_high else float("nan"),
                "ppv_mod_obs":    pe_mod  / n_mod  if n_mod  else float("nan"),
            })
    return pd.DataFrame(rows)


def figure_calibration(raws, briers, slopes, ints, citl, out_png, out_pdf):
    """Two-panel reliability diagram, one cohort per panel.

    Each calibration point is drawn as a marker whose area is
    proportional to the number of patients in that probability bin,
    so sparsely populated (noisy) bins are visually de-emphasised
    instead of being joined by a misleading thick zig-zag line. The
    bin count adapts to cohort size. Calibration metrics live in a
    boxed annotation in the empty lower-right corner, and a rug along
    the x-axis shows where the predicted probabilities actually fall.
    """
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    colors = {"detroit": "#c75d2c", "stanford": "#1f3a5f"}
    order = ["detroit", "stanford"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0), sharey=True)

    for ax, name in zip(axes, order):
        y, p = raws[name]
        col = colors[name]
        # Bin count scaled to sample size (Detroit ~10, Stanford ~5).
        n_bins = int(np.clip(len(p) // 7, 5, 10))
        ctbl = calibration_table(y, p, n_bins=n_bins)

        # Diagonal reference.
        ax.plot([0, 1], [0, 1], color="#9aa0a6", linestyle="--",
                linewidth=1.2, zorder=1)

        # Faint connector – present for shape, not emphasised.
        ax.plot(ctbl["mean_pred"], ctbl["obs_freq"], color=col,
                linewidth=1.0, alpha=0.35, zorder=2)

        # Calibration points: marker area scales with bin count
        # (capped so a single dominant bin does not crowd the axis).
        sizes = np.clip(28 + ctbl["n"].to_numpy() * 8.0, 28, 360)
        ax.scatter(ctbl["mean_pred"], ctbl["obs_freq"], s=sizes,
                   color=col, edgecolor="white", linewidth=1.4,
                   zorder=3, alpha=0.95)

        # Rug of predicted probabilities along the bottom.
        ax.plot(p, np.full_like(p, 0.015), "|", color=col,
                markersize=7, markeredgewidth=1.0, alpha=0.45,
                zorder=2)

        # Metrics box in the empty lower-right corner.
        txt = (f"Brier      {briers[name]:.3f}\n"
               f"Slope      {slopes[name]:.2f}\n"
               f"Intercept  {ints[name]:+.2f}\n"
               f"CITL       {citl[name]:+.2f}")
        ax.text(0.97, 0.04, txt, transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9.5,
                family="DejaVu Sans Mono",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                          edgecolor="#d4d7db", linewidth=0.9))

        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Mean predicted probability", fontsize=11.5)
        ax.set_axisbelow(True)
        ax.grid(True, color="#eef0f2", linewidth=0.9)
        ax.set_title(f"{name.title()}  (n = {len(p)} patients, "
                     f"{n_bins} bins)", fontsize=11.5, weight="medium",
                     pad=8, color=col)

    axes[0].set_ylabel("Observed PE proportion", fontsize=11.5)
    fig.suptitle("Calibration of the early-trimester elastic-net "
                 "classifier", fontsize=13, weight="medium", y=1.02)

    # Shared note: marker size encodes bin count.
    fig.text(0.5, -0.04,
             "Marker area is proportional to the number of patients in "
             "each probability bin; the rug shows the predicted-"
             "probability distribution.",
             ha="center", fontsize=9, color="#666")

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    df = pd.read_csv(SRC)
    curves, raws, briers, slopes, ints, citl = {}, {}, {}, {}, {}, {}
    summary = {}

    for cohort in ["stanford", "detroit"]:
        sub = df[df["cohort"] == cohort].copy()
        y = sub["y_true"].values.astype(float)
        p = sub["p_mean"].values.astype(float)
        b = brier(y, p)
        ctl = calibration_in_the_large(y, p)
        b0, b1 = fit_logit(y, safe_logit(p))
        ctbl = calibration_table(y, p, n_bins=10)
        curves[cohort] = ctbl
        raws[cohort] = (y, p)
        briers[cohort] = b; slopes[cohort] = b1
        ints[cohort] = b0; citl[cohort] = ctl
        print(f"=== {cohort} (n_patients={len(sub)}) ===")
        print(f"  Brier score          : {b:.3f}")
        print(f"  Calibration slope    : {b1:.3f}   (ideal = 1.0)")
        print(f"  Calibration intercept: {b0:+.3f}  (ideal = 0.0)")
        print(f"  Calibration-in-the-large (mean p - mean y): {ctl:+.3f}")
        print()
        print(f"  Calibration table:")
        print(ctbl.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print()
        cm = confusion_3tier(sub, 0.10, 0.30)
        print(f"  3-tier confusion (rows = tier, cols = y_true):")
        print(cm)
        print()
        summary[cohort] = {
            "n_patients": int(len(sub)),
            "brier": b, "calibration_slope": float(b1),
            "calibration_intercept": float(b0),
            "calibration_in_the_large": ctl,
        }

    # Sensitivity grid
    print("\n=== Tier sensitivity analysis (Detroit) ===")
    lo_grid = [0.05, 0.10, 0.15, 0.20]
    hi_grid = [0.20, 0.25, 0.30, 0.35, 0.40]
    sens = sensitivity_grid(df[df["cohort"] == "detroit"], lo_grid, hi_grid)
    print(sens.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    sens.to_csv(OUT_DIR / "tier_sensitivity_detroit.csv", index=False)
    print("\n=== Tier sensitivity analysis (Stanford) ===")
    sens_s = sensitivity_grid(df[df["cohort"] == "stanford"], lo_grid, hi_grid)
    print(sens_s.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    sens_s.to_csv(OUT_DIR / "tier_sensitivity_stanford.csv", index=False)

    summary["tier_sensitivity_detroit"] = sens.to_dict(orient="records")
    summary["tier_sensitivity_stanford"] = sens_s.to_dict(orient="records")
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    figure_calibration(raws, briers, slopes, ints, citl,
                       FIG_DIR / "Figure_6.png",
                       FIG_DIR / "Figure_6.pdf")
    print(f"\nSaved: {FIG_DIR / 'Figure_6.png'}")
    print(f"Saved: {OUT_DIR}/summary.json + tier_sensitivity_*.csv")


if __name__ == "__main__":
    main()
