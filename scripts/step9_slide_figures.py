"""Slide-sized figures for the final presentation (the bar charts are native PowerPoint charts).

CPU only.  Usage:
    python scripts/step9_slide_figures.py
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import metrics_lib as M
from config import FIGURES_DIR, RUNS_DIR
from step5_analyze import ENCODERS, INK, MUTED, GRID, alpha_of, is_main_run, load_runs

BLUE, ORANGE = ENCODERS["prottrans"][1], ENCODERS["esm2"][1]
plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "legend.fontsize": 13,
                     "savefig.dpi": 200})


def main_runs(runs):
    """One run per (encoder, split, fold): seed 1, no paper-setting runs."""
    return [r for r in runs if r["seed"] == 1 and is_main_run(r)]


def pooled(runs, enc, split, part="test"):
    dfs = [r[part] for r in runs if r["encoder"] == enc and r["split"] == split and part in r]
    return pd.concat(dfs, ignore_index=True)


def fig_u_vs_p(runs, enc="prottrans", split="cold_target"):
    """Vacuity is almost a deterministic function of the predicted probability."""
    df = pooled(runs, enc, split)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.scatter(df["prob"], df["u"], s=4, alpha=0.25, color=BLUE, linewidths=0, rasterized=True)
    ax.set_xlabel("Predicted probability of interaction  p")
    ax.set_ylabel("Evidential uncertainty  u = K/S")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    fig.savefig(os.path.join(FIGURES_DIR, "fig_u_vs_p.png"))
    plt.close(fig)


def fig_ood_hist(runs, enc="prottrans"):
    """u on seen (test_id) vs unseen (test) pairs, pooled over the 5 folds of each cold split."""
    panels = [("cold_drug", "New drugs"), ("cold_target", "New kinase families")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    bins = np.linspace(0, 0.6, 31)
    for ax, (split, title) in zip(axes, panels):
        seen, unseen = pooled(runs, enc, split, "test_id"), pooled(runs, enc, split, "test")
        a = M.ood_auroc(seen["u"].values, unseen["u"].values)
        ax.hist(seen["u"], bins=bins, density=True, color=MUTED, alpha=0.45, label="Seen in training")
        ax.hist(unseen["u"], bins=bins, density=True, histtype="step", linewidth=2.5, color=ORANGE,
                label="Unseen")
        ax.set_title(f"{title}   (separation AUROC {a:.2f})", loc="left")
        ax.set_xlabel("Evidential uncertainty  u")
    axes[0].set_ylabel("Density")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig_ood_hist.png"))
    plt.close(fig)


def fig_risk_coverage(runs, enc="prottrans"):
    """Selective prediction: rejecting by u vs by 1 - max p (pooled over folds)."""
    panels = [("random", "Random split"), ("cold_target", "New kinase families"),
              ("cold_drug", "New drugs")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, (split, title) in zip(axes, panels):
        df = pooled(runs, enc, split)
        y, prob = df["label"].values, df["prob"].values
        correct = ((prob > 0.5).astype(int) == y)
        unc = M.dirichlet_uncertainties(alpha_of(df))
        for key, label, color, ls in [("vacuity", "Evidential u", BLUE, "-"),
                                      ("max_prob_unc", "1 − max p (no evidence)", ORANGE, "--")]:
            cov, risk, _ = M.risk_coverage(unc[key], correct)
            keep = cov >= 0.05                                       # skip the noisy first 5%
            ax.plot(cov[keep], risk[keep], color=color, linestyle=ls, linewidth=2.5, label=label)
        ax.axhline(1 - correct.mean(), color=MUTED, linewidth=1, linestyle=":")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Fraction of predictions kept")
    axes[0].set_ylabel("Error rate of kept predictions")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig_risk_coverage.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RUNS_DIR))
    args = ap.parse_args()
    runs = main_runs(load_runs(args.runs))
    fig_u_vs_p(runs)
    fig_ood_hist(runs)
    fig_risk_coverage(runs)
    print("slide figures ->", FIGURES_DIR)


if __name__ == "__main__":
    main()
