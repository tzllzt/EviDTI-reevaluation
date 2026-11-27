"""Main tables and figures from the seed-1 runs (outputs/runs/<tag>/{metrics.json, preds_*.csv}).

CPU only.  Usage:
    python scripts/step5_analyze.py
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import metrics_lib as M
from config import FIGURES_DIR, RUNS_DIR, TABLES_DIR

ENCODERS = {"prottrans": ("ProtTrans (baseline)", "#003d7c"),
            "esm2": ("ESM-2 650M (ours)", "#ef7c00")}
SPLITS = {"random": "Random", "cold_drug": "Cold-drug",
          "cold_target_random": "Cold-target\n(random targets)",
          "cold_target": "Cold-target\n(clustered)"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


# ---------------------------------------------------------------- loading
def load_runs(root):
    runs = []
    for mpath in sorted(glob.glob(os.path.join(root, "*", "metrics.json"))):
        d = os.path.dirname(mpath)
        meta = json.load(open(mpath))
        run = {"encoder": meta["encoder"], "split": meta["split"], "fold": meta["fold"],
               "seed": meta["seed"], "tag": meta["tag"]}
        for part in ("test", "val", "test_id"):
            p = os.path.join(d, f"preds_{part}.csv")
            if os.path.exists(p):
                run[part] = pd.read_csv(p)
        runs.append(run)
    return runs


def is_main_run(r):
    """Default-named runs only; prefixed tags (paper_, noprot_, ...) are special experiments."""
    return r["tag"] == f"{r['encoder']}_{r['split']}_f{r['fold']}_s{r['seed']}"


def alpha_of(df):
    return df[["alpha0", "alpha1"]].values


def run_metrics(df):
    y, prob, a = df["label"].values, df["prob"].values, alpha_of(df)
    correct = ((prob > 0.5).astype(int) == y)
    unc = M.dirichlet_uncertainties(a)
    out = M.classification_metrics(y, prob)
    out.update(ece=M.ece(y, prob), brier=M.brier(y, prob))
    _, _, aurc = M.risk_coverage(unc["vacuity"], correct)
    out.update(aurc_vacuity=aurc, aurc_oracle=M.oracle_aurc(correct))
    for k in ("vacuity", "epistemic", "aleatoric", "total", "max_prob_unc"):
        out[f"errdet_{k}"] = M.error_detection_auroc(unc[k], correct)
    return out


# ---------------------------------------------------------------- tables
def table_main(runs):
    rows = [dict(encoder=r["encoder"], split=r["split"], fold=r["fold"], seed=r["seed"],
                 **run_metrics(r["test"])) for r in runs]
    per_run = pd.DataFrame(rows)
    per_run.to_csv(os.path.join(TABLES_DIR, "per_run_metrics.csv"), index=False)
    cols = [c for c in per_run.columns if c not in ("encoder", "split", "fold", "seed")]
    g = per_run.groupby(["split", "encoder"])[cols]
    summary = g.mean().round(4).add_suffix("_mean").join(g.std().round(4).add_suffix("_std"))
    summary.insert(0, "n_runs", g.size())
    summary.to_csv(os.path.join(TABLES_DIR, "table_main.csv"))
    return per_run


def pooled_pairs(runs, split):
    """Concatenate test predictions of both encoders over matched (fold, seed), aligned by idx."""
    by = {(r["encoder"], r["fold"], r["seed"]): r["test"] for r in runs if r["split"] == split}
    parts = []
    for (enc, fold, seed), df in by.items():
        if enc != "prottrans" or ("esm2", fold, seed) not in by:
            continue
        m = df.merge(by[("esm2", fold, seed)], on="idx", suffixes=("_a", "_b"))
        assert (m["label_a"] == m["label_b"]).all()
        parts.append(m.assign(fold=fold, seed=seed))
    return pd.concat(parts) if parts else None


def table_paired(runs):
    rows = []
    for split in SPLITS:
        m = pooled_pairs(runs, split)
        if m is None:
            continue
        y, pa, pb = m["label_a"].values, m["prob_a"].values, m["prob_b"].values
        d_auc = M.paired_bootstrap_diff(y, pa, pb, roc_auc_score)
        d_ap = M.paired_bootstrap_diff(y, pa, pb, average_precision_score)
        b, c, p = M.mcnemar_exact(y, (pa > 0.5).astype(int), (pb > 0.5).astype(int))
        fold_d = [roc_auc_score(g["label_a"], g["prob_b"]) - roc_auc_score(g["label_a"], g["prob_a"])
                  for _, g in m.groupby(["fold", "seed"])]
        rows.append(dict(split=split, n_pairs=len(m), n_folds=len(fold_d),
                         dAUROC=d_auc[0], dAUROC_lo=d_auc[1], dAUROC_hi=d_auc[2],
                         dAP=d_ap[0], dAP_lo=d_ap[1], dAP_hi=d_ap[2],
                         folds_esm2_better=int(np.sum(np.array(fold_d) > 0)),
                         mcnemar_b_base_right_only=b, mcnemar_c_esm2_right_only=c, mcnemar_p=p))
    t = pd.DataFrame(rows)
    t.round(4).to_csv(os.path.join(TABLES_DIR, "table_paired_esm2_vs_prottrans.csv"), index=False)
    return t


def table_ood(runs):
    rows = []
    for r in runs:
        if "test_id" not in r:
            continue
        u_in = M.dirichlet_uncertainties(alpha_of(r["test_id"]))
        u_out = M.dirichlet_uncertainties(alpha_of(r["test"]))
        row = dict(encoder=r["encoder"], split=r["split"], fold=r["fold"], seed=r["seed"],
                   auroc_in=roc_auc_score(r["test_id"]["label"], r["test_id"]["prob"]),
                   auroc_out=roc_auc_score(r["test"]["label"], r["test"]["prob"]))
        for k in ("vacuity", "epistemic", "max_prob_unc"):
            row[f"ood_auroc_{k}"] = M.ood_auroc(u_in[k], u_out[k])
        rows.append(row)
    t = pd.DataFrame(rows)
    if len(t):
        t.round(4).to_csv(os.path.join(TABLES_DIR, "table_ood.csv"), index=False)
    return t


def table_ranking(runs, ks=(10, 25, 50, 100, 200)):
    rows = []
    for r in runs:
        df = r["test"]
        y = df["label"].values
        for name, s in M.ranking_scores(alpha_of(df)).items():
            pk = M.precision_at_k(y, s, ks)
            rows.append(dict(encoder=r["encoder"], split=r["split"], fold=r["fold"], seed=r["seed"],
                             score=name, **{f"p@{k}": v for k, v in pk.items()},
                             per_target_p_at_5=M.mean_precision_at_k_per_group(
                                 y, s, df["uid"].astype(str).values, 5)))
    t = pd.DataFrame(rows)
    t.groupby(["split", "encoder", "score"]).mean(numeric_only=True).drop(columns=["fold", "seed"]) \
        .round(4).to_csv(os.path.join(TABLES_DIR, "table_ranking.csv"))
    return t


# ---------------------------------------------------------------- figures
def present(runs, key):
    seen = {r[key] for r in runs}
    ref = SPLITS if key == "split" else ENCODERS
    return [k for k in ref if k in seen]


def fig_performance(per_run, metric="auroc", label="AUROC"):
    splits, encs = present_df(per_run, "split"), present_df(per_run, "encoder")
    x = np.arange(len(splits))
    w = 0.8 / len(encs)
    fig, ax = plt.subplots(figsize=(1.9 * len(splits) + 2, 4))
    for j, enc in enumerate(encs):
        name, color = ENCODERS[enc]
        means, stds = [], []
        for i, s in enumerate(splits):
            v = per_run[(per_run.split == s) & (per_run.encoder == enc)][metric].values
            means.append(v.mean() if len(v) else np.nan)
            stds.append(v.std(ddof=1) if len(v) > 1 else 0)
            xs = x[i] + (j - (len(encs) - 1) / 2) * w
            ax.scatter(np.full(len(v), xs), v, s=12, color=INK, zorder=3, alpha=0.6)
        xs = x + (j - (len(encs) - 1) / 2) * w
        ax.bar(xs, means, w * 0.92, yerr=stds, color=color, label=name, capsize=3,
               error_kw=dict(ecolor=MUTED, lw=1))
        for xi, m in zip(xs, means):
            if not np.isnan(m):
                ax.text(xi, m + 0.012, f"{m:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x, [SPLITS[s] for s in splits])
    ax.set_ylabel(label)
    lo = np.nanmin(per_run[metric]) - 0.08
    ax.set_ylim(max(0.4, lo), 1.0)
    ax.legend(loc="upper right")
    ax.set_title(f"Test {label} by split (bar = mean over folds, dots = folds)", loc="left", fontsize=11)
    fig.savefig(os.path.join(FIGURES_DIR, f"fig_performance_{metric}.png"))
    plt.close(fig)


def present_df(df, key):
    ref = SPLITS if key == "split" else ENCODERS
    return [k for k in ref if k in set(df[key])]


def pooled(runs, split, enc, part="test"):
    dfs = [r[part] for r in runs if r["split"] == split and r["encoder"] == enc and part in r]
    return pd.concat(dfs) if dfs else None


def fig_reliability(runs):
    splits = present(runs, "split")
    fig, axes = plt.subplots(1, len(splits), figsize=(3.4 * len(splits), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, splits):
        ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1)
        for enc in present(runs, "encoder"):
            df = pooled(runs, s, enc)
            if df is None:
                continue
            rc = M.reliability_curve(df["label"].values, df["prob"].values)
            e = M.ece(df["label"].values, df["prob"].values)
            name, color = ENCODERS[enc]
            ax.plot(rc[:, 0], rc[:, 1], marker="o", ms=4, lw=2, color=color,
                    label=f"{name.split(' ')[0]} (ECE {e:.3f})")
        ax.set_title(SPLITS[s].replace("\n", " "), fontsize=10)
        ax.set_xlabel("Predicted P(interaction)")
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("Observed fraction of interactions")
    fig.savefig(os.path.join(FIGURES_DIR, "fig_reliability.png"))
    plt.close(fig)


def fig_risk_coverage(runs, enc="esm2"):
    if enc not in present(runs, "encoder"):
        enc = present(runs, "encoder")[0]
    splits = present(runs, "split")
    fig, axes = plt.subplots(1, len(splits), figsize=(3.4 * len(splits), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, splits):
        df = pooled(runs, s, enc)
        y, prob = df["label"].values, df["prob"].values
        correct = ((prob > 0.5).astype(int) == y)
        unc = M.dirichlet_uncertainties(alpha_of(df))
        for key, label, color in (("vacuity", "Evidential vacuity u=K/S", "#003d7c"),
                                  ("max_prob_unc", "1 − max probability", "#ef7c00")):
            cov, risk, aurc = M.risk_coverage(unc[key], correct)
            ax.plot(cov, risk, lw=2, color=color, label=f"{label} (AURC {aurc:.3f})")
        ax.axhline(1 - correct.mean(), ls="--", color=MUTED, lw=1, label="No rejection")
        ax.set_title(SPLITS[s].replace("\n", " "), fontsize=10)
        ax.set_xlabel("Coverage (fraction of pairs kept)")
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("Error rate among kept pairs")
    fig.suptitle(f"Selective prediction ({ENCODERS[enc][0]}): reject the most uncertain first",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(os.path.join(FIGURES_DIR, f"fig_risk_coverage_{enc}.png"))
    plt.close(fig)


def fig_uncertainty_by_outcome(runs, enc="esm2"):
    if enc not in present(runs, "encoder"):
        enc = present(runs, "encoder")[0]
    splits = present(runs, "split")
    fig, axes = plt.subplots(1, len(splits), figsize=(3.2 * len(splits), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, splits):
        df = pooled(runs, s, enc)
        pred = (df["prob"].values > 0.5).astype(int)
        y = df["label"].values
        groups = {"TP": (pred == 1) & (y == 1), "FP": (pred == 1) & (y == 0),
                  "FN": (pred == 0) & (y == 1), "TN": (pred == 0) & (y == 0)}
        data = [df["u"].values[m] for m in groups.values()]
        bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.55)
        for patch, k in zip(bp["boxes"], groups):
            patch.set_facecolor("#e34948" if k in ("FP", "FN") else "#cde2fb")
            patch.set_edgecolor(MUTED)
        for med in bp["medians"]:
            med.set_color(INK)
        ax.set_xticks(range(1, 5), [f"{k}\n(n={m.sum()})" for k, m in groups.items()], fontsize=8)
        ax.set_title(SPLITS[s].replace("\n", " "), fontsize=10)
    axes[0].set_ylabel("Evidential uncertainty u")
    fig.suptitle(f"Uncertainty of right vs wrong predictions ({ENCODERS[enc][0]}); red = errors",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(os.path.join(FIGURES_DIR, f"fig_uncertainty_by_outcome_{enc}.png"))
    plt.close(fig)


def fig_ood(runs, enc="esm2"):
    rs = [r for r in runs if "test_id" in r and r["encoder"] == enc]
    if not rs:
        return
    splits = [s for s in SPLITS if any(r["split"] == s for r in rs)]
    fig, axes = plt.subplots(1, len(splits), figsize=(3.6 * len(splits), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, splits):
        din = pooled(rs, s, enc, "test_id")
        dout = pooled(rs, s, enc, "test")
        bins = np.linspace(0, max(din["u"].max(), dout["u"].max()), 30)
        ax.hist(din["u"], bins=bins, density=True, color="#003d7c", alpha=0.75,
                label="Seen drugs/targets")
        ax.hist(dout["u"], bins=bins, density=True, color="#ef7c00", alpha=0.6,
                label="Unseen (cold) pairs")
        a = M.ood_auroc(din["u"].values, dout["u"].values)
        ax.set_title(f"{SPLITS[s].replace(chr(10), ' ')}  (OOD AUROC {a:.2f})", fontsize=10)
        ax.set_xlabel("Evidential uncertainty u")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Density")
    fig.savefig(os.path.join(FIGURES_DIR, f"fig_ood_{enc}.png"))
    plt.close(fig)


def fig_ranking(rank_table, enc="esm2"):
    t = rank_table[rank_table.encoder == enc] if enc in set(rank_table.encoder) else rank_table
    splits = present_df(t, "split")
    kcols = [c for c in t.columns if c.startswith("p@")]
    ks = [int(c[2:]) for c in kcols]
    styles = {"prob": ("Rank by probability (EviDTI)", "#003d7c"),
              "belief": ("Rank by belief = p − u/2", "#1baf7a"),
              "lcb": ("Rank by 10% lower bound (ours)", "#ef7c00")}
    fig, axes = plt.subplots(1, len(splits), figsize=(3.4 * len(splits), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, splits):
        for score, (label, color) in styles.items():
            v = t[(t.split == s) & (t.score == score)][kcols].mean().values
            ax.plot(ks, v, marker="o", ms=4, lw=2, color=color, label=label)
        ax.set_xscale("log")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_title(SPLITS[s].replace("\n", " "), fontsize=10)
        ax.set_xlabel("Top-k pairs sent to the lab")
    axes[0].set_ylabel("Hit rate (precision@k)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.savefig(os.path.join(FIGURES_DIR, f"fig_ranking_{enc}.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RUNS_DIR))
    args = ap.parse_args()
    os.makedirs(TABLES_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    # main tables: one run per (encoder, split, fold) -- extra seeds and paper-setting runs are
    # analysed separately in step6_extra_runs.py
    runs = [r for r in load_runs(args.runs) if r["seed"] == 1 and is_main_run(r)]
    print(f"loaded {len(runs)} runs: " + ", ".join(sorted(r["tag"] for r in runs)))
    if not runs:
        return
    per_run = table_main(runs)
    table_paired(runs)
    table_ood(runs)
    rank = table_ranking(runs)
    for metric, label in (("auroc", "AUROC"), ("aupr", "AUPR"), ("f1", "F1")):
        fig_performance(per_run, metric, label)
    fig_reliability(runs)
    for enc in present(runs, "encoder"):
        fig_risk_coverage(runs, enc)
        fig_uncertainty_by_outcome(runs, enc)
        fig_ood(runs, enc)
        fig_ranking(rank, enc)
    print(f"tables -> {TABLES_DIR}\nfigures -> {FIGURES_DIR}")


if __name__ == "__main__":
    main()
