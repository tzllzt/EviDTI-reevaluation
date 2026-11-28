"""Publication-quality figures for the JCIM manuscript.

Reads the frozen run outputs in ``outputs`` and the splits in
``splits`` and writes PNG (600 dpi) + SVG figures into ``analysis/figures``.

Design rules (ACS Journal of Chemical Information and Modeling):
  * single column 3.33 in, double column 7.0 in;
  * at most three panels per figure, generous whitespace;
  * sans-serif, 8 pt body text, no chart junk, no panel titles that repeat the caption.

Usage (from the project root):
    python -I analysis/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
HANDOVER = ROOT
sys.path.insert(0, str(HANDOVER / "scripts"))

import metrics_lib as M  # noqa: E402

RUNS = HANDOVER / "outputs" / "runs"
TABLES = HANDOVER / "outputs" / "tables"
SPLITS_DIR = HANDOVER / "splits"
DAVIS_CSV = HANDOVER / "data" / "davis" / "davis_total_cid_unid.csv"
OUT = ROOT / "analysis" / "figures"
DERIVED = ROOT / "analysis" / "derived_tables"
OUT.mkdir(parents=True, exist_ok=True)
DERIVED.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------- house style
# One palette for the whole figure set, shared with the schematic in Figure 1.
BLUE, ORANGE = "#2f6b9a", "#d1731a"          # protein arm / drug arm
GREEN, RED = "#2e7d5b", "#b03a2e"            # predicted probability / vacuity
PALE_BLUE, PALE_ORANGE = "#dfe8f1", "#f7e6d4"
GREY, PALE = "#5a5a5a", "#c9d6e3"
INK, LIGHT = "#1a1a1a", "#e3e3e3"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.linewidth": 0.7,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": LIGHT,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.0,
    "legend.borderaxespad": 0.3,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "svg.fonttype": "none",
})

SINGLE, DOUBLE = 3.33, 7.0

SPLIT_LABEL = {
    "random": "Random",
    "cold_target_random": "Conventional\ncold-target",
    "cold_target": "Clustered\ncold-target",
    "cold_drug": "Cold-drug",
}
SPLIT_ORDER = ["random", "cold_target_random", "cold_target", "cold_drug"]
ENC_LABEL = {"prottrans": "ProtTrans", "esm2": "ESM-2 650M"}
ENC_COLOR = {"prottrans": BLUE, "esm2": ORANGE}


def panel(ax, letter, header=None, dx=-0.17, dy=1.13):
    """Bold panel letter plus the small grey uppercase header used in Figure 1."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            va="top", ha="left")
    if header:
        ax.text(dx + 0.085, dy - 0.012, header, transform=ax.transAxes, fontsize=6.3,
                fontweight="bold", color=GREY, va="top", ha="left")


def chip(ax, x, y, text, color=GREY, fc="#f7f7f7", fs=6.4, ha="left", va="top"):
    """Rounded annotation box, matching the boxes in the Figure 1 schematic."""
    ax.text(x, y, text, transform=ax.transAxes, fontsize=fs, ha=ha, va=va, color=INK,
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.34", facecolor=fc, edgecolor=color,
                      linewidth=0.6))


def save(fig, name):
    # The PDF/PS backends require fontTools, which this machine's application-control
    # policy blocks; 600-dpi PNG meets the ACS line-art requirement and SVG keeps vectors.
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("wrote", (OUT / f"{name}.png").name)


# ----------------------------------------------------------------- data access
def load_runs():
    runs = []
    for mpath in sorted(RUNS.glob("*/metrics.json")):
        meta = json.load(open(mpath))
        if meta["tag"] != f"{meta['encoder']}_{meta['split']}_f{meta['fold']}_s{meta['seed']}":
            continue
        if meta["seed"] != 1:
            continue
        run = {k: meta[k] for k in ("encoder", "split", "fold", "seed", "tag")}
        for part in ("test", "test_id", "val"):
            p = mpath.parent / f"preds_{part}.csv"
            if p.exists():
                run[part] = pd.read_csv(p)
        runs.append(run)
    return runs


def pooled(runs, split, enc, part="test"):
    dfs = [r[part] for r in runs if r["split"] == split and r["encoder"] == enc and part in r]
    return pd.concat(dfs, ignore_index=True) if dfs else None


def alpha_of(df):
    return df[["alpha0", "alpha1"]].values


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def temperature_scale(p, T):
    return 1 / (1 + np.exp(-_logit(p) / T))


def fit_temperature(prob, y):
    def nll(T):
        q = np.clip(temperature_scale(prob, T), 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    return float(minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded").x)


# ================================================================= Figure 1
def figure1_overview():
    """Overview of the audit framework. Coordinates are inches on a 7.0 x 4.35 canvas.

    Colour has one meaning each: grey = training kinases, orange = held-out kinases,
    blue = the model, green = class probability, red = evidential vacuity.
    """
    width, height = 7.0, 4.35
    train, test = "#b9bfc6", ORANGE
    with plt.rc_context({"mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"}):
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.axis("off")

        def rect(x, y, w, h, ec=INK, fc="#ffffff", lw=0.8, ls="-", r=0.06, z=2):
            ax.add_patch(FancyBboxPatch((x, y), w, h,
                                        boxstyle=f"round,pad=0,rounding_size={r}",
                                        linewidth=lw, edgecolor=ec, facecolor=fc,
                                        linestyle=ls, zorder=z))

        def text(x, y, s, size=7.0, weight="normal", color=INK, ha="center", va="center"):
            ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
                    zorder=6, linespacing=1.3)

        def box(x, y, w, h, title, sub=None, **kw):
            rect(x, y, w, h, **kw)
            if sub is None:
                text(x + w / 2, y + h / 2, title, 7.2)
            else:
                lines = sub.count("\n") + 1
                text(x + w / 2, y + h - 0.115, title, 7.2, "bold")
                text(x + w / 2, y + (h - 0.19) / 2 + 0.005, sub, 6.4 if lines > 1 else 6.5,
                     color="#3d3d3d")

        def arrow(p1, p2, color="#555555", lw=1.0):
            ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=8,
                                         linewidth=lw, color=color, zorder=5,
                                         shrinkA=0, shrinkB=0))

        def header(x, y, letter, label):
            text(x, y, letter, 9.5, "bold", ha="left")
            text(x + 0.17, y - 0.004, label, 7.4, "bold", "#3d3d3d", ha="left")

        dashed = dict(ec="#9a9a9a", fc="none", lw=0.7, ls=(0, (3, 2)), r=0.09, z=1)
        top, bottom = 4.02, 1.08

        # ---- a: data and splits ---------------------------------------------
        header(0.06, 4.20, "a", "Similarity-controlled splits")
        rect(0.05, bottom, 2.12, top - bottom, **dashed)
        box(0.17, 3.45, 1.88, 0.46, "Davis kinase panel",
            "68 compounds × 379 kinases", fc="#f3f5f7")

        def families(y0, title, held):
            text(1.11, y0 + 0.64, title, 6.8, "bold")
            offsets = [(-0.12, 0.07), (0.07, 0.11), (-0.02, -0.04), (0.13, -0.08), (-0.14, -0.11)]
            for i, cx in enumerate((0.50, 1.11, 1.72)):
                ax.add_patch(Ellipse((cx, y0 + 0.31), 0.50, 0.42, facecolor="none",
                                     edgecolor="#8c8c8c", linewidth=0.6,
                                     linestyle=(0, (2, 2)), zorder=2))
                for j, (dx, dy) in enumerate(offsets):
                    ax.add_patch(Circle((cx + dx, y0 + 0.31 + dy), 0.038,
                                        facecolor=test if (i, j) in held else train,
                                        edgecolor="none", zorder=4))

        text(1.11, 3.33, "also evaluated: random pairs, cold-drug", 6.4, color="#555555")
        families(2.50, "Conventional cold-target", {(0, 1), (0, 3), (1, 2), (2, 0), (2, 4)})
        families(1.78, "Clustered cold-target (50% identity)", {(1, j) for j in range(5)})
        for x, colour, label in ((0.24, train, "training"), (0.86, test, "held out")):
            ax.add_patch(Circle((x, 1.66), 0.038, facecolor=colour, edgecolor="none", zorder=4))
            text(x + 0.08, 1.66, label, 6.4, ha="left")
        ax.add_patch(Ellipse((1.50, 1.66), 0.17, 0.12, facecolor="none", edgecolor="#8c8c8c",
                             linewidth=0.6, linestyle=(0, (2, 2)), zorder=4))
        text(1.62, 1.66, "cluster", 6.4, ha="left")
        box(0.17, 1.16, 1.88, 0.40, "Paired comparison",
            "same test kinases, both designs", ec="#4a4a4a", fc="#f3f5f7")

        # ---- b: model --------------------------------------------------------
        header(2.40, 4.20, "b", "Evidential model")
        rect(2.39, bottom, 1.92, top - bottom, **dashed)
        blue = dict(ec=BLUE, fc="#ffffff", lw=0.9)
        box(2.47, 3.38, 0.83, 0.53, "Protein", "ProtTrans or\nESM-2", **blue)
        box(3.40, 3.38, 0.83, 0.53, "Compound", "MG-BERT 2D\n3D graph", **blue)
        for x in (2.885, 3.815):
            arrow((x, 3.38), (x, 3.12), BLUE)
        box(2.55, 2.80, 1.60, 0.32, "Fused representation", **blue)
        arrow((3.35, 2.80), (3.35, 2.55), BLUE)
        box(2.55, 2.03, 1.60, 0.52, "Evidential layer", r"Dirichlet ($\alpha_0$, $\alpha_1$)",
            ec=BLUE, fc=PALE_BLUE, lw=1.2)
        arrow((2.93, 2.03), (2.93, 1.74), GREEN)
        arrow((3.77, 2.03), (3.77, 1.74), RED)
        box(2.47, 1.16, 0.83, 0.58, "Probability", "$\\hat{p}$ and control\n$c$ = 1 − max $\\hat{p}_k$",
            ec=GREEN, fc="#eef6f1", lw=1.1)
        box(3.40, 1.16, 0.83, 0.58, "Vacuity", "$u$ = $K$ / $S$", ec=RED, fc="#fbeeec", lw=1.1)

        # ---- c: audit --------------------------------------------------------
        header(4.53, 4.20, "c", "Uncertainty audit")
        rect(4.52, bottom, 2.43, top - bottom, **dashed)
        cards = [
            ("What does vacuity add?", "$u$ against $c$:\nerror detection, risk and coverage"),
            ("Is the target used?", "ranking of held-out kinases\nfor one fixed compound"),
            ("Is a new target noticed?", "held out against seen: pairs,\nwithin compound, whole kinases"),
            ("Can reliability be repaired?", "temperature scaling, ensembles,\nfamiliarity features"),
        ]
        for i, (title, sub) in enumerate(cards):
            y = 3.27 - i * 0.70
            rect(4.62, y, 2.23, 0.62, ec="#4a4a4a", fc="#ffffff", lw=0.8)
            ax.add_patch(Circle((4.80, y + 0.31), 0.095, facecolor="#4a4a4a", edgecolor="none", zorder=4))
            text(4.80, y + 0.31, str(i + 1), 7.0, "bold", "white")
            text(4.98, y + 0.47, title, 7.2, "bold", ha="left")
            text(4.98, y + 0.21, sub, 6.4, color="#3d3d3d", ha="left")
        arrow((2.17, 2.55), (2.39, 2.55))
        arrow((4.31, 2.55), (4.52, 2.55))

        # ---- d: deployment rule ----------------------------------------------
        header(0.06, 0.82, "d", "Recommended report: two separate answers for every prediction")
        box(0.39, 0.08, 2.95, 0.54, "Is this prediction likely to be wrong?",
            "temperature-scaled class probability", ec=GREEN, fc="#eef6f1", lw=1.1)
        box(3.66, 0.08, 2.95, 0.54, "Is this target familiar?",
            "sequence identity to the closest training kinase", ec=ORANGE, fc="#fdf3e8", lw=1.1)
        text(3.50, 0.35, "+", 13, "bold", "#555555")

        for ext in ("png", "svg"):
            fig.savefig(OUT / f"fig1_overview.{ext}")
        plt.close(fig)
    print("wrote fig1_overview.png")


# ================================================================= Figure 2
def figure2_leakage():
    """Homology leakage in the conventional cold-target design."""
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.45))
    fig.subplots_adjust(wspace=0.46)
    ax_a, ax_b, ax_c = axes

    df = pd.read_csv(DAVIS_CSV)
    df = df[df["smiles"].astype(str).str.len() < 300].reset_index(drop=True)
    seq_codes, _ = pd.factorize(df["seq"].astype(str))
    ident = np.load(SPLITS_DIR / "seq_identity.npy")

    def nearest(split_name):
        vals = []
        for f in json.load(open(SPLITS_DIR / f"{split_name}.json"))["folds"]:
            tr = np.unique(seq_codes[f["train"]])
            te = np.unique(seq_codes[f["test"]])
            vals.append(ident[np.ix_(te, tr)].max(axis=1))
        return np.sort(np.concatenate(vals))

    # line style as well as colour, so the panel survives greyscale / colour blindness
    for name, label, color, ls in [("cold_target_random", "Conventional cold-target", BLUE, "-"),
                                   ("cold_target", "Clustered cold-target", ORANGE, (0, (4, 2)))]:
        v = nearest(name)
        short = "Conventional" if "random" in name else "Clustered"
        ax_a.plot(v * 100, np.arange(1, len(v) + 1) / len(v), lw=1.3, color=color, ls=ls)
        xy = (16.5, 0.72) if short == "Clustered" else (63, 0.24)
        label = (f"{short}\nmedian\n{np.median(v):.0%}" if short == "Clustered"
                 else f"{short}\nmedian {np.median(v):.0%}")
        ax_a.text(*xy, label, color=color, fontsize=6.2,
                  ha="left", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax_a.axvline(50, ls=(0, (3, 2)), color=GREY, lw=0.8)
    ax_a.set_xlabel("Identity to nearest\ntraining kinase (%)")
    ax_a.set_ylabel("Cumulative fraction\nof test kinases")
    ax_a.set_xlim(15, 100)
    ax_a.set_ylim(0, 1.02)
    panel(ax_a, "a", "TRAINING RELATIVES", dx=-0.36)

    g = pd.read_csv(TABLES / "table_identity_gradient.csv")
    g = g[g.split == "cold_target_random"]
    bins = ["<40%", "40-50%", "50-70%", ">=70%"]
    xb = np.arange(len(bins))
    for enc, mk, ls in [("prottrans", "o", "-"), ("esm2", "s", (0, (4, 2)))]:
        sub = g[g.encoder == enc].set_index("identity_bin").loc[bins]
        ax_b.plot(xb, sub["auroc"].values, marker=mk, ms=4, lw=1.5, ls=ls,
                  color=ENC_COLOR[enc], label=ENC_LABEL[enc])
        for xi, (a, n) in enumerate(zip(sub["auroc"].values, sub["n_kinases"].values)):
            if enc == "prottrans":
                ax_b.text(xi, 0.8458, f"n={n}", ha="center", va="bottom", fontsize=6.0, color=GREY)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["<40", "40–50", "50–70", "≥70"], fontsize=6.8)
    ax_b.set_xlabel("Identity to nearest\ntraining kinase (%)")
    ax_b.set_ylabel("Test AUROC")
    ax_b.set_ylim(0.845, 0.895)
    ax_b.set_xlim(-0.45, 3.45)
    ax_b.legend(loc="upper left", fontsize=6.3)
    panel(ax_b, "b", "CONVENTIONAL SPLIT", dx=-0.34)

    # ---- (c) same test kinases: what removing close relatives costs
    s = pd.read_csv(DERIVED / "same_kinase_comparison.csv")
    order = ["<40", "40-50", "50-70", ">=70"]
    for j, (enc, mk) in enumerate([("prottrans", "o"), ("esm2", "s")]):
        sub = s[s.encoder == enc].set_index("group").loc[order]
        xs = xb + (j - 0.5) * 0.22
        d = sub["within_compound_delta"].values
        err = np.vstack([d - sub["within_compound_lo"].values, sub["within_compound_hi"].values - d])
        ax_c.errorbar(xs, d, yerr=err, fmt=mk, ms=4, color=ENC_COLOR[enc], ecolor=ENC_COLOR[enc],
                      elinewidth=0.9, capsize=2, label=ENC_LABEL[enc])
    ax_c.axhline(0, ls=(0, (3, 2)), lw=0.8, color=GREY)
    ax_c.set_xticks(xb)
    ax_c.set_xticklabels(["<40", "40–50", "50–70", "≥70"], fontsize=6.8)
    ax_c.set_xlabel("Identity to training under the\nconventional split (%)")
    ax_c.set_ylabel("AUROC lost when relatives\nare removed")
    ax_c.set_xlim(-0.45, 3.45)
    ax_c.legend(loc="upper left", fontsize=6.3)
    panel(ax_c, "c", "SAME TEST KINASES", dx=-0.36)

    save(fig, "fig2_leakage")


# ================================================================= Figure 3
def figure3_generalisation():
    """Discrimination across evaluation designs, against non-learned look-up baselines."""
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.7))
    fig.subplots_adjust(wspace=0.30)
    ax_a, ax_b = axes

    main = pd.read_csv(TABLES / "per_run_metrics.csv")
    x = np.arange(len(SPLIT_ORDER))
    w = 0.34
    for j, enc in enumerate(["prottrans", "esm2"]):
        means, sds = [], []
        for i, s in enumerate(SPLIT_ORDER):
            v = main[(main.split == s) & (main.encoder == enc)]["auroc"].values
            means.append(v.mean())
            sds.append(v.std(ddof=1) if len(v) > 1 else 0.0)
            ax_a.scatter(np.full(len(v), x[i] + (j - 0.5) * w), v, s=5, color=INK,
                         zorder=4, alpha=0.6, linewidths=0)
        ax_a.bar(x + (j - 0.5) * w, means, w * 0.88, yerr=sds, capsize=2,
                 color=ENC_COLOR[enc], label=ENC_LABEL[enc], zorder=3,
                 hatch='' if enc == 'prottrans' else '////', edgecolor='white', linewidth=0,
                 error_kw=dict(ecolor=GREY, lw=0.7))
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([SPLIT_LABEL[s] for s in SPLIT_ORDER])
    ax_a.set_ylabel("Test AUROC")
    ax_a.set_ylim(0.55, 1.0)
    ax_a.legend(loc="upper right", fontsize=7)
    panel(ax_a, "a", "DISCRIMINATION BY DESIGN")

    lb = pd.read_csv(TABLES / "table_lookup_baselines_summary.csv").set_index("split")
    series = [("drug_only", "Drug look-up", PALE),
              ("protein_only", "Protein look-up", "#d6d6d6"),
              ("evidti_prottrans", "EviDTI (ProtTrans)", BLUE)]
    w = 0.26
    for j, (col, label, color) in enumerate(series):
        ax_b.bar(x + (j - 1) * w, lb.loc[SPLIT_ORDER, col].values, w * 0.88,
                 color=color, label=label, zorder=3, edgecolor="none")
    ax_b.axhline(0.5, ls=(0, (3, 2)), lw=0.8, color=GREY)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([SPLIT_LABEL[s] for s in SPLIT_ORDER])
    ax_b.set_ylabel("Test AUROC")
    ax_b.set_ylim(0.45, 1.0)
    ax_b.legend(loc="upper right", fontsize=7)
    panel(ax_b, "b", "AGAINST NON-LEARNED LOOK-UPS")

    save(fig, "fig3_generalisation")


# ================================================================= Figure 4
def figure4_vacuity(runs):
    """Vacuity is a deterministic function of the predicted probability."""
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.7))
    fig.subplots_adjust(wspace=0.30)
    ax_a, ax_b = axes

    rows = []
    for enc in ["prottrans", "esm2"]:
        for s in SPLIT_ORDER:
            d = pooled(runs, s, enc)
            rows.append(dict(split=s, encoder=enc,
                             spearman=spearmanr(d["u"].values,
                                                -np.abs(d["prob"].values - 0.5)).statistic))
    sp = pd.DataFrame(rows)
    sp.round(4).to_csv(DERIVED / "table_spearman_u_vs_p.csv", index=False)

    d = pooled(runs, "cold_target", "prottrans")
    rho = sp[(sp.split == "cold_target") & (sp.encoder == "prottrans")]["spearman"].iloc[0]
    ax_a.scatter(d["prob"], d["u"], s=0.8, alpha=0.10, color=BLUE, linewidths=0, rasterized=True)
    grid = np.linspace(0.001, 0.999, 400)
    ax_a.plot(grid, 2 * np.minimum(grid, 1 - grid), lw=1.1, color=ORANGE, ls=(0, (4, 2)),
              label="$u = 2\\min(p,\\,1-p)$: upper bound\nreached with no counter-evidence")
    ax_a.set_xlabel("Predicted probability of interaction, $p$")
    ax_a.set_ylabel("Evidential vacuity, $u = K/S$")
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1.14)
    ax_a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.legend(loc="lower center", fontsize=6.6, bbox_to_anchor=(0.5, 0.0))
    chip(ax_a, 0.03, 0.97,
         f"Clustered cold-target\nSpearman $\\rho$ = {rho:.3f} with $-|p-0.5|$",
         color=BLUE, fc=PALE_BLUE)
    panel(ax_a, "a", "VACUITY vs PROBABILITY")

    d = pooled(runs, "cold_drug", "prottrans")
    y, prob = d["label"].values, d["prob"].values
    correct = ((prob > 0.5).astype(int) == y)
    unc = M.dirichlet_uncertainties(alpha_of(d))
    for key, label, color, ls in [("vacuity", "Vacuity $u$", BLUE, "-"),
                                  ("max_prob_unc", "$1-\\mathrm{max}_k\\,\\hat p_k$", ORANGE, (0, (4, 2)))]:
        cov, risk, aurc = M.risk_coverage(unc[key], correct)
        keep = cov >= 0.05
        ax_b.plot(cov[keep], risk[keep], lw=1.5, color=color, ls=ls,
                  label=f"{label} (AURC {aurc:.3f})")
    ax_b.axhline(1 - correct.mean(), ls=":", lw=0.9, color=GREY)
    ax_b.text(0.99, 1 - correct.mean() + 0.003, "No rejection", fontsize=6.6, color=GREY,
              ha="right")
    ax_b.set_xlabel("Coverage (fraction of predictions kept)")
    ax_b.set_ylabel("Error rate among kept predictions")
    ax_b.set_xlim(0, 1.02)
    ax_b.legend(loc="upper left", fontsize=7, bbox_to_anchor=(0.0, 0.86), title="reject pairs by",
               title_fontsize=7)
    chip(ax_b, 0.03, 0.97, "Cold-drug", color=BLUE, fc=PALE_BLUE)
    panel(ax_b, "b", "SELECTIVE PREDICTION")

    save(fig, "fig4_vacuity")


# ================================================================= Figure 5
def figure5_novelty(runs):
    """Vacuity distributions and novelty AUROC in the cold designs."""
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.4))
    fig.subplots_adjust(wspace=0.34)

    for ax, (split, title) in zip(axes[:2],
                                  [("cold_drug", "Unseen drugs"),
                                   ("cold_target", "Held-out kinase clusters")]):
        seen = pooled(runs, split, "prottrans", "test_id")
        unseen = pooled(runs, split, "prottrans", "test")
        a = M.ood_auroc(seen["u"].values, unseen["u"].values)
        bins = np.linspace(0, 0.65, 50)
        ax.hist(seen["u"], bins=bins, density=True, color=PALE, label="Seen partner", zorder=2)
        ax.hist(unseen["u"], bins=bins, density=True, histtype="step", lw=1.3, color=ORANGE,
                label="Held out", zorder=3)
        ax.set_xlabel("Evidential vacuity, $u$")
        ax.set_xlim(0, 0.65)
        ax.set_ylim(0, 6.6)
        chip(ax, 0.97, 0.97, f"novelty AUROC {a:.2f}", color=ORANGE,
             fc=PALE_ORANGE, ha="right")
        ax.legend(loc="upper right", fontsize=6.6, bbox_to_anchor=(1.0, 0.84))
    axes[0].set_ylabel("Density")
    panel(axes[0], "a", "COLD-DRUG PAIRS")
    panel(axes[1], "b", "CLUSTERED COLD-TARGET PAIRS")

    ax = axes[2]
    ood = pd.read_csv(TABLES / "table_ood.csv")
    cold = ["cold_drug", "cold_target_random", "cold_target"]
    x = np.arange(len(cold))
    w = 0.34
    for j, enc in enumerate(["prottrans", "esm2"]):
        means, sds = [], []
        for i, s in enumerate(cold):
            v = ood[(ood.split == s) & (ood.encoder == enc)]["ood_auroc_vacuity"].values
            means.append(v.mean())
            sds.append(v.std(ddof=1))
            ax.scatter(np.full(len(v), x[i] + (j - 0.5) * w), v, s=5, color=INK, zorder=4,
                       alpha=0.6, linewidths=0)
        ax.bar(x + (j - 0.5) * w, means, w * 0.88, yerr=sds, capsize=2, color=ENC_COLOR[enc],
               label=ENC_LABEL[enc], zorder=3,
               hatch='' if enc == 'prottrans' else '////', edgecolor='white', linewidth=0,
               error_kw=dict(ecolor=GREY, lw=0.7))
    ax.axhline(0.5, ls=(0, (3, 2)), lw=0.8, color=GREY)
    ax.set_xticks(x)
    ax.set_xticklabels(["Cold-\ndrug", "Conv.\ntarget", "Clustered\ntarget"], fontsize=7)
    ax.set_ylabel("Novelty-detection AUROC")
    ax.set_ylim(0.4, 0.85)
    ax.legend(loc="upper right", fontsize=6.8)
    panel(ax, "c", "ACROSS COLD DESIGNS")

    save(fig, "fig5_novelty")


# ================================================================= Figure 6
def figure6_calibration(runs):
    """Systematic overconfidence, removed by a single-parameter temperature."""
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.7))
    fig.subplots_adjust(wspace=0.32)
    ax_a, ax_b = axes

    ts = pd.read_csv(TABLES / "table_temperature_scaling.csv").set_index(["split", "encoder"])

    raw, scl, labs = [], [], []
    for r in runs:
        if r["split"] != "cold_drug" or r["encoder"] != "prottrans":
            continue
        T = fit_temperature(r["val"]["prob"].values, r["val"]["label"].values)
        raw.append(r["test"]["prob"].values)
        scl.append(temperature_scale(r["test"]["prob"].values, T))
        labs.append(r["test"]["label"].values)
    y, prob, prob_T = np.concatenate(labs), np.concatenate(raw), np.concatenate(scl)
    e_b, e_a = (ts.loc[("cold_drug", "prottrans"), c] for c in ("ece_before", "ece_after"))
    T_mean = ts.loc[("cold_drug", "prottrans"), "T"]

    ax_a.plot([0, 1], [0, 1], ls=(0, (3, 2)), lw=0.8, color=GREY)
    for p, label, color in [(prob, f"Raw evidential output (ECE {e_b:.3f})", BLUE),
                            (prob_T, f"After scaling, $\\bar{{T}}$ = {T_mean:.2f} (ECE {e_a:.3f})",
                             ORANGE)]:
        rc = M.reliability_curve(y, p)
        ax_a.plot(rc[:, 0], rc[:, 1], marker="o", ms=3, lw=1.4, color=color, label=label)
    ax_a.set_xlabel("Predicted probability of interaction")
    ax_a.set_ylabel("Observed fraction interacting")
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    ax_a.legend(loc="upper left", fontsize=6.8)
    chip(ax_a, 0.97, 0.14, "Cold-drug", color=BLUE, fc=PALE_BLUE, ha="right")
    panel(ax_a, "a", "RELIABILITY")

    x = np.arange(len(SPLIT_ORDER))
    w = 0.34
    for j, enc in enumerate(["prottrans", "esm2"]):
        before = [ts.loc[(s, enc), "ece_before"] for s in SPLIT_ORDER]
        after = [ts.loc[(s, enc), "ece_after"] for s in SPLIT_ORDER]
        xs = x + (j - 0.5) * w
        ax_b.bar(xs, before, w * 0.88, color=ENC_COLOR[enc], alpha=0.35, zorder=3,
                 label=f"{ENC_LABEL[enc]}, raw")
        ax_b.bar(xs, after, w * 0.88, color=ENC_COLOR[enc], zorder=4,
                 label=f"{ENC_LABEL[enc]}, scaled")
        for xi, (b, T) in enumerate(zip(before, [ts.loc[(s, enc), "T"] for s in SPLIT_ORDER])):
            if enc == "prottrans":
                ax_b.annotate(f"T={T:.2f}", (xs[xi], b), textcoords="offset points",
                              xytext=(0, 3), ha="center", fontsize=6.2, color=GREY)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([SPLIT_LABEL[s] for s in SPLIT_ORDER])
    ax_b.set_ylabel("Expected calibration error")
    ax_b.set_ylim(0, 0.15)
    ax_b.legend(loc="upper left", fontsize=6.6, ncol=2)
    panel(ax_b, "b", "CALIBRATION ERROR AND FITTED T")

    save(fig, "fig6_calibration")


# ================================================================= TOC graphic
def toc_graphic(runs):
    """ACS TOC/abstract graphic.

    Guidelines (ACS, Feb 2024): no larger than 3.25 x 1.75 in, sans serif at 8 pt
    and never below 6 pt, original artwork, minimal text, and it should not
    reproduce a figure that already appears in the manuscript.  This schematic is
    therefore drawn from scratch rather than reusing Figure 5.
    """
    fig, ax = plt.subplots(figsize=(3.25, 1.75))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(-3, 103)
    ax.set_ylim(-2, 102)
    ax.axis("off")

    cold = [r for r in runs if r["split"] == "cold_target" and r["encoder"] == "prottrans"]
    error_auc = np.mean([
        M.error_detection_auroc(r["test"]["u"], (r["test"]["prob"] > 0.5) == r["test"]["label"])
        for r in cold
    ])
    novelty_auc = np.mean([
        M.ood_auroc(r["test_id"]["u"], r["test"]["u"])
        for r in cold
    ])

    ax.text(50, 88, "Similarity-controlled uncertainty audit", ha="center",
            va="center", fontsize=8, fontweight="bold", color=INK)
    ax.text(50, 77, "EviDTI vacuity, clustered Davis kinases (AUROC)", ha="center",
            va="center", fontsize=7, color=GREY)
    for y, label, auc, color in [
        (55, "Prediction error", error_auc, BLUE),
        (35, "Cold-target status", novelty_auc, ORANGE),
    ]:
        ax.text(0, y, label, va="center", fontsize=7, color=INK)
        ax.barh(y, auc * 49, left=42, height=10, color=color)
        ax.text(43 + auc * 49, y, f"{auc:.2f}", va="center", fontsize=7.5, color=INK)

    chance_position = 42 + 0.5 * 49
    ax.plot([chance_position, chance_position], [22, 65], color=INK,
            linewidth=0.7, linestyle="--")
    ax.text(chance_position, 16, "Chance (0.50)", ha="center", va="center",
            fontsize=6.5, color=GREY)

    # ACS wants the TOC graphic submitted at its final size (3.25 x 1.75 in), so
    # this one is written without the tight bounding box that trims the others.
    fig.savefig(OUT / "toc_graphic.png", dpi=600)
    fig.savefig(OUT / "toc_graphic.svg")
    try:                                   # TIF at 300 dpi is the format ACS asks for
        fig.savefig(OUT / "toc_graphic.tif", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    except Exception as exc:               # Pillow missing -> PNG/SVG still produced
        print("  (no TIF written:", exc, ")")
    plt.close(fig)
    print("wrote toc_graphic.png (3.25 x 1.75 in, untrimmed)")


def main():
    runs = load_runs()
    print(f"loaded {len(runs)} seed-1 main runs")
    figure1_overview()
    figure2_leakage()
    figure3_generalisation()
    figure4_vacuity(runs)
    figure5_novelty(runs)
    figure6_calibration(runs)
    toc_graphic(runs)


if __name__ == "__main__":
    main()
