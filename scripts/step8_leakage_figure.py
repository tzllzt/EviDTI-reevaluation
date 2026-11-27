"""How similar is each test kinase to its closest training kinase? Naive vs clustered target split.

    python analysis/leakage_figure.py --csv .../davis_total_cid_unid.csv --splits splits --out results
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DAVIS_CSV, FIGURES_DIR, SPLITS_DIR, TABLES_DIR
from step5_analyze import INK, MUTED  # noqa: F401  (also applies the shared rcParams)


def nearest_identities(ident, seq_codes, split_path):
    vals = []
    for f in json.load(open(split_path))["folds"]:
        tr = np.unique(seq_codes[f["train"]])
        te = np.unique(seq_codes[f["test"]])
        vals.append(ident[np.ix_(te, tr)].max(axis=1))
    return np.concatenate(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DAVIS_CSV))
    ap.add_argument("--splits", default=str(SPLITS_DIR))
    args = ap.parse_args()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    df = pd.read_csv(args.csv)
    df = df[df["smiles"].astype(str).str.len() < 300].reset_index(drop=True)
    seq_codes, _ = pd.factorize(df["seq"].astype(str))
    ident = np.load(os.path.join(args.splits, "seq_identity.npy"))

    curves = {
        "Naive target split (random proteins)": ("cold_target_random", "#003d7c"),
        "Clustered split (ours, <50% identity)": ("cold_target", "#ef7c00"),
    }
    rows = []
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for label, (name, color) in curves.items():
        v = np.sort(nearest_identities(ident, seq_codes, os.path.join(args.splits, f"{name}.json")))
        ax.plot(v * 100, np.arange(1, len(v) + 1) / len(v), lw=2, color=color,
                label=f"{label}: median {np.median(v):.0%}")
        rows.append({"split": name, "n_test_targets": len(v), "median": np.median(v),
                     "frac_ge_50": (v >= 0.5).mean(), "frac_ge_70": (v >= 0.7).mean(),
                     "frac_ge_90": (v >= 0.9).mean()})
    ax.axvline(50, ls="--", color=MUTED, lw=1)
    ax.set_xlabel("Identity of each test kinase to its closest training kinase (%)")
    ax.set_ylabel("Cumulative fraction of test kinases")
    ax.set_xlim(15, 100)
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(os.path.join(FIGURES_DIR, "fig_target_leakage.png"))
    t = pd.DataFrame(rows).round(3)
    t.to_csv(os.path.join(TABLES_DIR, "table_target_leakage.csv"), index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
