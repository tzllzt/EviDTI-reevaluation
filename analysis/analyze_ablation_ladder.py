"""Target reliance and novelty detection across the branch-ablation runs and the
150-epoch run (fold 0 of the clustered cold-target design).

Usage:  python analysis/analyze_ablation_ladder.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "runs"
OUT = ROOT / "analysis" / "derived_tables"
OUT.mkdir(parents=True, exist_ok=True)

VARIANTS = [
    ("noprot_prottrans_cold_target_f0_s1", "protein branch removed"),
    ("full",                               "full model"),
    ("no3d_prottrans_cold_target_f0_s1",   "drug 3D removed"),
    ("no2d_prottrans_cold_target_f0_s1",   "drug 2D removed"),
    ("paper_prottrans_cold_target_f0_s1",  "full model, 150 epochs"),
]
FULL = "prottrans_cold_target_f0_s1"


def load(tag, part):
    p = RUNS / tag / f"preds_{part}.csv"
    return pd.read_csv(p) if p.exists() else None


def per_compound_auroc(test):
    vals = []
    for _, g in test.groupby("cid"):
        y = g["label"].values
        if 0 < y.sum() < len(y):
            vals.append(roc_auc_score(y, g["prob"].values))
    return np.array(vals)


def matched_novelty(test, seen, col):
    vals = []
    for cid, g in test.groupby("cid"):
        h = seen[seen["cid"] == cid]
        if len(g) < 20 or len(h) < 20:
            continue
        y = np.r_[np.zeros(len(h)), np.ones(len(g))]
        if col == "u":
            s = np.r_[h["u"].values, g["u"].values]
        else:
            s = np.r_[1 - np.maximum(h["prob"], 1 - h["prob"]),
                      1 - np.maximum(g["prob"], 1 - g["prob"])]
        vals.append(roc_auc_score(y, s))
    return np.array(vals)


rows = []
for tag, label in VARIANTS:
    tag = FULL if tag == "full" else tag
    test, seen = load(tag, "test"), load(tag, "test_id")
    if test is None or seen is None:
        print("missing:", tag)
        continue
    y, p = test["label"].values, test["prob"].values
    pc = per_compound_auroc(test)
    yy = np.r_[np.zeros(len(seen)), np.ones(len(test))]
    nov_pool = roc_auc_score(yy, np.r_[seen["u"].values, test["u"].values])
    nov_m = matched_novelty(test, seen, "u")
    correct = (p > 0.5).astype(int) == y
    rows.append(dict(
        variant=label,
        auroc=round(roc_auc_score(y, p), 4),
        per_compound_median=round(float(np.median(pc)), 4),
        per_compound_frac_gt_half=round(float((pc > 0.5).mean()), 3),
        novelty_pooled=round(nov_pool, 4),
        novelty_matched=round(float(nov_m.mean()), 4),
        novelty_matched_sd=round(float(nov_m.std(ddof=1)), 4),
        errdet_u=round(roc_auc_score(1 - correct.astype(int), test["u"].values), 4),
    ))

t = pd.DataFrame(rows)
print(t.to_string(index=False))
t.to_csv(OUT / "mechanism_ladder.csv", index=False)
print(f"\nwrote {OUT / 'mechanism_ladder.csv'}")
