"""Kinase-level operating points, the identity gradient within compounds and
candidate-ranking precision.

Usage:  python analysis/analyze_operating_points.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
HANDOVER = ROOT
RUNS = HANDOVER / "outputs" / "runs"
SPLITS = HANDOVER / "splits"
DAVIS = HANDOVER / "data" / "davis" / "davis_total_cid_unid.csv"
OUT = ROOT / "analysis" / "derived_tables"
MIN_CMPD = 10


def load(tag, part):
    p = RUNS / tag / f"preds_{part}.csv"
    return pd.read_csv(p) if p.exists() else None


def nfolds(split):
    return len(json.load(open(SPLITS / f"{split}.json"))["folds"])


# ---------------------------------------------------------------- (a)
print("=== (a) kinase-level novelty: sensitivity at fixed false-alarm rate ===")
rows = []
for split in ("cold_target", "cold_target_random"):
    for enc in ("prottrans", "esm2"):
        parts = []
        for k in range(nfolds(split)):
            te, se = load(f"{enc}_{split}_f{k}_s1", "test"), load(f"{enc}_{split}_f{k}_s1", "test_id")
            if te is None or se is None:
                continue
            pool = pd.concat([te.assign(unseen=1), se.assign(unseen=0)], ignore_index=True)
            pool["u_c"] = pool["u"] - pool.groupby("cid")["u"].transform("mean")
            agg = (pool.groupby("uid")
                   .agg(u_c=("u_c", "mean"), n=("u_c", "size"), unseen=("unseen", "max"))
                   .query("n >= @MIN_CMPD"))
            parts.append(agg)
        a = pd.concat(parts)
        fpr, tpr, _ = roc_curve(a["unseen"], a["u_c"])
        row = dict(split=split, encoder=enc, auroc=round(roc_auc_score(a["unseen"], a["u_c"]), 3))
        for target in (0.05, 0.10, 0.20):
            row[f"tpr@fpr{int(target*100)}"] = round(float(np.interp(target, fpr, tpr)), 3)
        rows.append(row)
t = pd.DataFrame(rows)
print(t.to_string(index=False))
t.to_csv(OUT / "kinase_novelty_operating_points.csv", index=False)


# ---------------------------------------------------------------- (b)
print("\n=== (b) identity gradient, computed within compound ===")
davis = pd.read_csv(DAVIS)
davis = davis[davis["smiles"].astype(str).str.len() < 300].reset_index(drop=True)
seq_codes, _ = pd.factorize(davis["seq"].astype(str))
ident = np.load(SPLITS / "seq_identity.npy")
uid_of_code = davis.assign(code=seq_codes).drop_duplicates("code").set_index("code")["uid"]

split = "cold_target_random"
folds = json.load(open(SPLITS / f"{split}.json"))["folds"]
rows = []
for enc in ("prottrans", "esm2"):
    per_bin = {b: [] for b in ("<40%", "40-50%", "50-70%", ">=70%")}
    for k, f in enumerate(folds):
        te = load(f"{enc}_{split}_f{k}_s1", "test")
        if te is None:
            continue
        tr_codes = np.unique(seq_codes[f["train"]])
        te_codes = np.unique(seq_codes[f["test"]])
        near = ident[np.ix_(te_codes, tr_codes)].max(axis=1)
        uid_bin = {}
        for c, v in zip(te_codes, near):
            b = "<40%" if v < .40 else "40-50%" if v < .50 else "50-70%" if v < .70 else ">=70%"
            uid_bin[uid_of_code[c]] = b
        te = te.assign(bin=te["uid"].map(uid_bin))
        for b, gb in te.groupby("bin"):
            for _, g in gb.groupby("cid"):          # hold compound fixed
                y = g["label"].values
                if 0 < y.sum() < len(y) and len(g) >= 5:
                    per_bin[b].append(roc_auc_score(y, g["prob"].values))
    for b, v in per_bin.items():
        rows.append(dict(encoder=enc, identity_bin=b, n_compound_bin=len(v),
                         median_auroc=round(float(np.median(v)), 4),
                         mean_auroc=round(float(np.mean(v)), 4)))
g = pd.DataFrame(rows)
print(g.to_string(index=False))
g.to_csv(OUT / "identity_gradient_within_compound.csv", index=False)


# ---------------------------------------------------------------- (c)
print("\n=== (c) ensemble error detection vs the mean of its members ===")
rows = []
for split in ("random", "cold_target_random", "cold_target", "cold_drug"):
    members = []
    for s in range(1, 6):
        d = load(f"prottrans_{split}_f0_s{s}", "test")
        if d is not None:
            members.append(d.sort_values("idx").reset_index(drop=True))
    if len(members) < 5:
        continue
    y = members[0]["label"].values
    P = np.column_stack([m["prob"].values for m in members])
    per_member = []
    for m in members:
        c = (m["prob"].values > 0.5).astype(int) == y
        per_member.append(roc_auc_score(1 - c.astype(int), m["u"].values))
    pbar = P.mean(1)
    c_ens = (pbar > 0.5).astype(int) == y
    conf = 1 - np.maximum(pbar, 1 - pbar)
    rows.append(dict(split=split,
                     errdet_member_mean=round(float(np.mean(per_member)), 4),
                     errdet_member_sd=round(float(np.std(per_member, ddof=1)), 4),
                     errdet_ensemble_1maxp=round(roc_auc_score(1 - c_ens.astype(int), conf), 4),
                     errdet_ensemble_sd=round(roc_auc_score(1 - c_ens.astype(int), P.std(1)), 4)))
e = pd.DataFrame(rows)
print(e.to_string(index=False))
e.to_csv(OUT / "ensemble_vs_member_mean.csv", index=False)
print(f"\nwrote tables to {OUT}")
