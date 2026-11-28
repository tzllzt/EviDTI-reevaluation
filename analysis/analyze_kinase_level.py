"""Tie-aware within-compound reliance and novelty detection at the kinase level.

Usage:  python analysis/analyze_kinase_level.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
HANDOVER = ROOT
RUNS = HANDOVER / "outputs" / "runs"
SPLITS = HANDOVER / "splits"
DAVIS = HANDOVER / "data" / "davis" / "davis_total_cid_unid.csv"
OUT = ROOT / "analysis" / "derived_tables"
OUT.mkdir(parents=True, exist_ok=True)

# Scores whose within-group spread is below TIE_EPS are treated as tied.  The
# protein-free model's predictions vary by at most 3e-4 within a compound,
# which is floating-point noise, not target discrimination; without this the
# AUROC of an all-tied set is decided by the last digit.
TIE_EPS = 1e-3
MIN_CMPD = 10    # minimum compounds behind a per-kinase mean
RNG = np.random.default_rng(0)


def load(tag, part):
    p = RUNS / tag / f"preds_{part}.csv"
    return pd.read_csv(p) if p.exists() else None


def per_compound_auroc(df):
    """AUROC over a compound's kinases; an all-but-tied set scores 0.5."""
    vals = []
    for _, g in df.groupby("cid"):
        y = g["label"].values
        if not (0 < y.sum() < len(y)):
            continue
        s = g["prob"].values
        vals.append(0.5 if np.ptp(s) < TIE_EPS else roc_auc_score(y, s))
    return np.array(vals)


def matched_novelty(test, seen):
    vals = []
    for cid, g in test.groupby("cid"):
        h = seen[seen["cid"] == cid]
        if len(g) < 20 or len(h) < 20:
            continue
        y = np.r_[np.zeros(len(h)), np.ones(len(g))]
        s = np.r_[h["u"].values, g["u"].values]
        vals.append(0.5 if np.ptp(s) < TIE_EPS else roc_auc_score(y, s))
    return np.array(vals)


# ------------------------------------------------------------------ (1) ladder
print("=== Ladder, tie-aware (clustered cold-target, fold 0) ===")
VARIANTS = [("noprot_prottrans_cold_target_f0_s1", "protein branch removed"),
            ("prottrans_cold_target_f0_s1",        "full model"),
            ("no3d_prottrans_cold_target_f0_s1",   "drug 3D removed"),
            ("no2d_prottrans_cold_target_f0_s1",   "drug 2D removed"),
            ("paper_prottrans_cold_target_f0_s1",  "full model, 150 epochs")]
rows = []
for tag, label in VARIANTS:
    test, seen = load(tag, "test"), load(tag, "test_id")
    pc = per_compound_auroc(test)
    nm = matched_novelty(test, seen)
    rows.append(dict(variant=label,
                     auroc=round(roc_auc_score(test["label"], test["prob"]), 4),
                     per_cmpd_median=round(float(np.median(pc)), 4),
                     per_cmpd_frac_gt=round(float((pc > 0.5).mean()), 3),
                     novelty_matched=round(float(nm.mean()), 4),
                     novelty_matched_sd=round(float(nm.std(ddof=1)), 4)))
lad = pd.DataFrame(rows)
print(lad.to_string(index=False))
lad.to_csv(OUT / "mechanism_ladder_tieaware.csv", index=False)


# -------------------------------------------- (2,3) kinase-level novelty
davis = pd.read_csv(DAVIS)
davis = davis[davis["smiles"].astype(str).str.len() < 300].reset_index(drop=True)
seq_codes, _ = pd.factorize(davis["seq"].astype(str))
clu = pd.read_csv(SPLITS / "seq_clusters.csv").set_index("seq_index")["cluster"]
uid_cluster = (pd.DataFrame({"uid": davis["uid"], "cl": clu.reindex(seq_codes).values})
               .drop_duplicates("uid").set_index("uid")["cl"])


def kinase_level(split, enc):
    per_fold, pooled_rows = [], []
    for k in range(len(json.load(open(SPLITS / f"{split}.json"))["folds"])):
        test, seen = load(f"{enc}_{split}_f{k}_s1", "test"), load(f"{enc}_{split}_f{k}_s1", "test_id")
        if test is None or seen is None:
            continue
        pool = pd.concat([test.assign(unseen=1), seen.assign(unseen=0)], ignore_index=True)
        # remove compound composition exactly: centre vacuity within compound
        pool["u_c"] = pool["u"] - pool.groupby("cid")["u"].transform("mean")
        agg = (pool.groupby("uid")
                   .agg(u_c=("u_c", "mean"), n=("u_c", "size"), unseen=("unseen", "max"))
                   .query("n >= @MIN_CMPD"))
        if agg["unseen"].nunique() < 2:
            continue
        per_fold.append(dict(fold=k, n_kinase=len(agg),
                             n_unseen=int(agg["unseen"].sum()),
                             auroc=roc_auc_score(agg["unseen"], agg["u_c"])))
        pooled_rows.append(agg.assign(fold=k))
    pf = pd.DataFrame(per_fold)
    allk = pd.concat(pooled_rows).reset_index()
    point = roc_auc_score(allk["unseen"], allk["u_c"])

    def boot(unit, n_boot=2000):
        """Resample whole groups; index arrays only, no per-draw DataFrame work."""
        y = allk["unseen"].to_numpy()
        s = allk["u_c"].to_numpy()
        groups = [g.to_numpy() for _, g in allk.groupby(unit, sort=False).indices.items()] \
            if False else [np.asarray(v) for v in allk.groupby(unit, sort=False).indices.values()]
        vals = []
        for _ in range(n_boot):
            pick = RNG.integers(0, len(groups), len(groups))
            idx = np.concatenate([groups[i] for i in pick])
            yy = y[idx]
            if 0 < yy.sum() < len(yy):
                vals.append(roc_auc_score(yy, s[idx]))
        return np.percentile(vals, [2.5, 97.5])

    allk["cl"] = allk["uid"].map(uid_cluster).astype(str)
    lo_k, hi_k = boot("uid")
    lo_c, hi_c = boot("cl")
    return dict(split=split, encoder=enc,
                folds=len(pf), kinases=len(allk),
                auroc_perfold_mean=round(pf["auroc"].mean(), 4),
                auroc_pooled=round(point, 4),
                ci_kinase=f"[{lo_k:.3f}, {hi_k:.3f}]",
                ci_cluster=f"[{lo_c:.3f}, {hi_c:.3f}]")


print("\n=== Kinase-level novelty detection (unit = kinase, compound effects removed) ===")
res = [kinase_level(s, e) for s in ("cold_target", "cold_target_random")
       for e in ("prottrans", "esm2")]
kl = pd.DataFrame(res)
print(kl.to_string(index=False))
kl.to_csv(OUT / "kinase_level_novelty.csv", index=False)
print(f"\nwrote tables to {OUT}")
