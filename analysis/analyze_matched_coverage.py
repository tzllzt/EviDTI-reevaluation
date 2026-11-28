"""Kinase-level novelty detection with matched compound coverage and a
probability-based control.

Usage:  python analysis/analyze_matched_coverage.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import sys
ROOT = Path(__file__).resolve().parents[1]
HANDOVER = ROOT
sys.path.insert(0, str(HANDOVER / "scripts"))
import metrics_lib as M  # noqa: E402

RUNS, SPLITS = HANDOVER / "outputs" / "runs", HANDOVER / "splits"
DAVIS = HANDOVER / "data" / "davis" / "davis_total_cid_unid.csv"
OUT = ROOT / "analysis" / "derived_tables"
RNG = np.random.default_rng(0)
REPS, MIN_CMPD = 30, 10


def load(tag, part):
    p = RUNS / tag / f"preds_{part}.csv"
    return pd.read_csv(p) if p.exists() else None


def nfolds(split):
    return len(json.load(open(SPLITS / f"{split}.json"))["folds"])


def score_col(df, kind):
    return df["u"] if kind == "u" else 1 - np.maximum(df["prob"], 1 - df["prob"])


# ------------------------------------------------------------------ (1)
def matched_fold(te, se, kind):
    pool = pd.concat([te.assign(unseen=1), se.assign(unseen=0)], ignore_index=True)
    pool["s"] = score_col(pool, kind)
    pool["s_c"] = pool["s"] - pool.groupby("cid")["s"].transform("mean")
    cnt = pool.groupby("uid")["s_c"].size()
    unseen = pool.groupby("uid")["unseen"].max()
    fam_counts = cnt[(unseen == 0) & (cnt >= MIN_CMPD)].values
    cold = [u for u in cnt.index[(unseen == 1)] if cnt[u] >= MIN_CMPD]
    fam = [u for u in cnt.index[(unseen == 0)] if cnt[u] >= MIN_CMPD]
    if len(fam) < 5 or len(cold) < 5:
        return None
    groups = {u: g["s_c"].values for u, g in pool.groupby("uid")}
    aucs, fam_vals_all, cold_vals_all = [], [], []
    for _ in range(REPS):
        f_vals = np.array([groups[u].mean() for u in fam])
        c_vals = []
        for u in cold:
            n = int(RNG.choice(fam_counts))
            v = groups[u]
            c_vals.append(RNG.choice(v, min(n, len(v)), replace=False).mean())
        c_vals = np.array(c_vals)
        y = np.r_[np.zeros(len(f_vals)), np.ones(len(c_vals))]
        aucs.append(roc_auc_score(y, np.r_[f_vals, c_vals]))
        fam_vals_all.append(f_vals)
        cold_vals_all.append(c_vals)
    return dict(auc=float(np.mean(aucs)), fam=np.concatenate(fam_vals_all),
                cold=np.concatenate(cold_vals_all), n_fam=len(fam), n_cold=len(cold))


print("=== (1) kinase-level novelty, matched scoring coverage ===")
rows, oprows = [], []
for split in ("cold_target", "cold_target_random"):
    for enc in ("prottrans", "esm2"):
        for kind in ("u", "maxp"):
            per_fold = {}
            for k in range(nfolds(split)):
                te, se = load(f"{enc}_{split}_f{k}_s1", "test"), load(f"{enc}_{split}_f{k}_s1", "test_id")
                r = matched_fold(te, se, kind)
                if r:
                    per_fold[k] = r
            aucs = [r["auc"] for r in per_fold.values()]
            rows.append(dict(split=split, encoder=enc, score=kind, folds=len(aucs),
                             auroc_mean=round(float(np.mean(aucs)), 3),
                             auroc_sd=round(float(np.std(aucs, ddof=1)), 3)))
            if kind == "u":                     # leave-one-fold-out operating points
                for target in (0.10, 0.20):
                    tp = fp = nc = nf = 0
                    for k, r in per_fold.items():
                        other = np.concatenate([q["fam"] for kk, q in per_fold.items() if kk != k])
                        thr = np.quantile(other, 1 - target)
                        tp += (r["cold"] > thr).sum(); nc += len(r["cold"])
                        fp += (r["fam"] > thr).sum(); nf += len(r["fam"])
                    oprows.append(dict(split=split, encoder=enc, target_fpr=target,
                                       realised_fpr=round(fp / nf, 3), tpr=round(tp / nc, 3)))
r1 = pd.DataFrame(rows)
print(r1.to_string(index=False))
print("\n--- operating points (threshold from other folds) ---")
op = pd.DataFrame(oprows)
print(op.to_string(index=False))
r1.to_csv(OUT / "kinase_novelty_matched_coverage.csv", index=False)
op.to_csv(OUT / "kinase_novelty_operating_loo.csv", index=False)


# ------------------------------------------------------------------ (2)
print("\n=== (2) paired u vs (1 - max p), resampling the held-out unit ===")
davis = pd.read_csv(DAVIS)
davis = davis[davis["smiles"].astype(str).str.len() < 300].reset_index(drop=True)
seq_codes, _ = pd.factorize(davis["seq"].astype(str))
clu = pd.read_csv(SPLITS / "seq_clusters.csv").set_index("seq_index")["cluster"]
uid_cl = (pd.DataFrame({"uid": davis["uid"], "cl": clu.reindex(seq_codes).values})
          .drop_duplicates("uid").set_index("uid")["cl"])

def stats(d):
    y, p = d["label"].values, d["prob"].values
    wrong = ((p > 0.5).astype(int) != y).astype(int)
    if wrong.min() == wrong.max():
        return np.nan, np.nan
    unc = M.dirichlet_uncertainties(d[["alpha0", "alpha1"]].values)
    c = 1 - wrong
    return (roc_auc_score(wrong, unc["vacuity"]) - roc_auc_score(wrong, unc["max_prob_unc"]),
            M.risk_coverage(unc["vacuity"], c)[2] - M.risk_coverage(unc["max_prob_unc"], c)[2])

rows = []
for split in ("random", "cold_target_random", "cold_target", "cold_drug"):
    for enc in ("prottrans", "esm2"):
        d = pd.concat([load(f"{enc}_{split}_f{k}_s1", "test") for k in range(nfolds(split))],
                      ignore_index=True)
        unit = (d["cid"].astype(str) if split == "cold_drug"
                else d["uid"].map(uid_cl).astype(str) if split != "random"
                else pd.Series(np.arange(len(d)).astype(str)))
        idx = {g: np.asarray(v) for g, v in d.groupby(unit.values, sort=False).indices.items()}
        keys = list(idx)
        base = stats(d)
        da, dr = [], []
        for _ in range(300 if split == "random" else 500):
            pick = RNG.integers(0, len(keys), len(keys))
            sub = d.iloc[np.concatenate([idx[keys[i]] for i in pick])]
            a, r = stats(sub)
            if not np.isnan(a):
                da.append(a); dr.append(r)
        rows.append(dict(split=split, encoder=enc,
                         d_errdet=round(base[0], 4),
                         d_errdet_ci=f"[{np.percentile(da,2.5):+.4f}, {np.percentile(da,97.5):+.4f}]",
                         d_aurc=round(base[1], 4),
                         d_aurc_ci=f"[{np.percentile(dr,2.5):+.4f}, {np.percentile(dr,97.5):+.4f}]"))
r2 = pd.DataFrame(rows)
print(r2.to_string(index=False))
r2.to_csv(OUT / "u_vs_maxp_paired_intervals.csv", index=False)
print("\nwrote tables to", OUT)
