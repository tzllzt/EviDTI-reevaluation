"""Within-compound discrimination and novelty detection, cluster-robust encoder
comparison, Brier scores and risk-coverage areas under two aggregations.

Usage:  python analysis/analyze_within_compound.py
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
sys.path.insert(0, str(HANDOVER / "scripts"))
import metrics_lib as M  # noqa: E402

RUNS = HANDOVER / "outputs" / "runs"
TABLES = HANDOVER / "outputs" / "tables"
SPLITS = HANDOVER / "splits"
DAVIS = HANDOVER / "data" / "davis" / "davis_total_cid_unid.csv"
OUT = ROOT / "analysis" / "derived_tables"
OUT.mkdir(parents=True, exist_ok=True)

COLD = ["cold_target_random", "cold_target", "cold_drug"]
ENCODERS = ["prottrans", "esm2"]
RNG = np.random.default_rng(0)


def load(tag, part):
    p = RUNS / tag / f"preds_{part}.csv"
    return pd.read_csv(p) if p.exists() else None


def n_folds(split):
    return len(json.load(open(SPLITS / f"{split}.json"))["folds"])


def safe_auc(y, s):
    y = np.asarray(y)
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


# ================================================================= A, B, C
def within_compound():
    rows_a, rows_b = [], []
    for split in COLD:
        for enc in ENCODERS:
            for k in range(n_folds(split)):
                tag = f"{enc}_{split}_f{k}_s1"
                test, seen = load(tag, "test"), load(tag, "test_id")
                if test is None or seen is None:
                    continue

                # ---- A: does the model order kinases within one compound?
                for cid, g in test.groupby("cid"):
                    a = safe_auc(g["label"].values, g["prob"].values)
                    if not np.isnan(a):
                        rows_a.append(dict(split=split, encoder=enc, fold=k,
                                           cid=cid, n=len(g), auroc=a))

                # ---- B/C: novelty, matched on compound
                for cid, g in test.groupby("cid"):
                    h = seen[seen["cid"] == cid]
                    if len(g) < 20 or len(h) < 20:
                        continue
                    y = np.r_[np.zeros(len(h)), np.ones(len(g))]
                    u = np.r_[h["u"].values, g["u"].values]
                    pc = np.r_[1 - np.maximum(h["prob"], 1 - h["prob"]),
                               1 - np.maximum(g["prob"], 1 - g["prob"])]
                    rows_b.append(dict(split=split, encoder=enc, fold=k, cid=cid,
                                       n_cold=len(g), n_seen=len(h),
                                       novelty_u=roc_auc_score(y, u),
                                       novelty_maxp=roc_auc_score(y, pc)))

    a = pd.DataFrame(rows_a)
    b = pd.DataFrame(rows_b)
    a.to_csv(OUT / "within_compound_auroc_per_drug.csv", index=False)
    b.to_csv(OUT / "within_compound_novelty_per_drug.csv", index=False)

    print("\n=== A. within-compound discrimination on held-out kinases ===")
    sa = (a.groupby(["split", "encoder"])["auroc"]
            .agg(n_drug_folds="size", median="median",
                 q25=lambda s: s.quantile(.25), q75=lambda s: s.quantile(.75),
                 frac_above_half=lambda s: (s > 0.5).mean())
            .round(3))
    print(sa.to_string())

    print("\n=== B/C. within-compound novelty detection (matched on compound) ===")
    sb = (b.groupby(["split", "encoder"])[["novelty_u", "novelty_maxp"]]
            .agg(["size", "mean", "std"]).round(3))
    print(sb.to_string())
    sa.to_csv(OUT / "within_compound_auroc_summary.csv")
    sb.to_csv(OUT / "within_compound_novelty_summary.csv")
    return a, b


# ================================================================= C pooled
def pooled_novelty_controls():
    """Novelty AUROC for vacuity and for 1 - max p, pooled as in Table 5."""
    rows = []
    for split in COLD:
        for enc in ENCODERS:
            for k in range(n_folds(split)):
                tag = f"{enc}_{split}_f{k}_s1"
                test, seen = load(tag, "test"), load(tag, "test_id")
                if test is None or seen is None:
                    continue
                y = np.r_[np.zeros(len(seen)), np.ones(len(test))]
                u = np.r_[seen["u"].values, test["u"].values]
                pc = np.r_[1 - np.maximum(seen["prob"], 1 - seen["prob"]),
                           1 - np.maximum(test["prob"], 1 - test["prob"])]
                rows.append(dict(split=split, encoder=enc, fold=k,
                                 novelty_u=roc_auc_score(y, u),
                                 novelty_maxp=roc_auc_score(y, pc)))
    t = pd.DataFrame(rows)
    s = t.groupby(["split", "encoder"])[["novelty_u", "novelty_maxp"]].agg(["mean", "std"]).round(3)
    print("\n=== C. pooled novelty detection: vacuity vs probability control ===")
    print(s.to_string())
    s.to_csv(OUT / "novelty_with_probability_control.csv")
    return t


# ================================================================= D
def cluster_robust_delta(n_boot=2000):
    """ESM-2 minus ProtTrans dAUROC, resampling the held-out grouping unit."""
    davis = pd.read_csv(DAVIS)
    davis = davis[davis["smiles"].astype(str).str.len() < 300].reset_index(drop=True)
    seq_codes, _ = pd.factorize(davis["seq"].astype(str))
    clusters = pd.read_csv(SPLITS / "seq_clusters.csv").set_index("seq_index")["cluster"]
    uid_cluster = (pd.DataFrame({"uid": davis["uid"], "cl": clusters.reindex(seq_codes).values})
                   .drop_duplicates("uid").set_index("uid")["cl"])

    print("\n=== D. cluster-robust bootstrap, ESM-2 - ProtTrans ===")
    rows = []
    for split in ["cold_target", "cold_target_random", "cold_drug"]:
        parts = []
        for k in range(n_folds(split)):
            a = load(f"prottrans_{split}_f{k}_s1", "test")
            b = load(f"esm2_{split}_f{k}_s1", "test")
            if a is None or b is None:
                continue
            m = a.merge(b, on="idx", suffixes=("_a", "_b"))
            assert (m["label_a"] == m["label_b"]).all()
            parts.append(m)
        if not parts:
            continue
        m = pd.concat(parts, ignore_index=True)
        unit = (m["cid_a"].astype(str) if split == "cold_drug"
                else m["uid_a"].map(uid_cluster).astype(str))
        y, pa, pb = m["label_a"].values, m["prob_a"].values, m["prob_b"].values
        point = roc_auc_score(y, pb) - roc_auc_score(y, pa)

        groups = {g: idx.values for g, idx in m.groupby(unit).groups.items()}
        keys = list(groups)
        vals = []
        for _ in range(n_boot):
            pick = RNG.choice(len(keys), len(keys), replace=True)
            idx = np.concatenate([groups[keys[i]] for i in pick])
            yy = y[idx]
            if not (0 < yy.sum() < len(yy)):
                continue
            vals.append(roc_auc_score(yy, pb[idx]) - roc_auc_score(yy, pa[idx]))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        unit_name = "compound" if split == "cold_drug" else "kinase cluster"
        rows.append(dict(split=split, unit=unit_name, n_units=len(keys),
                         dAUROC=round(point, 4), lo=round(lo, 4), hi=round(hi, 4)))
        print(f"  {split:20s} unit={unit_name:14s} n={len(keys):4d}  "
              f"dAUROC {point:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    pd.DataFrame(rows).to_csv(OUT / "cluster_robust_delta_auroc.csv", index=False)


# ================================================================= E, F
def brier_and_aurc():
    ts = pd.read_csv(TABLES / "table_temperature_scaling.csv")
    ts["brier_reduction"] = (1 - ts["brier_after"] / ts["brier_before"]).round(4)
    print("\n=== E. Brier score, before and after temperature scaling ===")
    print(ts[["split", "encoder", "brier_before", "brier_after", "brier_reduction"]]
          .round(4).to_string(index=False))
    ts.to_csv(OUT / "temperature_with_brier.csv", index=False)

    print("\n=== F. AURC under both aggregations (ProtTrans) ===")
    rows = []
    for split in ["random", "cold_target_random", "cold_target", "cold_drug"]:
        for enc in ENCODERS:
            per_fold_u, per_fold_p, pooled = [], [], []
            for k in range(n_folds(split)):
                d = load(f"{enc}_{split}_f{k}_s1", "test")
                if d is None:
                    continue
                pooled.append(d)
                y, p = d["label"].values, d["prob"].values
                c = (p > 0.5).astype(int) == y
                unc = M.dirichlet_uncertainties(d[["alpha0", "alpha1"]].values)
                per_fold_u.append(M.risk_coverage(unc["vacuity"], c)[2])
                per_fold_p.append(M.risk_coverage(unc["max_prob_unc"], c)[2])
            d = pd.concat(pooled, ignore_index=True)
            y, p = d["label"].values, d["prob"].values
            c = (p > 0.5).astype(int) == y
            unc = M.dirichlet_uncertainties(d[["alpha0", "alpha1"]].values)
            rows.append(dict(split=split, encoder=enc,
                             aurc_u_meanfold=round(float(np.mean(per_fold_u)), 4),
                             aurc_p_meanfold=round(float(np.mean(per_fold_p)), 4),
                             aurc_u_pooled=round(M.risk_coverage(unc["vacuity"], c)[2], 4),
                             aurc_p_pooled=round(M.risk_coverage(unc["max_prob_unc"], c)[2], 4)))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "aurc_both_aggregations.csv", index=False)


if __name__ == "__main__":
    within_compound()
    pooled_novelty_controls()
    cluster_robust_delta()
    brier_and_aurc()
    print(f"\nwrote derived tables to {OUT}")
