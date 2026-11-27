"""What does EviDTI rely on? Three analyses on the seed-1 runs.

1. Lookup baselines: score each test pair by its drug's (or protein's) positive rate in the
   training fold. No model, no features. Unseen drugs/proteins get the overall training rate.
2. Similarity gradient: inside the target splits, AUROC of test pairs binned by the identity of
   each test kinase to its closest training kinase (pooled over the 5 folds).
3. Permutation test summary (from step 4): test AUROC after shuffling protein or drug inputs.
   Davis is a complete matrix, so a protein shuffle in a cold split keeps the same set of
   predictions and only reassigns them within each drug; read it as "AUROC from drug identity".

CPU only.  Usage:
    python scripts/step7_baselines.py
Writes table_lookup_baselines.csv (per fold), table_lookup_baselines_summary.csv,
table_identity_gradient.csv, table_permutation.csv.
"""
import glob
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import DAVIS_CSV, ENCODERS, RUNS_DIR, SPLITS, SPLITS_DIR, TABLES_DIR
from step1_make_splits import load_rows

IDENTITY_BINS = [0, 0.4, 0.5, 0.7, 1.01]
IDENTITY_LABELS = ["<40%", "40-50%", "50-70%", ">=70%"]


def auroc(y, score):
    return roc_auc_score(y, score) if np.std(score) > 0 else 0.5


def preds(enc, split, fold):
    return pd.read_csv(RUNS_DIR / f"{enc}_{split}_f{fold}_s1" / "preds_test.csv")


def lookup_baselines(df, y):
    rows = []
    for split in SPLITS:
        for k, f in enumerate(json.load(open(SPLITS_DIR / f"{split}.json"))["folds"]):
            tr, te = np.asarray(f["train"]), np.asarray(f["test"])
            train, test = df.iloc[tr], df.iloc[te]
            overall = y[tr].mean()
            drug = test["cid"].map(train.groupby("cid")["label"].mean()).fillna(overall).values
            prot = test["seq"].map(train.groupby("seq")["label"].mean()).fillna(overall).values
            ev = preds("prottrans", split, k).set_index("idx").loc[te]
            rows.append(dict(split=split, fold=k, drug_only=auroc(y[te], drug),
                             protein_only=auroc(y[te], prot), drug_plus_protein=auroc(y[te], drug + prot),
                             evidti_prottrans=auroc(ev["label"], ev["prob"])))
    return pd.DataFrame(rows)


def identity_gradient(df):
    codes = pd.factorize(df["seq"].astype(str))[0]
    ident = np.load(SPLITS_DIR / "seq_identity.npy")
    rows = []
    for split in ["cold_target_random", "cold_target"]:
        folds = json.load(open(SPLITS_DIR / f"{split}.json"))["folds"]
        for enc in ENCODERS:
            parts = []
            for k, f in enumerate(folds):
                train_seqs = np.unique(codes[f["train"]])
                p = preds(enc, split, k)
                parts.append(p.assign(near=ident[np.ix_(codes[p["idx"].values], train_seqs)].max(axis=1)))
            a = pd.concat(parts)
            a["bin"] = pd.cut(a["near"], IDENTITY_BINS, labels=IDENTITY_LABELS, right=False)
            for b, g in a.groupby("bin", observed=True):
                rows.append(dict(split=split, encoder=enc, identity_bin=b, n_pairs=len(g),
                                 n_kinases=g["uid"].nunique(), auroc=auroc(g["label"], g["prob"]),
                                 mean_u=g["u"].mean()))
    return pd.DataFrame(rows)


def permutation_summary():
    rows = []
    for f in sorted(glob.glob(str(RUNS_DIR / "*" / "perm_test.json"))):
        r = json.load(open(f))
        meta = json.load(open(RUNS_DIR / r["tag"] / "metrics.json"))
        rows.append(dict(split=meta["split"], encoder=meta["encoder"], auroc_original=r["auroc_orig"],
                         auroc_protein_shuffled=np.mean(r["auroc_shuffle_protein"]),
                         sd_protein_shuffled=np.std(r["auroc_shuffle_protein"]),
                         auroc_drug_shuffled=np.mean(r["auroc_shuffle_drug"]),
                         sd_drug_shuffled=np.std(r["auroc_shuffle_drug"]), repeats=len(r["auroc_shuffle_drug"])))
    return pd.DataFrame(rows)


def main():
    df, _ = load_rows(DAVIS_CSV)
    y = df["label"].values
    per_fold = lookup_baselines(df, y)
    per_fold.round(4).to_csv(TABLES_DIR / "table_lookup_baselines.csv", index=False)
    summary = per_fold.groupby("split").mean(numeric_only=True).drop(columns="fold").loc[SPLITS]
    summary.round(4).to_csv(TABLES_DIR / "table_lookup_baselines_summary.csv")
    grad = identity_gradient(df)
    grad.round(4).to_csv(TABLES_DIR / "table_identity_gradient.csv", index=False)
    perm = permutation_summary()
    if len(perm):
        perm.round(4).to_csv(TABLES_DIR / "table_permutation.csv", index=False)
        print(perm.round(3).to_string(index=False))
    print(summary.round(3).to_string())
    print(grad.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
