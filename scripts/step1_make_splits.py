"""Build the evaluation splits as JSON files of dataset indices (CPU only, run once).

Splits (each with several folds; indices refer to rows kept by the official loader,
i.e. rows of davis_total_cid_unid.csv whose SMILES has < 300 characters):

  random              80/10/10 pair-level split. Fold 0 reproduces the official one (seed 3).
  cold_drug           5-fold grouped by drug: every test drug is absent from training.
  cold_target_random  5-fold grouped by protein sequence (the usual "unseen target" split).
  cold_target         5-fold grouped by sequence-identity cluster: no test protein shares
                      >= --identity identity with any training protein (single linkage).

Cold splits also carry a `test_id` set: 10% of the training-side pairs, held out, so the same
model can be scored on seen vs unseen drugs/targets (performance drop and OOD detection).
Validation sets are drawn the same way as the test set (by group), so model selection
sees the same kind of shift it is evaluated on.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from config import DAVIS_CSV, SPLITS_DIR

K_FOLDS = 5


def load_rows(csv):
    df = pd.read_csv(csv)
    keep = df["smiles"].astype(str).str.len() < 300           # same filter as utils.davis_proprocess
    return df[keep].reset_index(drop=True), int((~keep).sum())


def random_split(n, seeds):
    folds = []
    for seed in seeds:
        np.random.seed(seed)                                  # identical to official main_davis.py
        perm = np.random.permutation(n)
        a, b = int(0.8 * n), int(0.9 * n)
        folds.append({"train": perm[:a], "val": perm[a:b], "test": perm[b:], "seed": seed})
    return folds


def grouped_split(groups, seed=42, val_frac=0.125, id_frac=0.10):
    """GroupKFold over shuffled group labels; val = random groups from the training side."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    relabel = dict(zip(uniq, rng.permutation(len(uniq))))
    g = np.array([relabel[x] for x in groups])
    folds = []
    for k, (train_side, test) in enumerate(GroupKFold(K_FOLDS).split(g, groups=g)):
        side_groups = np.unique(g[train_side])
        val_groups = rng.choice(side_groups, max(1, int(round(val_frac * len(side_groups)))),
                                replace=False)
        is_val = np.isin(g[train_side], val_groups)
        val, rest = train_side[is_val], train_side[~is_val]
        test_id = rng.choice(rest, int(round(id_frac * len(rest))), replace=False)
        train = np.setdiff1d(rest, test_id)
        folds.append({"train": train, "val": val, "test": test, "test_id": test_id})
    return folds


_SEQS = None


def _init_worker(seqs):
    global _SEQS
    _SEQS = seqs


def _identity_row(i):
    from Bio import Align
    from Bio.Align import substitution_matrices
    aligner = Align.PairwiseAligner(mode="local", open_gap_score=-10, extend_gap_score=-1,
                                    substitution_matrix=substitution_matrices.load("BLOSUM62"))
    row = []
    for j in range(i + 1, len(_SEQS)):
        matches = aligner.align(_SEQS[i], _SEQS[j])[0].counts().identities
        row.append(matches / min(len(_SEQS[i]), len(_SEQS[j])))
    return i, row


def identity_matrix(seqs):
    """Pairwise identity = identical aligned residues / length of the shorter sequence
    (Smith-Waterman local alignment, BLOSUM62, gap open 10 / extend 1)."""
    from multiprocessing import Pool
    n = len(seqs)
    ident = np.eye(n)
    with Pool(initializer=_init_worker, initargs=(seqs,)) as pool:
        for done, (i, row) in enumerate(pool.imap_unordered(_identity_row, range(n)), 1):
            ident[i, i + 1:] = row
            ident[i + 1:, i] = row
            if done % 50 == 0:
                print(f"  aligned {done}/{n} sequences")
    return ident


def single_linkage_clusters(ident, threshold):
    """Connected components of the graph 'identity >= threshold'."""
    n = len(ident)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in zip(*np.where(np.triu(ident >= threshold, 1))):
        parent[find(i)] = find(j)
    return np.array([find(i) for i in range(n)])


def nearest_train_identity(ident, seq_ids, fold):
    """For each test protein, its highest identity to any training protein (leakage check)."""
    tr = np.unique(seq_ids[fold["train"]])
    te = np.unique(seq_ids[fold["test"]])
    return ident[np.ix_(te, tr)].max(axis=1)


def to_json(folds):
    return [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in f.items()} for f in folds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DAVIS_CSV))
    ap.add_argument("--out", default=str(SPLITS_DIR))
    ap.add_argument("--identity", type=float, default=0.5)
    ap.add_argument("--random_seeds", default="3,11,22")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df, dropped = load_rows(args.csv)
    n = len(df)
    print(f"{n} pairs kept ({dropped} dropped for SMILES >= 300), {df['cid'].nunique()} drugs, "
          f"{df['seq'].nunique()} unique sequences, positive rate {df['label'].mean():.3f}")

    seq_codes, seq_list = pd.factorize(df["seq"].astype(str))
    splits = {
        "random": random_split(n, [int(s) for s in args.random_seeds.split(",")]),
        "cold_drug": grouped_split(df["cid"].values),
        "cold_target_random": grouped_split(seq_codes),
    }

    ident_path = os.path.join(args.out, "seq_identity.npy")
    if os.path.exists(ident_path):
        ident = np.load(ident_path)
    else:
        print(f"aligning {len(seq_list)} sequences pairwise ...")
        ident = identity_matrix(list(seq_list))
        np.save(ident_path, ident)
    clusters = single_linkage_clusters(ident, args.identity)
    sizes = pd.Series(clusters).value_counts()
    print(f"identity >= {args.identity:.0%}: {len(sizes)} clusters, largest {sizes.iloc[0]} "
          f"sequences ({sizes.iloc[0] / len(seq_list):.0%}), singletons {(sizes == 1).sum()}")
    splits["cold_target"] = grouped_split(clusters[seq_codes])

    report = []
    for name, folds in splits.items():
        for k, f in enumerate(folds):
            assert not set(f["train"]) & set(f["test"]), name
            row = {"split": name, "fold": k, **{p: len(f[p]) for p in ("train", "val", "test", "test_id") if p in f},
                   "test_pos_rate": float(df["label"].values[f["test"]].mean())}
            if name != "random":
                nn = nearest_train_identity(ident, seq_codes, f)
                row["test_targets_with_>=90%_identity_in_train"] = float((nn >= 0.9).mean())
                row["median_nearest_train_identity"] = float(np.median(nn)) if len(nn) else None
            report.append(row)
        json.dump({"name": name, "n_samples": n, "folds": to_json(folds)},
                  open(os.path.join(args.out, f"{name}.json"), "w"))
    rep = pd.DataFrame(report)
    rep.to_csv(os.path.join(args.out, "split_report.csv"), index=False)
    pd.DataFrame({"seq_index": range(len(seq_list)), "cluster": clusters}) \
        .to_csv(os.path.join(args.out, "seq_clusters.csv"), index=False)
    print(rep.to_string(index=False))


if __name__ == "__main__":
    main()
