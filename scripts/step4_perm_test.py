"""Does a trained EviDTI model use the protein (or the drug)? Permutation test at inference time.

For every test pair, the protein input (residue features + sequence length) is replaced by that of
another protein (a fixed derangement of the proteins), keeping the drug and the label; and
separately the drug input is replaced by another drug's, keeping the protein. If test AUROC barely
moves when proteins are shuffled, the model is not using protein information.

Run from the root of the official EviDTI repo, after step3_train.py has produced runs_v2/<tag>/:
    python step4_perm_test.py --tags prottrans_cold_target_f0_s1 esm2_random_f0_s1 --repeats 3
Writes runs_v2/<tag>/perm_test.json.
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from davis_configs import get_cfg_defaults
from davis_model import LightAttention
from davis_solver import Solver
from function import davis_graph_data
from step3_train import DATA_DIR, FEATURES, dump_predictions, set_seed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "scripts"))
from step1_make_splits import load_rows  # noqa: E402


def derangement(n, rng):
    while True:
        p = rng.permutation(n)
        if n < 2 or not np.any(p == np.arange(n)):
            return p


def mixed(dataset, drug_src, prot_src, label_src):
    """Data object with the drug of `drug_src`, protein of `prot_src`, label/ids of `label_src`."""
    d = copy.copy(dataset[int(drug_src)])
    p = dataset[int(prot_src)]
    lab = dataset[int(label_src)]
    d.t_1D_feature = p.t_1D_feature
    meta = dict(lab.metadata)
    meta["length"] = p.metadata["length"]
    d.metadata = meta
    d.l = lab.l
    return d


def score(solver, items, idx, path):
    loader = DataLoader(items, batch_size=32, shuffle=False, num_workers=0)
    df = dump_predictions(solver, loader, idx, path)
    return float(roc_auc_score(df["label"], df["prob"])), float(df["u"].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--runs", default="runs_v2")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    rows, _ = load_rows(f"{DATA_DIR}/davis_total_cid_unid.csv")
    seq_code = pd.factorize(rows["seq"].astype(str))[0]
    drug_code = pd.factorize(rows["cid"])[0]
    first_of_seq = pd.Series(np.arange(len(rows))).groupby(seq_code).first().values
    first_of_drug = pd.Series(np.arange(len(rows))).groupby(drug_code).first().values

    datasets = {}
    for tag in args.tags:
        out_dir = os.path.join(args.runs, tag)
        out_json = os.path.join(out_dir, "perm_test.json")
        if os.path.exists(out_json):
            print(f"[skip] {tag}")
            continue
        meta = json.load(open(os.path.join(out_dir, "metrics.json")))
        enc = meta["encoder"]
        fold = json.load(open(meta["split_file"]))["folds"][meta["fold"]]
        te = np.asarray(fold["test"])
        if enc not in datasets:
            root, t_path, _ = FEATURES[enc]
            datasets[enc] = davis_graph_data(root, t_1D_path=t_path,
                                             d_2D_path=f"{DATA_DIR}/davis_d_2D_features.npy",
                                             d_3D_path=f"{DATA_DIR}/davis_d_3d_feature.npy",
                                             label_file=f"{DATA_DIR}/davis_total_cid_unid.csv",
                                             metadata_path=f"{DATA_DIR}/davis_total_cid_unid.csv")
        ds = datasets[enc]
        assert len(ds) == len(rows)

        cfg = get_cfg_defaults()
        dim = FEATURES[enc][2]
        cfg.PROTEIN_LA.INPUT_DIM, cfg.DRUG.D_DNN_INPUT_DIM = dim, 2 * dim
        solver = Solver(LightAttention(cfg), cfg, device=torch.device("cuda"))
        solver.writer.close()
        solver.model = torch.load(os.path.join(out_dir, "checkpoint.pth"), weights_only=False)
        solver.model.eval()

        res = {"tag": tag, "n": int(len(te))}
        res["auroc_orig"], res["u_orig"] = score(solver, [ds[int(i)] for i in te], te,
                                                 os.path.join(out_dir, "perm_orig.csv"))
        for kind, codes, first in [("protein", seq_code, first_of_seq), ("drug", drug_code, first_of_drug)]:
            aucs, us = [], []
            uniq = np.unique(codes[te])
            for r in range(args.repeats):
                set_seed(100 + r)
                perm = dict(zip(uniq, uniq[derangement(len(uniq), np.random.default_rng(100 + r))]))
                items = []
                for i in te:
                    src = first[perm[codes[i]]]
                    items.append(mixed(ds, src, i, i) if kind == "drug" else mixed(ds, i, src, i))
                a, u = score(solver, items, te, os.path.join(out_dir, f"perm_{kind}_{r}.csv"))
                aucs.append(a)
                us.append(u)
            res[f"auroc_shuffle_{kind}"], res[f"u_shuffle_{kind}"] = aucs, us
            res[f"n_unique_{kind}"] = int(len(uniq))
        json.dump(res, open(out_json, "w"), indent=2)
        print(json.dumps(res))


if __name__ == "__main__":
    main()
