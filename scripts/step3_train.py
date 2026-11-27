"""Train/evaluate EviDTI on Davis under a given split, with ProtTrans or ESM-2 protein features.

Run from the root of the official EviDTI repo (it imports davis_model, davis_solver, function).

Differences from the official main_davis.py (all deliberate, see DECISIONS.md):
  * splits are read from a JSON file (random / cold-drug / cold-target, several folds);
  * seeds are actually set (the official script never seeds torch);
  * val/test loaders are NOT shuffled and every prediction is saved with its dataset index,
    so two models evaluated on the same split can be compared sample-by-sample;
  * the Dirichlet parameters (alpha) are saved, not just the predicted label.
"""
import argparse
import json
import os
import random
import shutil
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, auc, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader

from davis_configs import get_cfg_defaults
from davis_model import LightAttention
from davis_solver import Solver
from function import davis_graph_data

DATA_DIR = "dataset/davis"
FEATURES = {
    # encoder -> (PyG cache root, per-row protein feature file, residue embedding dim)
    "prottrans": ("dataset/davis", f"{DATA_DIR}/davis_t_feature.npy", 1024),
    "esm2": ("dataset/davis_esm2", f"{DATA_DIR}/davis_t_feature_esm2.npy", 1280),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", choices=list(FEATURES), default="prottrans")
    p.add_argument("--split_file", required=True, help="JSON produced by make_splits.py")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--out_root", default="runs_v2")
    p.add_argument("--tag", default=None)
    p.add_argument("--ablate", choices=["none", "protein", "drug2d", "drug3d"], default="none",
                   help="train without one input branch (its features are zeroed before fusion)")
    return p.parse_args()


class ZeroSlice:
    """Forward pre-hook that zeroes columns [start, stop) of the layer input. A module-level class
    (not a closure) so that the official Solver can pickle the whole model into checkpoint.pth."""

    def __init__(self, start, stop):
        self.start, self.stop = start, stop

    def __call__(self, _module, inputs):
        x = inputs[0].clone()
        x[:, self.start:self.stop] = 0
        return (x,)


def ablate_branch(model, branch):
    """Zero one branch of the fused vector cat(protein, drug 2D, drug 3D) before the first
    classifier layer, so that branch never reaches the prediction (modality ablation)."""
    sizes = [model.linear[0].out_features, model.d_fc2[0].out_features, model.abg_bn2.num_features]
    i = ["protein", "drug2d", "drug3d"].index(branch)
    assert sum(sizes) == model.fc1.in_features
    model.fc1.register_forward_pre_hook(ZeroSlice(sum(sizes[:i]), sum(sizes[:i + 1])))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dump_predictions(solver, loader, indices, path):
    """Run the model on `loader` (unshuffled) and save one row per sample."""
    solver.model.eval()
    with torch.no_grad():
        t_id, d_id, p, _, _, _, ev, _ = solver.predict_val(loader)
    alphas = np.array([np.ravel(e) for e in ev]) + 1.0          # evidence + 1
    labels = np.array(p)[:, 1].astype(int)
    strength = alphas.sum(axis=1)
    df = pd.DataFrame({
        "idx": np.asarray(indices),
        "uid": list(t_id),
        "cid": list(d_id),
        "label": labels,
        "alpha0": alphas[:, 0],
        "alpha1": alphas[:, 1],
        "prob": alphas[:, 1] / strength,
        "u": 2.0 / strength,                                      # vacuity K/S, as in the paper
    })
    df.to_csv(path, index=False)
    return df


def summarise(df):
    y, prob = df["label"].values, df["prob"].values
    pred = (prob > 0.5).astype(int)
    prec, rec, _ = precision_recall_curve(y, prob)
    return {
        "n": int(len(y)), "pos_rate": float(y.mean()),
        "accuracy": accuracy_score(y, pred), "recall": recall_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0), "mcc": matthews_corrcoef(y, pred),
        "f1": f1_score(y, pred), "auroc": roc_auc_score(y, prob), "aupr": auc(rec, prec),
    }


def main():
    args = parse_args()
    split = json.load(open(args.split_file))
    fold = split["folds"][args.fold]
    tag = args.tag or f"{args.encoder}_{split['name']}_f{args.fold}_s{args.seed}"
    out_dir = os.path.join(args.out_root, tag)
    if os.path.exists(os.path.join(out_dir, "metrics.json")):
        print(f"[skip] {tag} already finished")
        return
    os.makedirs(out_dir, exist_ok=True)
    set_seed(args.seed)

    root, t_path, dim = FEATURES[args.encoder]
    cfg = get_cfg_defaults()
    cfg.PROTEIN_LA.INPUT_DIM = dim
    cfg.DRUG.D_DNN_INPUT_DIM = 2 * dim     # LightAttention concatenates attention-sum and max pooling
    cfg.SOLVER.MAX_EPOCH = args.epochs
    cfg.SOLVER.LR = args.lr
    cfg.SOLVER.BATCH_SIZE = args.batch_size
    cfg.SOLVER.SEED = args.seed

    dataset = davis_graph_data(root, t_1D_path=t_path,
                               d_2D_path=f"{DATA_DIR}/davis_d_2D_features.npy",
                               d_3D_path=f"{DATA_DIR}/davis_d_3d_feature.npy",
                               label_file=f"{DATA_DIR}/davis_total_cid_unid.csv",
                               metadata_path=f"{DATA_DIR}/davis_total_cid_unid.csv")
    assert len(dataset) == split["n_samples"], "split was built for a different dataset size"

    def loader(idx, train):
        return DataLoader(dataset[torch.tensor(idx, dtype=torch.long)],
                          batch_size=args.batch_size, shuffle=train, drop_last=train,
                          num_workers=args.num_workers)

    train_loader = loader(fold["train"], True)
    val_loader = loader(fold["val"], False)
    test_loader = loader(fold["test"], False)
    print(f"{tag}: protein dim {dim}, train/val/test = "
          f"{len(fold['train'])}/{len(fold['val'])}/{len(fold['test'])}")

    model = LightAttention(cfg)
    if args.ablate != "none":
        ablate_branch(model, args.ablate)
    solver = Solver(model, cfg, device=torch.device("cuda"))
    default_dir = solver.writer.log_dir                        # official Solver makes its own run dir
    solver.writer.close()
    shutil.rmtree(default_dir, ignore_errors=True)
    solver.writer = SummaryWriter(log_dir=out_dir)              # checkpoints now go to out_dir

    start = time.time()
    solver.train(train_loader, val_loader, eval_data=None)
    train_seconds = time.time() - start

    try:
        solver.model = torch.load(os.path.join(out_dir, "checkpoint.pth"), weights_only=False)
    except TypeError:                                          # torch < 1.13 has no weights_only
        solver.model = torch.load(os.path.join(out_dir, "checkpoint.pth"))
    dump_predictions(solver, val_loader, fold["val"], os.path.join(out_dir, "preds_val.csv"))
    test_df = dump_predictions(solver, test_loader, fold["test"], os.path.join(out_dir, "preds_test.csv"))
    if fold.get("test_id"):        # held-out pairs of seen drugs/targets (cold splits only)
        dump_predictions(solver, loader(fold["test_id"], False), fold["test_id"],
                         os.path.join(out_dir, "preds_test_id.csv"))

    metrics = summarise(test_df)
    metrics.update(vars(args), tag=tag, split=split["name"], train_seconds=train_seconds)
    json.dump(metrics, open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)
    print(json.dumps({k: metrics[k] for k in ("accuracy", "recall", "precision", "mcc",
                                              "f1", "auroc", "aupr")}, indent=2))


if __name__ == "__main__":
    main()
