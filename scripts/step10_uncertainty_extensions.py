"""Our extensions to EviDTI's uncertainty (seed-1 runs).

1. Temperature scaling: one parameter T fitted on the validation fold (drawn like the test fold),
   p' = sigmoid(logit(p) / T). T > 1 means the model was over-confident.
2. Novelty-aware uncertainty. EviDTI's u cannot tell how unfamiliar a drug or protein is, so we
   measure familiarity directly and fuse it with the model's confidence.

  protein familiarity = identity of the protein to its closest training protein (splits/seq_identity.npy)
  drug familiarity    = Tanimoto similarity of the drug to its closest training drug (Morgan r=2, 2048 bits)

  A (parameter-free): risk = 1 - max(p, 1-p) * protein_familiarity * drug_familiarity
  B (learned):        logistic regression on the validation fold, features
                      [1 - max(p, 1-p), u, 1 - protein_fam, 1 - drug_fam], target = prediction is wrong

Evaluated on a "screening pool" per cold fold: unseen test pairs + held-out seen pairs (test_id),
i.e. a mix of familiar and novel candidates, as in a real screen. Seed-1 runs, pooled over folds.

CPU only.  Usage:
    python scripts/step10_uncertainty_extensions.py
Writes table_temperature_scaling.csv, table_novelty_uncertainty.csv and
figures/fig_novelty_risk_coverage.png. (The 5-seed ensemble is in step6_extra_runs.py.)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import LogisticRegression

import metrics_lib as M
from config import DAVIS_CSV, ENCODERS, FIGURES_DIR, RUNS_DIR, SPLITS, SPLITS_DIR, TABLES_DIR
from step1_make_splits import load_rows
from step5_analyze import ENCODERS as ENC_STYLE, MUTED

COLD_SPLITS = ["cold_target_random", "cold_target", "cold_drug"]
SPLIT_TITLE = {"cold_target_random": "New targets (random)", "cold_target": "New kinase families",
               "cold_drug": "New drugs"}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def scaled(p, T):
    return 1 / (1 + np.exp(-logit(p) / T))


def fit_temperature(prob, y):
    def nll(T):
        q = np.clip(scaled(prob, T), 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded").x


def temperature_scaling():
    rows = []
    for split in SPLITS:
        n_folds = len(json.load(open(SPLITS_DIR / f"{split}.json"))["folds"])
        for enc in ENCODERS:
            for k in range(n_folds):
                run = RUNS_DIR / f"{enc}_{split}_f{k}_s1"
                val, test = pd.read_csv(run / "preds_val.csv"), pd.read_csv(run / "preds_test.csv")
                T = fit_temperature(val["prob"].values, val["label"].values)
                y, p = test["label"].values, test["prob"].values
                q = scaled(p, T)
                rows.append(dict(split=split, encoder=enc, fold=k, T=T, ece_before=M.ece(y, p), ece_after=M.ece(y, q),
                                 brier_before=M.brier(y, p), brier_after=M.brier(y, q)))
    per_fold = pd.DataFrame(rows)
    summary = per_fold.groupby(["split", "encoder"]).mean(numeric_only=True).drop(columns="fold")
    summary["ece_reduction"] = 1 - summary["ece_after"] / summary["ece_before"]
    summary = summary.reindex(SPLITS, level=0)
    summary.round(4).to_csv(TABLES_DIR / "table_temperature_scaling.csv")
    print(summary.round(3).to_string())


def drug_similarity(df):
    """Tanimoto matrix over the unique drugs, indexed by drug code."""
    codes, uniq = pd.factorize(df["cid"])
    smiles = df.groupby(codes)["smiles"].first()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    sim = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
    return codes, sim


def features(pred, train_idx, seq_codes, seq_ident, drug_codes, drug_sim):
    """Confidence, u and familiarity of each predicted pair relative to the training fold."""
    idx = pred["idx"].values
    train_seqs = np.unique(seq_codes[train_idx])
    train_drugs = np.unique(drug_codes[train_idx])
    prob = pred["prob"].values
    out = pd.DataFrame({
        "wrong": ((prob > 0.5).astype(int) != pred["label"].values).astype(int),
        "one_minus_maxp": 1 - np.maximum(prob, 1 - prob),
        "u": pred["u"].values,
        "prot_fam": seq_ident[np.ix_(seq_codes[idx], train_seqs)].max(axis=1),
        "drug_fam": drug_sim[np.ix_(drug_codes[idx], train_drugs)].max(axis=1),
    })
    out["risk_A"] = 1 - (1 - out["one_minus_maxp"]) * out["prot_fam"] * out["drug_fam"]
    return out


X_COLS = ["one_minus_maxp", "u", "prot_nov", "drug_nov"]


def add_novelty(f):
    return f.assign(prot_nov=1 - f["prot_fam"], drug_nov=1 - f["drug_fam"])


def main():
    temperature_scaling()
    df, _ = load_rows(DAVIS_CSV)
    seq_codes = pd.factorize(df["seq"].astype(str))[0]
    seq_ident = np.load(SPLITS_DIR / "seq_identity.npy")
    drug_codes, drug_sim = drug_similarity(df)

    rows, curves = [], {}
    for split in COLD_SPLITS:
        folds = json.load(open(SPLITS_DIR / f"{split}.json"))["folds"]
        for enc in ENCODERS:
            pools = []
            for k, fold in enumerate(folds):
                run = RUNS_DIR / f"{enc}_{split}_f{k}_s1"
                tr = np.asarray(fold["train"])
                f = lambda part: add_novelty(features(pd.read_csv(run / f"preds_{part}.csv"), tr, seq_codes,
                                                      seq_ident, drug_codes, drug_sim))
                val, test, seen = f("val"), f("test"), f("test_id")
                clf = LogisticRegression(max_iter=1000).fit(val[X_COLS], val["wrong"])
                pool = pd.concat([test.assign(unseen=1), seen.assign(unseen=0)], ignore_index=True)
                pool["risk_B"] = clf.predict_proba(pool[X_COLS])[:, 1]
                pools.append(pool.assign(fold=k))
            pool = pd.concat(pools, ignore_index=True)
            correct = 1 - pool["wrong"].values
            row = dict(split=split, encoder=enc, n_pool=len(pool), unseen_share=pool["unseen"].mean(),
                       error_unseen=pool.loc[pool.unseen == 1, "wrong"].mean(),
                       error_seen=pool.loc[pool.unseen == 0, "wrong"].mean())
            for name, col in [("u", "u"), ("1-maxp", "one_minus_maxp"), ("A", "risk_A"), ("B", "risk_B")]:
                score = pool[col].values
                cov, risk, aurc = M.risk_coverage(score, correct)
                row[f"aurc_{name}"] = aurc
                row[f"errdet_{name}"] = M.error_detection_auroc(score, correct)
                row[f"ood_{name}"] = M.ood_auroc(score[pool.unseen.values == 0], score[pool.unseen.values == 1])
                if enc == "prottrans":
                    curves[(split, name)] = (cov, risk)
            row["aurc_oracle"] = M.oracle_aurc(correct)
            rows.append(row)

    t = pd.DataFrame(rows)
    t.round(4).to_csv(TABLES_DIR / "table_novelty_uncertainty.csv", index=False)
    print(t.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    styles = {"u": ("EviDTI u", ENC_STYLE["prottrans"][1], "-"),
              "A": ("Novelty-aware (A, no tuning)", ENC_STYLE["esm2"][1], "-"),
              "B": ("Novelty-aware (B, fitted on val)", ENC_STYLE["esm2"][1], "--")}
    for ax, split in zip(axes, COLD_SPLITS):
        for name, (label, color, ls) in styles.items():
            cov, risk = curves[(split, name)]
            keep = cov >= 0.05
            ax.plot(cov[keep], risk[keep], color=color, linestyle=ls, linewidth=2.5, label=label)
        ax.set_title(SPLIT_TITLE[split], loc="left")
        ax.set_xlabel("Fraction of predictions kept")
    axes[0].set_ylabel("Error rate of kept predictions")
    axes[0].legend(loc="upper left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_novelty_risk_coverage.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
