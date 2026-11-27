"""Extra runs on fold 0: seed variability, a 5-seed deep ensemble vs evidential u, and paper settings.

CPU only.  Usage:
    python scripts/step6_extra_runs.py
Writes table_seeds.csv, table_ensemble.csv, table_paper_setting.csv.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import metrics_lib as M
from config import RUNS_DIR, TABLES_DIR
from step5_analyze import is_main_run, load_runs


def entropy(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def stack(runs, part):
    """Align one prediction file across seeds by idx -> (labels, probs [n, seeds], u of seed 1)."""
    dfs = [r[part].set_index("idx").sort_index() for r in sorted(runs, key=lambda r: r["seed"])]
    idx = dfs[0].index
    for d in dfs[1:]:
        assert d.index.equals(idx)
    probs = np.stack([d["prob"].values for d in dfs], axis=1)
    return dfs[0]["label"].values, probs, dfs[0]["u"].values


def ens_uncertainty(probs):
    mean = probs.mean(axis=1)
    return {"ens_std": probs.std(axis=1),
            "ens_mi": entropy(mean) - entropy(probs).mean(axis=1),     # disagreement (epistemic)
            "ens_1_max_p": 1 - np.maximum(mean, 1 - mean)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RUNS_DIR))
    args = ap.parse_args()
    runs = load_runs(args.runs)
    fold0 = [r for r in runs if r["fold"] == 0 and is_main_run(r)]

    seed_rows, ens_rows = [], []
    for (split, enc), grp in pd.DataFrame(
            [(r["split"], r["encoder"]) for r in fold0]).groupby([0, 1]).groups.items():
        rs = [r for r in fold0 if r["split"] == split and r["encoder"] == enc]
        aucs = [roc_auc_score(r["test"]["label"], r["test"]["prob"]) for r in rs]
        aps = [M.classification_metrics(r["test"]["label"].values, r["test"]["prob"].values)["aupr"]
               for r in rs]
        seed_rows.append(dict(split=split, encoder=enc, n_seeds=len(rs),
                              auroc_mean=np.mean(aucs), auroc_sd=np.std(aucs, ddof=1) if len(rs) > 1 else np.nan,
                              auroc_min=min(aucs), auroc_max=max(aucs),
                              aupr_mean=np.mean(aps), aupr_sd=np.std(aps, ddof=1) if len(rs) > 1 else np.nan))
        if len(rs) < 2:
            continue
        y, probs, u1 = stack(rs, "test")
        mean = probs.mean(axis=1)
        correct = ((mean > 0.5).astype(int) == y)
        correct1 = ((probs[:, 0] > 0.5).astype(int) == y)
        eu = ens_uncertainty(probs)
        row = dict(split=split, encoder=enc, n_seeds=len(rs),
                   auroc_single=roc_auc_score(y, probs[:, 0]), auroc_ensemble=roc_auc_score(y, mean),
                   errdet_u_single=M.error_detection_auroc(u1, correct1),
                   errdet_ens_std=M.error_detection_auroc(eu["ens_std"], correct),
                   errdet_ens_mi=M.error_detection_auroc(eu["ens_mi"], correct),
                   errdet_ens_1_max_p=M.error_detection_auroc(eu["ens_1_max_p"], correct))
        if all("test_id" in r for r in rs):
            _, probs_in, u1_in = stack(rs, "test_id")
            eu_in = ens_uncertainty(probs_in)
            row.update(ood_u_single=M.ood_auroc(u1_in, u1),
                       ood_ens_std=M.ood_auroc(eu_in["ens_std"], eu["ens_std"]),
                       ood_ens_mi=M.ood_auroc(eu_in["ens_mi"], eu["ens_mi"]),
                       ood_ens_1_max_p=M.ood_auroc(eu_in["ens_1_max_p"], eu["ens_1_max_p"]))
        ens_rows.append(row)

    pd.DataFrame(seed_rows).round(4).to_csv(os.path.join(TABLES_DIR, "table_seeds.csv"), index=False)
    pd.DataFrame(ens_rows).round(4).to_csv(os.path.join(TABLES_DIR, "table_ensemble.csv"), index=False)

    paper = [r for r in runs if r["tag"].startswith("paper_")]
    rows = []
    for r in paper:
        m = M.classification_metrics(r["test"]["label"].values, r["test"]["prob"].values)
        rows.append(dict(tag=r["tag"], split=r["split"], encoder=r["encoder"], **m))
    if rows:
        pd.DataFrame(rows).round(4).to_csv(os.path.join(TABLES_DIR, "table_paper_setting.csv"), index=False)
    # modality ablation: one branch removed, compared with the 5-seed spread of the full model
    seeds = pd.DataFrame(seed_rows).set_index(["split", "encoder"])
    rows = []
    for r in runs:
        prefix = r["tag"].split("_")[0]
        if prefix not in ("noprot", "no2d", "no3d"):
            continue
        a = roc_auc_score(r["test"]["label"], r["test"]["prob"])
        full = seeds.loc[(r["split"], r["encoder"])]
        rows.append(dict(split=r["split"], encoder=r["encoder"], removed=prefix[2:], auroc=a,
                         full_mean=full["auroc_mean"], full_sd=full["auroc_sd"], delta=a - full["auroc_mean"]))
    if rows:
        pd.DataFrame(rows).round(4).to_csv(os.path.join(TABLES_DIR, "table_ablation.csv"), index=False)
    print(pd.DataFrame(seed_rows).round(4).to_string(index=False))
    print(pd.DataFrame(ens_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
