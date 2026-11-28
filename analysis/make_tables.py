"""Derived numbers quoted in the manuscript that are not already in outputs/tables.

Writes analysis/derived_tables/*.csv.  Usage:  python -I analysis/make_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HANDOVER = ROOT
sys.path.insert(0, str(HANDOVER / "scripts"))
import metrics_lib as M  # noqa: E402

RUNS = HANDOVER / "outputs" / "runs"
OUT = ROOT / "analysis" / "derived_tables"
OUT.mkdir(parents=True, exist_ok=True)
SPLITS = ["random", "cold_target_random", "cold_target", "cold_drug"]


def load_runs():
    runs = []
    for mpath in sorted(RUNS.glob("*/metrics.json")):
        meta = json.load(open(mpath))
        if meta["tag"] != f"{meta['encoder']}_{meta['split']}_f{meta['fold']}_s{meta['seed']}":
            continue
        if meta["seed"] != 1:
            continue
        run = {k: meta[k] for k in ("encoder", "split", "fold", "seed")}
        for part in ("test", "test_id"):
            p = mpath.parent / f"preds_{part}.csv"
            if p.exists():
                run[part] = pd.read_csv(p)
        runs.append(run)
    return runs


def main():
    runs = load_runs()
    rows = []
    for r in runs:
        d = r["test"]
        y, prob = d["label"].values, d["prob"].values
        correct = ((prob > 0.5).astype(int) == y)
        unc = M.dirichlet_uncertainties(d[["alpha0", "alpha1"]].values)
        _, _, aurc_u = M.risk_coverage(unc["vacuity"], correct)
        _, _, aurc_p = M.risk_coverage(unc["max_prob_unc"], correct)
        # error rate inside the 5% of pairs the model is most certain about
        order = np.argsort(unc["vacuity"], kind="mergesort")
        k = max(1, int(0.05 * len(order)))
        rows.append(dict(split=r["split"], encoder=r["encoder"], fold=r["fold"],
                         aurc_vacuity=aurc_u, aurc_max_prob=aurc_p,
                         aurc_oracle=M.oracle_aurc(correct),
                         err_top5pct=1 - correct[order[:k]].mean(),
                         err_all=1 - correct.mean()))
    per_run = pd.DataFrame(rows)
    per_run.round(4).to_csv(OUT / "per_run_aurc.csv", index=False)

    summ = (per_run.groupby(["split", "encoder"])
            .agg(["mean", "std"])
            .drop(columns="fold")
            .round(4)
            .reindex(SPLITS, level=0))
    summ.to_csv(OUT / "table_aurc_summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    main()
