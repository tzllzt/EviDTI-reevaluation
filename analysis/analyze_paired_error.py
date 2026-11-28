"""Paired differences between vacuity and the probability control in error-detection
AUROC and AURC, as means over folds with a bootstrap over the held-out unit.

Usage:  python analysis/analyze_paired_error.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_paired_designs as R  # noqa: E402

rows = []
for split in ("random", "cold_target_random", "cold_target", "cold_drug"):
    for enc in R.ENCS:
        ds = [R.load(f"{enc}_{split}_f{k}_s1") for k in range(len(R.split_folds(split)))]
        D = pd.concat([d.assign(fold=k) for k, d in enumerate(ds)], ignore_index=True)
        units = (np.arange(len(D)) if split == "random" else
                 D["cid"].to_numpy() if split == "cold_drug" else R.clusters_of(D["uid"]))
        draw = R.unit_weights(units)
        wrong = ((D["prob"] > 0.5).astype(int) != D["label"]).to_numpy(float)
        scores = [D["u"].to_numpy(), R.conf(D)]
        items = []
        for k in range(len(ds)):
            v = np.flatnonzero(D["fold"].to_numpy() == k)
            items.append([(v, R.WAUC(wrong[v], s[v]), v[np.argsort(s[v], kind="mergesort")]) for s in scores])

        def ev(w):
            out = np.zeros((2, 2))
            for it in items:
                for j, (v, wa, o) in enumerate(it):
                    cw = np.cumsum(w[o])
                    ce = np.cumsum(w[o] * wrong[o])
                    keep = w[o] > 0
                    out[j, 0] += wa(w[v])
                    out[j, 1] += np.sum(w[o][keep] * ce[keep] / cw[keep]) / cw[-1]
            return out / len(items)

        pt = ev(np.ones(len(D)))
        bs = np.array([ev(draw()) for _ in range(500 if split == "random" else 1000)])
        da, dr = bs[:, 0, 0] - bs[:, 1, 0], bs[:, 0, 1] - bs[:, 1, 1]
        rows.append(dict(split=split, encoder=enc,
                         errdet_u=pt[0, 0], errdet_maxp=pt[1, 0], d_errdet=pt[0, 0] - pt[1, 0],
                         d_errdet_lo=R.ci(da)[0], d_errdet_hi=R.ci(da)[1],
                         aurc_u=pt[0, 1], aurc_maxp=pt[1, 1], d_aurc=pt[0, 1] - pt[1, 1],
                         d_aurc_lo=R.ci(dr)[0], d_aurc_hi=R.ci(dr)[1]))
        print(split, enc, "done", flush=True)

t = pd.DataFrame(rows).round(4)
t.to_csv(R.OUT / "paired_error_ci_perfold.csv", index=False)
print(t.to_string(index=False))
