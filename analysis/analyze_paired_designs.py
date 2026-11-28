"""Comparison of the two cold-target designs on identical test kinases, kinase-level
novelty with cluster bootstrap, risk at fixed coverage, familiarity models on
disjoint pools and related checks.

Usage:  python analysis/analyze_paired_designs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
H = ROOT
sys.path.insert(0, str(H / "scripts"))
import metrics_lib as M  # noqa: E402

RUNS, SPLITS = H / "outputs" / "runs", H / "splits"
OUT = ROOT / "analysis" / "derived_tables"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(2026)
ENCS = ["prottrans", "esm2"]


def load(tag, part="test"):
    p = RUNS / tag / f"preds_{part}.csv"
    return pd.read_csv(p) if p.exists() else None


def split_folds(split):
    return json.load(open(SPLITS / f"{split}.json"))["folds"]


# ------------------------------------------------------------ dataset tables
davis = pd.read_csv(H / "data" / "davis" / "davis_total_cid_unid.csv")
davis = davis[davis["smiles"].astype(str).str.len() < 300].reset_index(drop=True)
seq_codes = pd.factorize(davis["seq"].astype(str))[0]
IDENT = np.load(SPLITS / "seq_identity.npy")
CLU = pd.read_csv(SPLITS / "seq_clusters.csv").set_index("seq_index")["cluster"]
uid_code = (pd.DataFrame({"uid": davis["uid"].astype(str), "code": seq_codes})
            .drop_duplicates("uid").set_index("uid")["code"])
UID_CL = uid_code.map(CLU)


def clusters_of(uids):
    return UID_CL.reindex(pd.Series(uids).astype(str)).to_numpy()


def nearest_train_identity(split, k):
    """Map code -> identity to the closest *training* kinase of fold k."""
    f = split_folds(split)[k]
    tr = np.unique(seq_codes[f["train"]])
    return pd.Series(IDENT[:, tr].max(axis=1))


# sanity: the clustered design never shares a cluster between train and test
for f in split_folds("cold_target"):
    tr = set(CLU.reindex(np.unique(seq_codes[f["train"]])))
    te = set(CLU.reindex(np.unique(seq_codes[f["test"]])))
    assert not (tr & te), "cluster leak in clustered split"


class Logistic:
    """L2-penalised logistic regression (C = 1, free intercept), the default
    scikit-learn objective, solved with SciPy because this machine's
    application-control policy blocks sklearn.linear_model."""

    def fit(self, x, y):
        X = np.c_[x, np.ones(len(x))]
        y = np.asarray(y, float)

        def f(w):
            z = X @ w
            loss = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * np.dot(w[:-1], w[:-1])
            g = X.T @ (1 / (1 + np.exp(-z)) - y)
            g[:-1] += w[:-1]
            return loss, g

        r = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                     options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8})
        self.coef_ = r.x[:-1]
        self.intercept_ = r.x[-1]
        return self

    def predict(self, x):
        return 1 / (1 + np.exp(-(x @ self.coef_ + self.intercept_)))


class WAUC:
    """Weighted AUROC with ties, fast under repeated re-weighting."""

    def __init__(self, y, s):
        y = np.asarray(y, float)
        s = np.asarray(s, float)
        self.o = np.argsort(s, kind="mergesort")
        ss = s[self.o]
        self.starts = np.r_[0, np.flatnonzero(np.diff(ss) != 0) + 1]
        self.y = y[self.o]

    def __call__(self, w=None):
        ws = np.ones_like(self.y) if w is None else np.asarray(w, float)[self.o]
        p = np.add.reduceat(ws * self.y, self.starts)
        n = np.add.reduceat(ws * (1 - self.y), self.starts)
        P, N = p.sum(), n.sum()
        if P <= 0 or N <= 0:
            return np.nan
        below = np.cumsum(n) - n
        return float(np.dot(p, below + 0.5 * n) / (P * N))


def unit_weights(units):
    """Return a function drawing bootstrap weights by resampling whole units."""
    codes = pd.factorize(pd.Series(units))[0]
    n = codes.max() + 1

    def draw():
        return np.bincount(RNG.integers(0, n, n), minlength=n)[codes].astype(float)

    return draw


def ci(vals):
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    return np.percentile(v, [2.5, 97.5])


def fmt(x, lo, hi, d=3):
    return f"{x:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def conf(df):
    return 1 - np.maximum(df["prob"].to_numpy(), 1 - df["prob"].to_numpy())


# ===================================================================== (a)
def same_kinase(n_boot=2000):
    rows = []
    for enc in ENCS:
        parts = {}
        for split, key in (("cold_target_random", "conv"), ("cold_target", "clu")):
            frames = []
            for k in range(5):
                d = load(f"{enc}_{split}_f{k}_s1")
                nn = nearest_train_identity(split, k)
                d["nn"] = nn.reindex(uid_code.reindex(d["uid"].astype(str)).to_numpy()).to_numpy()
                frames.append(d)
            parts[key] = pd.concat(frames, ignore_index=True)
        m = parts["conv"].merge(parts["clu"], on="idx", suffixes=("_conv", "_clu"))
        assert len(m) == len(davis) and (m["label_conv"] == m["label_clu"]).all()
        assert m["nn_clu"].max() < 0.5
        nn = m["nn_conv"].to_numpy()
        groups = {"<40": nn < .40, "40-50": (nn >= .40) & (nn < .50),
                  "50-70": (nn >= .50) & (nn < .70), ">=70": nn >= .70,
                  "<50 (no close relative)": nn < .50, ">=50 (close relative)": nn >= .50}
        cl = clusters_of(m["uid_conv"])
        draw = unit_weights(cl)
        cid = m["cid_conv"].to_numpy()
        fns = {}
        for g, mask in groups.items():
            y = m["label_conv"].to_numpy()[mask]
            per = {}
            for key in ("conv", "clu"):
                p = m[f"prob_{key}"].to_numpy()[mask]
                per[key] = WAUC(y, p)
                idx_by_cid = pd.Series(np.arange(mask.sum())).groupby(cid[mask]).indices
                per[key + "_cmp"] = [(v, WAUC(y[v], p[v])) for v in idx_by_cid.values()
                                     if 0 < y[v].sum() < len(v)]
            fns[g] = (mask, per)

        def evaluate(w):
            out = {}
            for g, (mask, per) in fns.items():
                wg = w[mask]
                for key in ("conv", "clu"):
                    out[(g, key)] = per[key](wg)
                    vals = [f(wg[v]) for v, f in per[key + "_cmp"]]
                    out[(g, key + "_cmp")] = float(np.nanmean(vals))
            return out

        point = evaluate(np.ones(len(m)))
        boots = [evaluate(draw()) for _ in range(n_boot)]
        for g, (mask, _) in fns.items():
            r = dict(encoder=enc, group=g, kinases=int(m["uid_conv"][mask].nunique()),
                     pairs=int(mask.sum()))
            for suf, name in (("", "pooled"), ("_cmp", "within_compound")):
                a, b = point[(g, "conv" + suf)], point[(g, "clu" + suf)]
                d = [x[(g, "conv" + suf)] - x[(g, "clu" + suf)] for x in boots]
                lo, hi = ci(d)
                r.update({f"{name}_conv": round(a, 4), f"{name}_clu": round(b, 4),
                          f"{name}_delta": round(a - b, 4),
                          f"{name}_lo": round(lo, 4), f"{name}_hi": round(hi, 4)})
            rows.append(r)
        for suf, name in (("", "pooled"), ("_cmp", "within_compound")):
            hi_g, lo_g = ">=50 (close relative)", "<50 (no close relative)"

            def did(x):
                return ((x[(hi_g, "conv" + suf)] - x[(hi_g, "clu" + suf)])
                        - (x[(lo_g, "conv" + suf)] - x[(lo_g, "clu" + suf)]))

            lo, hi = ci([did(x) for x in boots])
            print(f"  [{enc}] difference-in-differences ({name}): {fmt(did(point), lo, hi, 4)}")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "same_kinase_comparison.csv", index=False)
    print(t.to_string(index=False))
    sizes = {s: [len(f["train"]) for f in split_folds(s)] for s in ("cold_target_random", "cold_target")}
    print("training pairs per fold:", sizes, {s: np.mean(v) for s, v in sizes.items()})


# ===================================================================== (b)
def kinase_level(n_boot=2000, reps=30, min_cmpd=10):
    rows, oprows = [], []
    for split in ("cold_target", "cold_target_random"):
        for enc in ENCS:
            folds = []
            for k in range(5):
                te = load(f"{enc}_{split}_f{k}_s1", "test")
                se = load(f"{enc}_{split}_f{k}_s1", "test_id")
                pool = pd.concat([te.assign(unseen=1), se.assign(unseen=0)], ignore_index=True)
                pool["uid"] = pool["uid"].astype(str)
                S = np.c_[pool["u"].to_numpy(), conf(pool)]
                means = pd.DataFrame(S).groupby(pool["cid"].to_numpy()).transform("mean").to_numpy()
                S = S - means
                idx = pool.groupby("uid").indices
                unseen = pool.groupby("uid")["unseen"].max()
                fam = [u for u, v in idx.items() if unseen[u] == 0 and len(v) >= min_cmpd]
                cold = [u for u, v in idx.items() if unseen[u] == 1 and len(v) >= min_cmpd]
                counts = np.array([len(idx[u]) for u in fam])
                F = np.array([S[idx[u]].mean(axis=0) for u in fam])
                C = np.empty((reps, len(cold), 2))
                for r in range(reps):
                    for j, u in enumerate(cold):
                        n = min(int(RNG.choice(counts)), len(idx[u]))
                        pick = RNG.choice(idx[u], n, replace=False)
                        C[r, j] = S[pick].mean(axis=0)
                uids = fam + cold
                y = np.r_[np.zeros(len(fam)), np.ones(len(cold))]
                wa = [[WAUC(y, np.r_[F[:, s], C[r, :, s]]) for r in range(reps)] for s in (0, 1)]
                folds.append(dict(uids=uids, y=y, F=F, C=C, wa=wa, nf=len(fam), nc=len(cold)))
            all_uids = [u for f in folds for u in f["uids"]]
            draw = unit_weights(clusters_of(all_uids))
            cuts = np.cumsum([0] + [len(f["uids"]) for f in folds])

            point = [np.mean([np.mean([w() for w in f["wa"][s]]) for f in folds]) for s in (0, 1)]
            bu, bp = [], []
            for _ in range(n_boot):
                w = draw()
                r = int(RNG.integers(reps))
                vals = np.array([[f["wa"][s][r](w[cuts[i]:cuts[i + 1]]) for s in (0, 1)]
                                 for i, f in enumerate(folds)])
                bu.append(np.nanmean(vals[:, 0]))
                bp.append(np.nanmean(vals[:, 1]))
            d = np.array(bu) - np.array(bp)
            rows.append(dict(split=split, encoder=enc,
                             kinase_fold=len(all_uids),
                             u=round(point[0], 3), u_lo=round(ci(bu)[0], 3), u_hi=round(ci(bu)[1], 3),
                             maxp=round(point[1], 3), maxp_lo=round(ci(bp)[0], 3), maxp_hi=round(ci(bp)[1], 3),
                             diff=round(point[0] - point[1], 3),
                             diff_lo=round(ci(d)[0], 3), diff_hi=round(ci(d)[1], 3)))

            # operating points: threshold from the other folds, applied to the held-out fold
            for s, sname in ((0, "u"), (1, "maxp")):
                for target in (0.10, 0.20):
                    def run(w, r):
                        tp = fp = nc = nf = 0.0
                        for i, f in enumerate(folds):
                            vals = np.concatenate([g["F"][:, s] for j, g in enumerate(folds) if j != i])
                            wv = np.concatenate([w[cuts[j]:cuts[j] + g["nf"]]
                                                 for j, g in enumerate(folds) if j != i])
                            o = np.argsort(vals)
                            cum = np.cumsum(wv[o]) / wv.sum()
                            thr = vals[o][min(np.searchsorted(cum, 1 - target), len(o) - 1)]
                            wf = w[cuts[i]:cuts[i] + f["nf"]]
                            wc = w[cuts[i] + f["nf"]:cuts[i + 1]]
                            Cr = f["C"][r, :, s]
                            tp += wc[Cr > thr].sum(); nc += wc.sum()
                            fp += wf[f["F"][:, s] > thr].sum(); nf += wf.sum()
                        return tp / nc, fp / nf

                    one = np.ones(cuts[-1])
                    pt = np.mean([run(one, r) for r in range(reps)], axis=0)
                    bs = np.array([run(draw(), int(RNG.integers(reps))) for _ in range(1000)])
                    oprows.append(dict(split=split, encoder=enc, score=sname, target_fpr=target,
                                       fpr=round(pt[1], 3), fpr_lo=round(ci(bs[:, 1])[0], 3),
                                       fpr_hi=round(ci(bs[:, 1])[1], 3),
                                       tpr=round(pt[0], 3), tpr_lo=round(ci(bs[:, 0])[0], 3),
                                       tpr_hi=round(ci(bs[:, 0])[1], 3)))
    a, b = pd.DataFrame(rows), pd.DataFrame(oprows)
    a.to_csv(OUT / "kinase_matched_cluster_ci.csv", index=False)
    b.to_csv(OUT / "kinase_matched_operating_ci.csv", index=False)
    print(a.to_string(index=False))
    print(b.to_string(index=False))


# ===================================================================== (c)
def novelty_intervals(n_boot=1000):
    rows = []
    for split in ("cold_target_random", "cold_target", "cold_drug"):
        for enc in ENCS:
            pools = []
            for k in range(5):
                te = load(f"{enc}_{split}_f{k}_s1", "test")
                se = load(f"{enc}_{split}_f{k}_s1", "test_id")
                pools.append(pd.concat([te.assign(unseen=1, fold=k), se.assign(unseen=0, fold=k)],
                                       ignore_index=True))
            P = pd.concat(pools, ignore_index=True)
            y = P["unseen"].to_numpy()
            S = np.c_[P["u"].to_numpy(), conf(P)]
            units = P["cid"].to_numpy() if split == "cold_drug" else clusters_of(P["uid"])
            draw = unit_weights(units)
            levels = {}
            fidx = [np.flatnonzero(P["fold"].to_numpy() == k) for k in range(5)]
            levels["pair"] = [(v, [WAUC(y[v], S[v, s]) for s in (0, 1)]) for v in fidx]
            if split != "cold_drug":
                comb, disc = [], []
                for (k, c), v in P.groupby(["fold", "cid"]).indices.items():
                    if y[v].sum() >= 20 and (len(v) - y[v].sum()) >= 20:
                        comb.append((v, [WAUC(y[v], S[v, s]) for s in (0, 1)]))
                    vt = v[y[v] == 1]
                    lab = P["label"].to_numpy()[vt]
                    if 0 < lab.sum() < len(lab):
                        f = WAUC(lab, P["prob"].to_numpy()[vt])
                        disc.append((vt, [f, f]))
                levels["within_compound"] = comb
                levels["discrimination"] = disc
            for level, items in levels.items():
                def ev(w):
                    vals = np.array([[f[s](w[v]) for s in (0, 1)] for v, f in items])
                    return np.nanmean(vals, axis=0)

                pt = ev(np.ones(len(P)))
                bs = np.array([ev(draw()) for _ in range(n_boot)])
                d = bs[:, 0] - bs[:, 1]
                rows.append(dict(split=split, encoder=enc, level=level, n_items=len(items),
                                 u=round(pt[0], 3), u_lo=round(ci(bs[:, 0])[0], 3), u_hi=round(ci(bs[:, 0])[1], 3),
                                 maxp=round(pt[1], 3), maxp_lo=round(ci(bs[:, 1])[0], 3),
                                 maxp_hi=round(ci(bs[:, 1])[1], 3),
                                 diff=round(pt[0] - pt[1], 4), diff_lo=round(ci(d)[0], 4),
                                 diff_hi=round(ci(d)[1], 4)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "novelty_cluster_intervals.csv", index=False)
    print(t.to_string(index=False))


# ===================================================================== (d)
def risk_at_coverage(n_boot=500, levels=(0.1, 0.2, 0.5)):
    rows = []
    for split in ("random", "cold_target_random", "cold_target", "cold_drug"):
        for enc in ENCS:
            ds = [load(f"{enc}_{split}_f{k}_s1") for k in range(len(split_folds(split)))]
            D = pd.concat([d.assign(fold=k) for k, d in enumerate(ds)], ignore_index=True)
            units = (np.arange(len(D)) if split == "random" else
                     D["cid"].to_numpy() if split == "cold_drug" else clusters_of(D["uid"]))
            draw = unit_weights(units)
            wrong = ((D["prob"] > 0.5).astype(int) != D["label"]).to_numpy(float)
            S = [D["u"].to_numpy(), conf(D)]
            items = []
            for k in range(len(ds)):
                v = np.flatnonzero(D["fold"].to_numpy() == k)
                items.append([v[np.argsort(s[v], kind="mergesort")] for s in S])

            def ev(w):
                out = np.zeros((len(levels), 2))
                for it in items:
                    for s in (0, 1):
                        o = it[s]
                        cw = np.cumsum(w[o])
                        ce = np.cumsum(w[o] * wrong[o])
                        for i, c in enumerate(levels):
                            j = min(np.searchsorted(cw, c * cw[-1]), len(o) - 1)
                            out[i, s] += ce[j] / cw[j]
                return out / len(items)

            pt = ev(np.ones(len(D)))
            bs = np.array([ev(draw()) for _ in range(n_boot)])
            for i, c in enumerate(levels):
                d = bs[:, i, 0] - bs[:, i, 1]
                rows.append(dict(split=split, encoder=enc, coverage=c, risk_u=round(pt[i, 0], 4),
                                 risk_maxp=round(pt[i, 1], 4), diff=round(pt[i, 0] - pt[i, 1], 4),
                                 lo=round(ci(d)[0], 4), hi=round(ci(d)[1], 4)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "risk_at_coverage.csv", index=False)
    print(t.to_string(index=False))


# ===================================================================== (e)
def familiarity_disjoint(n_rep=20, n_boot=1000):
    rows = []
    for split in ("cold_target_random", "cold_target"):
        for enc in ENCS:
            P_all, coefs = [], []
            for k in range(5):
                f = split_folds(split)[k]
                assert set(davis["cid"].iloc[f["test"]]) <= set(davis["cid"].iloc[f["train"]])
                te = load(f"{enc}_{split}_f{k}_s1", "test")
                se = load(f"{enc}_{split}_f{k}_s1", "test_id")
                P = pd.concat([te.assign(unseen=1), se.assign(unseen=0)], ignore_index=True)
                nn = nearest_train_identity(split, k)
                code = uid_code.reindex(P["uid"].astype(str)).to_numpy()
                nov = 1 - nn.reindex(code).to_numpy()
                wrong = ((P["prob"] > 0.5).astype(int) != P["label"]).to_numpy(int)
                X = {"base": np.c_[conf(P), P["u"]], "fam": np.c_[conf(P), P["u"], nov]}
                pred = {m: np.zeros(len(P)) for m in X}
                uid = P["uid"].astype(str).to_numpy()
                kin = P.assign(uid=uid).groupby("uid")["unseen"].max()
                for _ in range(n_rep):
                    half = {}
                    for flag in (0, 1):
                        ids = RNG.permutation(kin.index[kin == flag].to_numpy())
                        half.update({u: int(i % 2) for i, u in enumerate(ids)})
                    h = np.array([half[u] for u in uid])
                    for m, x in X.items():
                        for a in (0, 1):
                            clf = Logistic().fit(x[h == a], wrong[h == a])
                            pred[m][h != a] += clf.predict(x[h != a]) / n_rep
                            if m == "fam":
                                coefs.append(clf.coef_)
                P_all.append(P.assign(fold=k, wrong=wrong, s_maxp=conf(P),
                                      s_base=pred["base"], s_fam=pred["fam"]))
            D = pd.concat(P_all, ignore_index=True)
            draw = unit_weights(clusters_of(D["uid"]))
            wrong = D["wrong"].to_numpy(float)
            names = ["s_maxp", "s_base", "s_fam"]
            items = []
            for k in range(5):
                v = np.flatnonzero(D["fold"].to_numpy() == k)
                items.append([(v, WAUC(wrong[v], D[n].to_numpy()[v]),
                               v[np.argsort(D[n].to_numpy()[v], kind="mergesort")]) for n in names])

            def ev(w):
                out = np.zeros((3, 2))
                for it in items:
                    for j, (v, wa, o) in enumerate(it):
                        cw = np.cumsum(w[o])
                        ce = np.cumsum(w[o] * wrong[o])
                        keep = w[o] > 0
                        out[j, 0] += wa(w[v])
                        out[j, 1] += np.sum(w[o][keep] * ce[keep] / cw[keep]) / cw[-1]
                return out / len(items)

            pt = ev(np.ones(len(D)))
            bs = np.array([ev(draw()) for _ in range(n_boot)])
            C = np.mean(coefs, axis=0)
            d_auc = bs[:, 2, 0] - bs[:, 1, 0]
            d_aurc = bs[:, 2, 1] - bs[:, 1, 1]
            rows.append(dict(split=split, encoder=enc,
                             errdet_maxp=round(pt[0, 0], 4), errdet_base=round(pt[1, 0], 4),
                             errdet_fam=round(pt[2, 0], 4),
                             d_errdet=round(pt[2, 0] - pt[1, 0], 4),
                             d_errdet_lo=round(ci(d_auc)[0], 4), d_errdet_hi=round(ci(d_auc)[1], 4),
                             aurc_maxp=round(pt[0, 1], 4), aurc_base=round(pt[1, 1], 4),
                             aurc_fam=round(pt[2, 1], 4),
                             d_aurc=round(pt[2, 1] - pt[1, 1], 4),
                             d_aurc_lo=round(ci(d_aurc)[0], 4), d_aurc_hi=round(ci(d_aurc)[1], 4),
                             coef_maxp=round(C[0], 2), coef_u=round(C[1], 2), coef_novelty=round(C[2], 2)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "familiarity_disjoint_pools.csv", index=False)
    print(t.T.to_string())


# ===================================================================== (f)
def precision_all_k():
    rows = []
    for split in ("random", "cold_target_random", "cold_target", "cold_drug"):
        for enc in ENCS:
            n = len(split_folds(split))
            acc = {}
            for k in range(n):
                d = load(f"{enc}_{split}_f{k}_s1")
                for name, s in M.ranking_scores(d[["alpha0", "alpha1"]].values).items():
                    o = np.argsort(-s, kind="mergesort")
                    hits = np.cumsum(d["label"].to_numpy()[o])[:200] / np.arange(1, 201)
                    acc[name] = acc.get(name, 0) + hits[9:] / n
            A = np.array(list(acc.values()))
            spread = A.max(0) - A.min(0)
            rows.append(dict(split=split, encoder=enc, max_spread=round(float(spread.max()), 4),
                             mean_spread=round(float(spread.mean()), 5),
                             k_at_max=int(np.argmax(spread)) + 10))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "precision_all_k.csv", index=False)
    print(t.to_string(index=False))


# ===================================================================== (g)
def long_schedule():
    def T_fit(p, y):
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1 - 1e-6))
        def nll(T):
            q = np.clip(1 / (1 + np.exp(-z / T)), 1e-9, 1 - 1e-9)
            return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
        T = minimize_scalar(nll, bounds=(0.2, 5), method="bounded").x
        return T

    rows = []
    for split in ("random", "cold_target"):
        for sched, tag in (("30 epochs", f"prottrans_{split}_f0_s1"),
                           ("150 epochs", f"paper_prottrans_{split}_f0_s1")):
            te, va = load(tag), load(tag, "val")
            y, p = te["label"].to_numpy(), te["prob"].to_numpy()
            c = ((p > .5).astype(int) == y)
            unc = M.dirichlet_uncertainties(te[["alpha0", "alpha1"]].values)
            T = T_fit(va["prob"].to_numpy(), va["label"].to_numpy())
            z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1 - 1e-6))
            r = dict(split=split, schedule=sched, auroc=roc_auc_score(y, p),
                     aupr=average_precision_score(y, p),
                     spearman=spearmanr(te["u"], -np.abs(p - .5)).statistic,
                     errdet_u=M.error_detection_auroc(unc["vacuity"], c),
                     errdet_maxp=M.error_detection_auroc(unc["max_prob_unc"], c),
                     aurc_u=M.risk_coverage(unc["vacuity"], c)[2],
                     aurc_maxp=M.risk_coverage(unc["max_prob_unc"], c)[2],
                     ece=M.ece(y, p), T=T, ece_scaled=M.ece(y, 1 / (1 + np.exp(-z / T))))
            se = load(tag, "test_id")
            if se is not None:
                yy = np.r_[np.zeros(len(se)), np.ones(len(te))]
                r["novelty_u"] = roc_auc_score(yy, np.r_[se["u"], te["u"]])
                r["novelty_maxp"] = roc_auc_score(yy, np.r_[conf(se), conf(te)])
            rows.append(r)
    t = pd.DataFrame(rows).round(4)
    t.to_csv(OUT / "long_schedule_uncertainty.csv", index=False)
    print(t.T.to_string())


# ===================================================================== (h)
def dataset_stats():
    rate = davis.groupby("cid")["label"].mean()
    n = davis.groupby("cid")["label"].sum()
    I = IDENT.copy()
    np.fill_diagonal(I, 0)
    print(f"pairs {len(davis)}, positive {davis.label.mean():.4f}, drugs {davis.cid.nunique()}, "
          f"kinases {davis.uid.nunique()}, seqs {len(I)}")
    print(f"drug positive rate: min {rate.min():.3f} median {rate.median():.3f} max {rate.max():.3f}; "
          f"imatinib(5291) {n.get(5291)} ({rate.get(5291):.3f}); staurosporine(44259) "
          f"{n.get(44259)} ({rate.get(44259):.3f})")
    print(f"kinases with a relative >=50%: {(I.max(1) >= .5).mean():.3f}; >=70%: {(I.max(1) >= .7).mean():.3f}")
    print("clusters:", CLU.nunique(), "largest:", CLU.value_counts().max())


if __name__ == "__main__":
    jobs = {"h": dataset_stats, "f": precision_all_k, "g": long_schedule, "a": same_kinase,
            "b": kinase_level, "c": novelty_intervals, "d": risk_at_coverage, "e": familiarity_disjoint}
    for key in (sys.argv[1] if len(sys.argv) > 1 else "hfgabcde"):
        print(f"\n######## ({key}) {jobs[key].__name__}", flush=True)
        jobs[key]()
        sys.stdout.flush()
    print("\nDONE")
