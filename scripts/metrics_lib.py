"""Metrics for evidential binary DTI predictions.

Every function takes plain numpy arrays so it can be unit-tested without a GPU:
  y      : true labels (0/1)
  alpha  : Dirichlet parameters, shape (n, 2) -> columns (alpha0, alpha1)
"""
import numpy as np
from scipy.special import digamma
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, auc, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

EPS = 1e-12


# ---------------------------------------------------------------- discrimination
def classification_metrics(y, prob, threshold=0.5):
    pred = (prob > threshold).astype(int)
    prec, rec, _ = precision_recall_curve(y, prob)
    return {
        "accuracy": accuracy_score(y, pred), "recall": recall_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0), "mcc": matthews_corrcoef(y, pred),
        "f1": f1_score(y, pred), "auroc": roc_auc_score(y, prob), "aupr": auc(rec, prec),
    }


# ---------------------------------------------------------------- calibration
def ece(y, prob, n_bins=10):
    """Top-label expected calibration error with equal-width confidence bins."""
    pred = (prob > 0.5).astype(int)
    conf = np.where(pred == 1, prob, 1 - prob)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def reliability_curve(y, prob, n_bins=10):
    """Mean predicted P(y=1) vs observed frequency, equal-width bins on [0, 1]."""
    edges = np.linspace(0, 1, n_bins + 1)
    ids = np.clip(np.digitize(prob, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = ids == b
        if m.any():
            rows.append((prob[m].mean(), y[m].mean(), int(m.sum())))
    return np.array(rows)          # columns: mean_pred, frac_pos, count


def brier(y, prob):
    return float(np.mean((prob - y) ** 2))


# ---------------------------------------------------------------- uncertainty
def dirichlet_uncertainties(alpha):
    """Standard decomposition of predictive uncertainty for a Dirichlet output.

    total     = H[E p]                       (entropy of the mean prediction)
    aleatoric = E_{p~Dir}[H(p)] = -sum_k (a_k/S) (digamma(a_k+1) - digamma(S+1))
    epistemic = total - aleatoric             (mutual information between y and p)
    vacuity   = K / S                         (the 'uncertainty' reported by EviDTI)
    """
    alpha = np.asarray(alpha, dtype=float)
    S = alpha.sum(axis=1, keepdims=True)
    p = alpha / S
    total = -(p * np.log(p + EPS)).sum(axis=1)
    aleatoric = -(p * (digamma(alpha + 1) - digamma(S + 1))).sum(axis=1)
    return {
        "total": total,
        "aleatoric": aleatoric,
        "epistemic": total - aleatoric,
        "vacuity": alpha.shape[1] / S[:, 0],
        "max_prob_unc": 1 - p.max(axis=1),     # non-evidential baseline: 1 - max softmax prob
    }


def risk_coverage(uncertainty, correct):
    """Selective prediction: keep the most certain samples first.

    Returns coverage, risk (error rate among kept samples) and AURC (area under the curve,
    lower is better)."""
    order = np.argsort(uncertainty, kind="mergesort")
    err = 1 - np.asarray(correct, dtype=float)[order]
    n = len(err)
    coverage = np.arange(1, n + 1) / n
    risk = np.cumsum(err) / np.arange(1, n + 1)
    return coverage, risk, float(risk.mean())


def oracle_aurc(correct):
    """AURC of a perfect uncertainty ranking (all errors last); used to normalise AURC."""
    err = np.sort(1 - np.asarray(correct, dtype=float))
    return float((np.cumsum(err) / np.arange(1, len(err) + 1)).mean())


def error_detection_auroc(uncertainty, correct):
    """How well does the uncertainty separate wrong from right predictions (AUROC)."""
    wrong = 1 - np.asarray(correct, dtype=int)
    if wrong.min() == wrong.max():
        return float("nan")
    return roc_auc_score(wrong, uncertainty)


def ood_auroc(unc_in, unc_out):
    """AUROC for telling out-of-distribution samples (positive class) from in-distribution ones."""
    y = np.r_[np.zeros(len(unc_in)), np.ones(len(unc_out))]
    return roc_auc_score(y, np.r_[unc_in, unc_out])


# ---------------------------------------------------------------- prioritisation
def ranking_scores(alpha, q=0.1):
    """Scores used to rank candidate pairs for wet-lab follow-up (higher = test first).

    prob   : expected probability alpha1 / S (what EviDTI outputs)
    belief : subjective-logic belief in 'interacts' = (alpha1 - 1) / S = prob - vacuity/2
    lcb    : q-quantile of Beta(alpha1, alpha0), a pessimistic lower confidence bound
    """
    alpha = np.asarray(alpha, dtype=float)
    S = alpha.sum(axis=1)
    return {
        "prob": alpha[:, 1] / S,
        "belief": (alpha[:, 1] - 1) / S,
        "lcb": beta_dist.ppf(q, alpha[:, 1], alpha[:, 0]),
    }


def precision_at_k(y, score, ks):
    order = np.argsort(-score, kind="mergesort")
    hits = np.cumsum(np.asarray(y)[order])
    return {k: float(hits[k - 1] / k) for k in ks if k <= len(y)}


def mean_precision_at_k_per_group(y, score, groups, k):
    """Screening view: within each target (or drug), rank its candidates and take precision@k."""
    vals = []
    for g in np.unique(groups):
        m = groups == g
        if m.sum() >= k:
            vals.append(precision_at_k(y[m], score[m], [k])[k])
    return float(np.mean(vals)) if vals else float("nan")


# ---------------------------------------------------------------- statistics
def bootstrap_ci(stat_fn, *arrays, n_boot=2000, seed=0, alpha=0.05):
    """Percentile CI of stat_fn(*arrays) under resampling of rows."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        try:
            vals.append(stat_fn(*(a[i] for a in arrays)))
        except ValueError:          # e.g. resample with a single class
            continue
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_bootstrap_diff(y, prob_a, prob_b, metric=roc_auc_score, **kw):
    """CI of metric(B) - metric(A) on the same test samples."""
    point = metric(y, prob_b) - metric(y, prob_a)
    lo, hi = bootstrap_ci(lambda yy, a, b: metric(yy, b) - metric(yy, a), y, prob_a, prob_b, **kw)
    return float(point), lo, hi


def mcnemar_exact(y, pred_a, pred_b):
    """Exact McNemar test on discordant pairs. Returns (b, c, p): b = A right & B wrong."""
    ra, rb = pred_a == y, pred_b == y
    b, c = int((ra & ~rb).sum()), int((~ra & rb).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, float(p)
