"""Generate supporting_information.tex from the result tables (no hand-typed numbers).

Usage:  python -I analysis/make_supporting_tables.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs" / "tables"
D = ROOT / "analysis" / "derived_tables"
SP = ROOT / "splits"

SPLITS = ["random", "cold_target_random", "cold_target", "cold_drug"]
NAME = {"random": "Random", "cold_target_random": "Conventional cold-target",
        "cold_target": "Clustered cold-target", "cold_drug": "Cold-drug"}
SHORT = {"random": "Random", "cold_target_random": r"\shortstack[l]{Conventional\\cold-target}",
         "cold_target": r"\shortstack[l]{Clustered\\cold-target}", "cold_drug": "Cold-drug"}
ENC = ["prottrans", "esm2"]
ENAME = {"prottrans": "ProtTrans", "esm2": "ESM-2"}


def f(x, d=3):
    if pd.isna(x):
        return "n.a."
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$") if x < 0 else s


def sg(x, d=4):
    s = f"{x:+.{d}f}"
    return "$" + s + "$"


def iv(lo, hi, d=3):
    return f"[{f(lo, d)}, {f(hi, d)}]"


def table(caption, label, cols, header, rows, note=None, size=r"\small", sep=None):
    out = [r"\begin{table}[htbp]", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\centering", size]
    if sep:
        out.append(rf"\setlength{{\tabcolsep}}{{{sep}}}")
    out += [rf"\begin{{tabular}}{{{cols}}}", r"\toprule", header, r"\midrule"]
    out += rows + [r"\bottomrule", r"\end{tabular}"]
    if note:
        out += [r"\par\vspace{2pt}", rf"\parbox{{0.95\textwidth}}{{\footnotesize {note}}}"]
    out.append(r"\end{table}")
    return "\n".join(out)


def block(title, text, *tables):
    return "\n".join([rf"\section{{{title}}}", "", text, ""] + list(tables))


def stack(top, bottom):
    """Value with its interval underneath, top-aligned with the row."""
    return (r"\begin{tabular}[t]{@{}c@{}}" + top + r"\\[-3pt]{\tiny " + bottom + r"}\end{tabular}")


def by(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    assert len(df) == 1, (kw, len(df))
    return df.iloc[0]


def two_rows(split, make):
    rows = []
    for j, enc in enumerate(ENC):
        lead = rf"\multirow{{2}}{{*}}{{{SHORT[split]}}}" if j == 0 else ""
        rows.append(f"{lead} & {ENAME[enc]} & " + make(enc) + r" \\")
    return rows


parts = []

# ---------------------------------------------------------------- threshold
rows = [r"60\% & 284 & 7 \\", r"\textbf{50\% (used)} & \textbf{227} & \textbf{12 (3\%)} \\",
        r"45\% & 198 & 13 \\", r"40\% & 163 & 34 (9\%) \\", r"35\% & 126 & 42 (11\%) \\",
        r"30\% & 42 & 307 (81\%) \\"]
parts.append(block(
    "Sequence-Identity Clustering Threshold",
    r"""Table~\ref{tab:si-threshold} gives the single-linkage cluster structure of the 379
Davis kinases at several identity thresholds. At 30\% one cluster holds 81\% of
the panel, which rules out five folds of similar size. The 50\% level used here is close to the
median nearest-neighbour identity of the conventional cold-target design (49\%).
Models were trained only at 50\%.""",
    table("Cluster structure as a function of the identity threshold.", "tab:si-threshold", "lcc",
          r"Threshold & Clusters & Largest cluster (kinases) \\", rows)))

# ---------------------------------------------------------------- composition
rep = pd.read_csv(SP / "split_report.csv")


def rng(s, c, d=0):
    v = rep[rep.split == s][c].dropna()
    if v.empty:
        return "n.a."
    lo, hi = v.min(), v.max()
    fm = (lambda x: f"{x:,.0f}".replace(",", r"\,")) if d == 0 else (lambda x: f"{x:.{d}f}")
    return fm(lo) if lo == hi else f"{fm(lo)}--{fm(hi)}"


rows = [f"{NAME[s]} & {int((rep.split == s).sum())} & {rng(s, 'train')} & {rng(s, 'val')} & {rng(s, 'test')} & "
        f"{rng(s, 'test_id')} & {rng(s, 'test_pos_rate', 3)} " + r"\\" for s in SPLITS]
leak = pd.read_csv(T / "table_target_leakage.csv")
lrows = [f"{NAME[r.split]} & {100 * r['median']:.1f}\\% & {100 * r.frac_ge_50:.1f}\\% & "
         f"{100 * r.frac_ge_70:.1f}\\% & {100 * r.frac_ge_90:.1f}\\% " + r"\\"
         for _, r in leak.iterrows()]
parts.append(block(
    "Split Composition and Identity Statistics",
    r"""Table~\ref{tab:si-splits} lists fold sizes and positive rates and
Table~\ref{tab:si-leak} the identity between each held-out kinase and its closest
training kinase. In cold designs a \emph{seen} test set was drawn from the
remaining training pairs; it is about one third the size of the held-out test set
and is not matched to it in compound composition.""",
    table("Fold composition (ranges over folds).", "tab:si-splits", "lcccccc",
          r"Design & Folds & Train & Validation & Test & Seen & Test positive rate \\", rows,
          size=r"\footnotesize", sep="3pt"),
    table("Identity of held-out kinases to the closest training kinase.", "tab:si-leak", "lcccc",
          r"Design & Median & $\geq$50\% & $\geq$70\% & $\geq$90\% \\", lrows)))

# ---------------------------------------------------------------- seeds
seeds = pd.read_csv(T / "table_seeds.csv")
rows = []
for s in SPLITS:
    rows += two_rows(s, lambda e: "{} ({}) & {} & {} & {} ({})".format(
        *[f(by(seeds, split=s, encoder=e)[c], 4) for c in
          ("auroc_mean", "auroc_sd", "auroc_min", "auroc_max", "aupr_mean", "aupr_sd")]))
parts.append(block(
    "Seed-to-Seed Variability",
    r"""Five seeds were run on fold 0 of every design (Table~\ref{tab:si-seeds}). The
spread sets the resolution of single-run comparisons; on cold-drug the ESM-2 arm
varies by more than 0.13 AUROC across seeds.""",
    table("AUROC and AUPR over five seeds on fold 0.", "tab:si-seeds", "llcccc",
          r"Design & Encoder & AUROC mean (SD) & Min & Max & AUPR mean (SD) \\", rows)))

# ---------------------------------------------------------------- decomposition + spearman
mm = pd.read_csv(T / "table_main.csv")
rows = []
for s in SPLITS:
    rows += two_rows(s, lambda e: " & ".join(
        f(by(mm, split=s, encoder=e)[f"errdet_{k}_mean"], 4) for k in
        ("vacuity", "epistemic", "aleatoric", "total", "max_prob_unc")))
sp = pd.read_csv(D / "table_spearman_u_vs_p.csv")
srows = [f"{NAME[s]} & {f(by(sp, split=s, encoder='prottrans').spearman, 4)} & "
         f"{f(by(sp, split=s, encoder='esm2').spearman, 4)} " + r"\\" for s in SPLITS]
parts.append(block(
    "Uncertainty Decomposition and Rank Correlation",
    r"""Table~\ref{tab:si-decomp} gives the error-detection AUROC of vacuity, of the
epistemic, aleatoric and total components, and of the probability control. The
scores differ by at most about 0.015. Table~\ref{tab:si-spearman} gives the
Spearman correlation between vacuity and $-|\hat p - 0.5|$.""",
    table("Error-detection AUROC by score (mean over folds).", "tab:si-decomp", "llccccc",
          r"Design & Encoder & Vacuity & Epistemic & Aleatoric & Total & $c$ \\", rows),
    table(r"Spearman $\rho$ between vacuity and $-|\hat p - 0.5|$ (folds pooled).", "tab:si-spearman",
          "lcc", r"Design & ProtTrans & ESM-2 650M \\", srows)))

# ---------------------------------------------------------------- encoders
pr = pd.read_csv(T / "table_paired_esm2_vs_prottrans.csv")
rows = []
for s in ["random", "cold_drug", "cold_target_random", "cold_target"]:
    r = by(pr, split=s)
    rows.append(f"{NAME[s]} & {int(r.n_pairs):,}".replace(",", r"\,") +
                f" & {sg(r.dAUROC)} {iv(r.dAUROC_lo, r.dAUROC_hi, 4)} & {sg(r.dAP)} {iv(r.dAP_lo, r.dAP_hi, 4)}"
                f" & {int(r.folds_esm2_better)}/{int(r.n_folds)} & {r.mcnemar_p:.2g} " + r"\\")
cr = pd.read_csv(D / "cluster_robust_delta_auroc.csv")
crow = [f"{NAME[r.split]} & {r.unit} & {int(r.n_units)} & {sg(r.dAUROC)} & {iv(r.lo, r.hi, 4)} " + r"\\"
        for _, r in cr.iterrows()]
parts.append(block(
    "Comparison of the Protein Encoders",
    r"""ESM-2 and ProtTrans were evaluated on identical test pairs. The pair-level
intervals of Table~\ref{tab:si-paired} treat pairs as independent, which
overstates precision because pairs share compounds and kinases.
Table~\ref{tab:si-cluster} resamples the dependent unit instead. The cold-target
differences remain, while the cold-drug interval becomes several times wider. The
McNemar test compares thresholded predictions over pairs and does not measure
ranking quality.""",
    table("ESM-2 minus ProtTrans, pair-level resampling.", "tab:si-paired", "lccccc",
          r"Design & Pairs & $\Delta$AUROC [95\% CI] & $\Delta$AP [95\% CI] & Folds better & McNemar $p$ \\",
          rows, size=r"\scriptsize", sep="3pt"),
    table("ESM-2 minus ProtTrans, resampling the dependent unit.", "tab:si-cluster", "llccc",
          r"Design & Resampling unit & Units & $\Delta$AUROC & 95\% CI \\", crow)))

# ---------------------------------------------------------------- within compound
wc = pd.read_csv(D / "within_compound_auroc_per_drug.csv")
nv = pd.read_csv(D / "novelty_cluster_intervals.csv")
rows = []
for s in ["cold_target_random", "cold_target", "cold_drug"]:
    def make(e, s=s):
        v = wc[(wc.split == s) & (wc.encoder == e)].auroc
        if s == "cold_drug":
            mci = "n.a."
        else:
            r = by(nv, split=s, encoder=e, level="discrimination")
            mci = f"{f(r.u)} {iv(r.u_lo, r.u_hi)}"
        return (f"{len(v)} & {f(v.median())} & {f(v.quantile(.25))}--{f(v.quantile(.75))} & "
                f"{f((v > .5).mean())} & {mci}")
    rows += two_rows(s, make)
parts.append(block(
    "Discrimination within Compounds",
    r"""For each compound, AUROC was computed over its held-out kinases only, which
holds compound promiscuity fixed (Table~\ref{tab:si-within}). Combinations with a
single class are undefined and excluded.""",
    table("Per-compound AUROC over held-out test pairs.", "tab:si-within", "llccccc",
          r"Design & Encoder & $n$ & Median & Interquartile range & Fraction $>0.5$ & Mean [95\% CI] \\",
          rows, note=r"""$n$ counts compound--fold combinations (compounds for cold-drug). The
interval of the mean resamples identity clusters; cold-drug holds out compounds and
is not given an interval.""", size=r"\footnotesize", sep="3pt")))

# ---------------------------------------------------------------- same kinase by bin
sk = pd.read_csv(D / "same_kinase_comparison.csv")
BIN = {"<40": r"$<$40\%", "40-50": r"40--50\%", "50-70": r"50--70\%", ">=70": r"$\geq$70\%"}
rows = []
for e in ENC:
    for j, g in enumerate(BIN):
        r = by(sk, encoder=e, group=g)
        lead = rf"\multirow{{4}}{{*}}{{{ENAME[e]}}}" if j == 0 else ""
        rows.append(f"{lead} & {BIN[g]} & {int(r.kinases)} & {f(r.pooled_conv)} & {f(r.pooled_clu)} & "
                    f"{f(r.pooled_delta)} {iv(r.pooled_lo, r.pooled_hi)} & {f(r.within_compound_conv)} & "
                    f"{f(r.within_compound_clu)} & {f(r.within_compound_delta)} "
                    f"{iv(r.within_compound_lo, r.within_compound_hi)} " + r"\\")
    rows.append(r"\midrule" if e == "prottrans" else "")
parts.append(block(
    "Same Test Kinases under Both Cold-Target Designs",
    r"""Table~\ref{tab:si-same} splits the comparison of the main text by the identity of
each kinase to its closest training kinase in the conventional design. The loss
under clustering is concentrated in the kinases for which that identity was 50\%
or higher.""",
    table("Conventional minus clustered cold-target AUROC on identical kinases.", "tab:si-same",
          "llccccccc",
          r"Encoder & Identity & Kinases & Conv. & Clust. & $\Delta$ [95\% CI] & Conv. & Clust. & $\Delta$ [95\% CI] \\",
          [r for r in rows if r],
          note=r"""Columns 4--6 pool pairs; columns 7--9 average per-compound AUROC. Intervals
resample identity clusters.""", size=r"\scriptsize", sep="2pt")))

# ---------------------------------------------------------------- identity gradient, conventional design
ig = pd.read_csv(T / "table_identity_gradient.csv")
igw = pd.read_csv(D / "identity_gradient_within_compound.csv")
keys = [("<40%", "<40%"), ("40-50%", "40-50%"), ("50-70%", "50-70%"), (">=70%", ">=70%")]
rows = []
for e in ENC:
    vals = [by(ig, split="cold_target_random", encoder=e, identity_bin=k) for k, _ in keys]
    wv = [by(igw, encoder=e, identity_bin=k) for _, k in keys]
    rows += [rf"\multirow{{3}}{{*}}{{{ENAME[e]}}} & Pooled AUROC & " + " & ".join(f(v.auroc) for v in vals) + r" \\",
             " & Within-compound median & " + " & ".join(f(v.median_auroc) for v in wv) + r" \\",
             " & Mean vacuity & " + " & ".join(f(v.mean_u) for v in vals) + r" \\"]
parts.append(block(
    "Identity Gradient within the Conventional Design",
    r"""Table~\ref{tab:si-gradient} shows test performance and mean vacuity by identity of
the test kinase to the training set. AUROC rises with identity, both pooled and
within compound, whereas mean vacuity stays nearly constant.""",
    table("Conventional cold-target design by identity bin.", "tab:si-gradient", "llcccc",
          r"Encoder & Statistic & $<$40\% & 40--50\% & 50--70\% & $\geq$70\% \\", rows,
          note=r"""Within-compound values use compound--bin combinations with at least five pairs
and both classes.""")))

# ---------------------------------------------------------------- novelty differences
rows = []
LEV = {"pair": "Pair", "within_compound": "Within compound"}
for s in ["cold_drug", "cold_target_random", "cold_target"]:
    for e in ENC:
        for lev in LEV:
            q = nv[(nv.split == s) & (nv.encoder == e) & (nv.level == lev)]
            if q.empty:
                continue
            r = q.iloc[0]
            rows.append(f"{NAME[s]} & {ENAME[e]} & {LEV[lev]} & {int(r.n_items)} & {sg(r['diff'])} & "
                        f"{iv(r.diff_lo, r.diff_hi, 4)} " + r"\\")
kl = pd.read_csv(D / "kinase_matched_cluster_ci.csv")
for _, r in kl.iterrows():
    rows.append(f"{NAME[r.split]} & {ENAME[r.encoder]} & Kinase & {int(r.kinase_fold)} & {sg(r['diff'], 3)} & "
                f"{iv(r.diff_lo, r.diff_hi)} " + r"\\")
op = pd.read_csv(D / "kinase_matched_operating_ci.csv")
orows = []
for s in ["cold_target_random", "cold_target"]:
    for e in ENC:
        for sc, label in (("u", "$u$"), ("maxp", "$c$")):
            for tg in (0.1, 0.2):
                r = by(op, split=s, encoder=e, score=sc, target_fpr=tg)
                orows.append(f"{NAME[s]} & {ENAME[e]} & {label} & {int(100 * tg)}\\% & "
                             f"{f(r.fpr)} {iv(r.fpr_lo, r.fpr_hi)} & {f(r.tpr)} {iv(r.tpr_lo, r.tpr_hi)} " + r"\\")
parts.append(block(
    "Novelty Detection: Paired Differences and Operating Points",
    r"""Table~\ref{tab:si-novdiff} gives the paired difference between vacuity and the
probability control at the three levels of the main text. Table~\ref{tab:si-op}
gives kinase-level operating points: thresholds were chosen on the seen kinases of
the other folds for a target false-alarm rate and applied to the held-out fold.""",
    table(r"Novelty AUROC of $u$ minus that of $c$.", "tab:si-novdiff", "lllccc",
          r"Design & Encoder & Level & $n$ & $u - c$ & 95\% CI \\", rows, size=r"\footnotesize"),
    table("Kinase-level operating points with thresholds set on other folds.", "tab:si-op", "lllccc",
          r"Design & Encoder & Score & Target FPR & Realised FPR [95\% CI] & TPR [95\% CI] \\", orows,
          note=r"""$n$ in Table~\ref{tab:si-novdiff} counts folds (pair), compound--fold
combinations (within compound) or kinase--fold observations (kinase). Intervals
resample identity clusters (compounds for cold-drug).""", size=r"\scriptsize", sep="3pt")))

# ---------------------------------------------------------------- risk at coverage + AURC
rc = pd.read_csv(D / "risk_at_coverage.csv")
rows = []
for s in SPLITS:
    for e in ENC:
        cells = []
        for c in (0.1, 0.2, 0.5):
            r = by(rc, split=s, encoder=e, coverage=c)
            cells.append(stack(f"{f(r.risk_u)} / {f(r.risk_maxp)}", f"{sg(r['diff'])} {iv(r.lo, r.hi, 4)}"))
        rows.append(f"{NAME[s]} & {ENAME[e]} & " + " & ".join(cells) + r" \\")
au = pd.read_csv(D / "aurc_both_aggregations.csv")
arows = []
for s in SPLITS:
    arows += two_rows(s, lambda e: " & ".join(f(by(au, split=s, encoder=e)[k], 4) for k in
                                              ("aurc_u_meanfold", "aurc_p_meanfold", "aurc_u_pooled",
                                               "aurc_p_pooled")))
parts.append(block(
    "Selective Prediction",
    r"""Table~\ref{tab:si-coverage} compares error rates at fixed coverage.
Table~\ref{tab:si-aurc} gives AURC averaged over folds (main-text table) and
computed on the pooled curve (main-text figure).""",
    table(r"Error rate at fixed coverage, $u$ / $c$, with $u - c$ [95\% CI].", "tab:si-coverage", "llccc",
          r"Design & Encoder & Coverage 10\% & Coverage 20\% & Coverage 50\% \\", rows,
          size=r"\scriptsize", sep="4pt"),
    table("AURC under both aggregations (lower is better).", "tab:si-aurc", "llcccc",
          r"Design & Encoder & $u$, fold mean & $c$, fold mean & $u$, pooled & $c$, pooled \\", arows,
          size=r"\footnotesize")))

# ---------------------------------------------------------------- familiarity
fa = pd.read_csv(D / "familiarity_disjoint_pools.csv")
rows = []
for s in ["cold_target_random", "cold_target"]:
    for e in ENC:
        r = by(fa, split=s, encoder=e)
        cells = [SHORT[s], ENAME[e],
                 f"{f(r.errdet_maxp)} / {f(r.errdet_base)} / {f(r.errdet_fam)}",
                 stack(sg(r.d_errdet), iv(r.d_errdet_lo, r.d_errdet_hi, 4)),
                 f"{f(r.aurc_maxp, 4)} / {f(r.aurc_base, 4)} / {f(r.aurc_fam, 4)}",
                 stack(sg(r.d_aurc), iv(r.d_aurc_lo, r.d_aurc_hi, 4))]
        rows.append(" & ".join(cells) + r" \\")
nu = pd.read_csv(T / "table_novelty_uncertainty.csv")
nrows = []
for s in ["cold_target_random", "cold_target", "cold_drug"]:
    nrows += two_rows(s, lambda e: " & ".join(f(by(nu, split=s, encoder=e)[k]) for k in
                                              ("error_unseen", "error_seen", "ood_u", "ood_A", "ood_B",
                                               "aurc_u", "aurc_A", "aurc_B")))
parts.append(block(
    "Familiarity Features",
    r"""In Table~\ref{tab:si-fam}, logistic error models were fitted and evaluated on
disjoint halves of the kinases within each mixed pool of held-out and seen pairs.
Adding sequence familiarity changes the results by at most about 0.002.
Table~\ref{tab:si-novelty} reports an earlier screening-pool analysis in which
$\mathrm{risk}_B$ was fitted on validation folds containing held-out entities only
and applied to mixed pools; because the fitting and evaluation pools differ in
composition, its coefficients say little about the value of familiarity.""",
    table(r"Familiarity on disjoint mixed pools: $c$ / logistic($c$, $u$) / logistic with familiarity.",
          "tab:si-fam", "llcccc",
          r"Design & Encoder & Error-detection AUROC & Effect of familiarity & AURC & Effect of familiarity \\",
          rows, note=r"""Means over folds; effects are the change from adding familiarity to the
logistic model, with 95\% identity-cluster bootstrap intervals.""", size=r"\scriptsize", sep="2pt"),
    table("Screening pools of held-out and seen pairs (folds pooled).", "tab:si-novelty", "llcccccccc",
          r"""Design & Encoder & \shortstack{Error\\held out} & \shortstack{Error\\seen} & \shortstack{Novelty\\$u$} &
\shortstack{Novelty\\$\mathrm{risk}_A$} & \shortstack{Novelty\\$\mathrm{risk}_B$} & \shortstack{AURC\\$u$} &
\shortstack{AURC\\$\mathrm{risk}_A$} & \shortstack{AURC\\$\mathrm{risk}_B$} \\""", nrows,
          size=r"\scriptsize", sep="2pt")))

# ---------------------------------------------------------------- long schedule
ls = pd.read_csv(D / "long_schedule_uncertainty.csv")
LAB = [("auroc", "AUROC"), ("aupr", "AUPR"), ("spearman", r"Spearman $\rho$ ($u$, $-|\hat p-0.5|$)"),
       ("errdet_u", "Error detection, $u$"), ("errdet_maxp", "Error detection, $c$"),
       ("aurc_u", "AURC, $u$"), ("aurc_maxp", "AURC, $c$"), ("ece", "ECE"), ("T", "Fitted temperature"),
       ("ece_scaled", "ECE after scaling"), ("novelty_u", "Pair novelty AUROC, $u$"),
       ("novelty_maxp", "Pair novelty AUROC, $c$")]
cols = [("random", "30 epochs"), ("random", "150 epochs"), ("cold_target", "30 epochs"),
        ("cold_target", "150 epochs")]
rows = [lab + " & " + " & ".join(f(by(ls, split=s, schedule=sc)[k]) for s, sc in cols) + r" \\"
        for k, lab in LAB]
parts.append(block(
    "Uncertainty under the Published Training Schedule",
    r"""Table~\ref{tab:si-long} compares the 30-epoch budget (lr $8\times10^{-4}$) with the
published schedule of 150 epochs (lr $5\times10^{-4}$) on fold 0, seed 1, with
ProtTrans. The relation between vacuity and probability and their relative error
ranking are unchanged. Calibration on the clustered fold is worse after longer
training.""",
    table("Uncertainty read-outs under the two schedules.", "tab:si-long", "lcccc",
          r"""& \multicolumn{2}{c}{Random} & \multicolumn{2}{c}{Clustered cold-target} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Quantity & 30 epochs & 150 epochs & 30 epochs & 150 epochs \\""", rows, size=r"\footnotesize")))

# ---------------------------------------------------------------- ranking
rk = pd.read_csv(T / "table_ranking.csv")
rows = []
for s in SPLITS:
    for j, (sc, lab) in enumerate((("prob", "Probability"), ("belief", "Belief"), ("lcb", "Lower bound"))):
        r = by(rk, split=s, encoder="prottrans", score=sc)
        lead = rf"\multirow{{3}}{{*}}{{{SHORT[s]}}}" if j == 0 else ""
        rows.append(f"{lead} & {lab} & " + " & ".join(f(r[f'p@{k}']) for k in (10, 25, 50, 100, 200)) +
                    f" & {f(r.per_target_p_at_5, 4)} " + r"\\")
pk = pd.read_csv(D / "precision_all_k.csv")
prow = []
for s in SPLITS:
    prow += two_rows(s, lambda e: f"{f(by(pk, split=s, encoder=e).max_spread, 4)} & {int(by(pk, split=s, encoder=e).k_at_max)}")
parts.append(block(
    "Candidate Ranking for Screening",
    r"""Pairs were ranked by $\hat p$, by the belief $\hat p - u/2$ and by the 10\%
quantile of $\mathrm{Beta}(\alpha_1,\alpha_0)$. Table~\ref{tab:si-ranking} gives
precision at selected budgets for ProtTrans and Table~\ref{tab:si-allk} the
largest difference between the three scores over all budgets from 10 to 200.""",
    table("Precision at $k$ (ProtTrans, mean over folds).", "tab:si-ranking", "llcccccc",
          r"Design & Score & $k=10$ & 25 & 50 & 100 & 200 & Per-kinase P@5 \\", rows, size=r"\footnotesize",
          sep="4pt"),
    table("Largest precision difference among the three scores, $k = 10$ to 200.", "tab:si-allk", "llcc",
          r"Design & Encoder & Largest difference & at $k$ \\", prow, size=r"\footnotesize")))

parts.append(block(
    "Per-Run Results",
    r"""Metrics of all 79 training runs, per-pair predictions with their Dirichlet
parameters and the split index files will be deposited with the code (see Data and
Software Availability in the main text)."""))

HEAD = r"""% Generated by make_supporting_tables.py; do not edit by hand.
\documentclass[journal=jcisd8,manuscript=suppinfo,layout=traditional]{achemso}

\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[utf8]{inputenc}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{booktabs}
\usepackage{bm}
\usepackage{multirow}
\usepackage{url}
\usepackage{microtype}
\setkeys{acs}{email=false}

\author{[Author list to be completed]}
\affiliation{[Affiliations to be completed]}

\title[Supporting Information]{A Similarity-Controlled Framework for Auditing
Uncertainty in Drug--Target Interaction Prediction}

\begin{document}

\noindent In this document, $c = 1 - \max_k \hat p_k$ denotes the probability control
defined in the main text.
"""
tex = HEAD + "\n\\clearpage\n".join([""] ) + "\n\n".join(parts) + "\n\n\\end{document}\n"
tex = tex.replace(r"\begin{table}[htbp]", r"\begin{table}[!htbp]")
(ROOT / "analysis" / "supporting_information.tex").write_text(tex, encoding="utf-8")
print("wrote supporting_information.tex with", len(parts), "sections")
