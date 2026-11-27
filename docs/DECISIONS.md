# Methodological decisions log

Each entry: what we decided, why, and what it costs. Written so any group member can defend it in Q&A.

## D1. Fixed 30-epoch budget instead of the paper's 500-epoch / early-stopping protocol

- **What the paper says:** up to 500 epochs, stop if validation accuracy does not improve for 30 epochs, lr 5e-4.
- **What the official code does:** `configs/davis.yaml` ships `MAX_EPOCH: 10, LR: 8e-4`. The solver's stop rule is "no improvement for 50 epochs **and** training accuracy ≥ 95%". Training accuracy stays around 85% on Davis, so in practice the run never stops early.
- **Our choice:** 30 epochs, lr 8e-4, keep the checkpoint with the best validation accuracy (the official selection rule). Every arm uses the same budget.
- **Why:** one 30-epoch run takes about 75 minutes alone on an A40, so 500 epochs would be about 20 GPU-hours per run. With 70 runs and a fixed budget, comparisons between arms matter more than absolute scores. On the official split, validation accuracy plateaus by epochs 27–30 (84.2–84.5%), and a 150-epoch run with the paper's settings checks the remaining gap.
- **Cost:** our absolute random-split scores sit below the paper's (official split, 30 epochs: AUROC ≈ 0.88 averaged over 5 training seeds, vs 0.921). We report this as a replication gap, not hide it.

## D2. Seeds are set; test predictions are saved in a fixed order with their dataset index

- The official script never seeds torch and shuffles the test loader, so two runs can't be compared sample by sample.
- Paired tests (McNemar, paired bootstrap) need aligned samples. Without alignment those tests are invalid.

## D3. Cold-drug split = 5-fold grouped cross-validation over drugs

- Davis has only 68 drugs. A single 10% hold-out would test on about 7 drugs, so the estimate would swing a lot from one draw to the next.
- Five folds put each drug in the test set exactly once, and we report mean ± SD across folds (the brief asks for SD over repeated runs).

## D4. Cold-target split grouped by sequence-identity clusters, not by protein ID

- The processed Davis set used by EviDTI has 379 distinct wild-type kinases and no mutants. But kinases come in **paralog families**: 63% of Davis kinases have a paralog at ≥ 50% identity elsewhere in the dataset, and 25% have one at ≥ 70% (e.g. CDC2L1/CDC2L2 99%, PKA-Cα/Cβ 93%, JNK1/JNK3 91%, ERK1/ERK2 87%, CAMK2 isoforms 85%).
- With a naive "random proteins" target split, the median test kinase has a **49%-identical** relative in training, and 49% of test kinases have a ≥ 50% relative (17% have one at ≥ 70%). That is not a fully unseen target.
- We align all 71,631 sequence pairs (Smith-Waterman, BLOSUM62; identity = identical aligned residues / length of the shorter sequence) and merge kinases with ≥ 50% identity into one cluster (single linkage). That gives 227 clusters, the largest with 12 kinases. Whole clusters are held out together, so no test kinase has a training relative at ≥ 50% identity (median nearest identity 35%). See `outputs/figures/fig_target_leakage.png`.
- The naive split (`cold_target_random`) stays in as a control, so we can measure how much it overestimates generalisation.
- Why 50%: it sits at the median of the naive split's nearest-neighbour identity, and it still leaves 227 groups (largest 12 kinases, 3%) for balanced 5-fold CV. Single-linkage cluster sizes by threshold: 60% → 284 clusters (largest 7); 50% → 227 (12); 40% → 163 (34, 9%); 35% → 126 (42, 11%); 30% → 42 (one cluster holds 81% of kinases, so a 5-fold split is impossible). A 40% split is a possible stricter sensitivity analysis if GPU time allows.

## D5. Validation sets are drawn the same way as test sets

- In cold splits, the validation drugs/targets are also unseen. Model selection then faces the same shift as the final evaluation, so the best-epoch choice is not tuned to an easier setting.

## D6. A held-out "seen" test set inside each cold split (`test_id`)

- 10% of the training-side pairs are held out. The same model is scored on seen and unseen drugs/targets, which isolates the effect of novelty from fold-to-fold variation and enables the out-of-distribution (OOD) detection analysis.

## D7. Uncertainty decomposition uses the standard Dirichlet formulas

- total = H[E p]; aleatoric = E[H(p)], computed in closed form with digamma; epistemic = total − aleatoric (mutual information). We also report vacuity u = K/S, the paper's "uncertainty".
- The earlier draft (from Gemini) computed "aleatoric = entropy − K/S", which subtracts two incompatible quantities. We removed it.

## D8. Ask whether evidential uncertainty adds anything beyond the predicted probability

- In binary EDL, u and p are correlated. So every uncertainty analysis compares u against a non-evidential baseline, 1 − max p (risk–coverage AURC, error-detection AUROC).

## D9. Uncertainty-aware prioritisation via a Beta lower confidence bound

- In the binary case, the Dirichlet output is Beta(α1, α0). Ranking candidate pairs by its 10% quantile prefers pairs that are both likely and well-supported by evidence. This is our proposed screening rule, compared with ranking by probability (EviDTI's default).

## D10. Cross-modal attention dropped from scope

- The interim plan proposed residue–atom cross-attention. The drug 2D input in this codebase is a pooled MG-BERT vector, not atom tokens, so cross-attention would mean rebuilding the drug pipeline and re-running every arm.
- Once we found the evaluation leakage (D4), fixing the evaluation came first: a model gain measured on a leaky split would not be trustworthy anyway. Cross-attention is listed as future work.

## Code findings in the official repository (for discussion / Q&A)

- `davis_model.py`: the bond-angle graph branch (`bag_layers`) is computed in every layer but its output `edge_h` is never used. The "3D" drug signal reaching the classifier comes from atom/bond features and bond lengths only.
- `davis_solver.py`: a cosine LR scheduler is created but `scheduler.step()` is never called. The KL weight is a fixed `lam=0.1`, whereas the paper describes an annealed coefficient λ_t.
- The script prints metrics in the order acc, **recall, precision**, MCC, F1, AUROC, AUPR. Our September table had precision and recall swapped and labelled MCC as "specificity".
