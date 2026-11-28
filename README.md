# Similarity-controlled auditing of uncertainty in drug-target interaction prediction

Code, split definitions and per-pair predictions for the manuscript
*A Similarity-Controlled Framework for Auditing Uncertainty in Drug-Target Interaction Prediction*.
The study audits **EviDTI** (Zhao et al., *Nature Communications* 16:6915, 2025), an evidential
deep-learning model for drug-target interaction prediction, on the Davis kinase dataset. The work
began as a BMI5101 Group 13 project (NUS, AY2026/27 Sem 1).

The audit covers:

1. **Reproduction** on the official random split, plus differences between the code and the paper.
2. **Similarity-controlled evaluation:** conventional and sequence-clustered (50% identity) cold-target
   splits, compared on identical test kinases; random-pair and cold-drug splits as references.
3. **Uncertainty:** vacuity against a probability-based control for error ranking, target reliance, and
   detection of new compounds and kinases at three levels.
4. **Remedies:** temperature scaling, deep ensembles and familiarity features; ProtTrans against ESM-2.

The design decisions and the reasons behind them are in `docs/DECISIONS.md`.

## Folder layout

```
.
├── README.md                 this file
├── requirements.txt
├── docs/
│   └── DECISIONS.md          what we chose, and why
├── scripts/                  all code, numbered in run order
│   ├── config.py             paths shared by the CPU steps
│   ├── step1_make_splits.py  splits + sequence identity + leakage report        (CPU)
│   ├── step2_extract_esm2.py ESM-2 per-residue features                         (GPU, server)
│   ├── step3_train.py        train/evaluate one (encoder, split, fold, seed)    (GPU, server)
│   ├── step4_perm_test.py    shuffle protein or drug inputs at inference        (GPU, server)
│   ├── step5_analyze.py      main tables and figures                            (CPU)
│   ├── step6_extra_runs.py   seed spread, 5-seed ensemble, paper settings       (CPU)
│   ├── step7_baselines.py    drug-only / protein-only lookup, similarity gradient (CPU)
│   ├── step8_leakage_figure.py, step9_slide_figures.py                          (CPU)
│   ├── step10_uncertainty_extensions.py  temperature scaling, ensembles, novelty-aware risk (CPU)
│   ├── metrics_lib.py        metrics: calibration, uncertainty, risk–coverage, paired tests
│   ├── run_analysis.py       runs steps 5–9 in one command
│   └── server/               GPU-server (PBS) job scripts, run lists, evidence script
├── analysis/                 analyses, figures and tables of the manuscript
├── splits/                   the exact splits we used (index files) + identity matrix
└── outputs/
    ├── runs/                 one folder per training run (79): metrics.json, per-pair predictions
    ├── tables/               every number shown in the slides
    └── figures/
```

## Data (not included)

| What | Source |
|---|---|
| Davis feature files used by EviDTI: `davis_total_cid_unid.csv` (pairs, SMILES, sequences, labels), `davis_t_feature.npy` (ProtTrans), `davis_d_2D_features.npy` (MG-BERT), `davis_d_3d_feature.npy` (3D graphs) | Official EviDTI release on Zenodo: https://zenodo.org/records/14056305 (Davis folder) |
| Original measurements | Davis, M. I. et al. *Nat Biotechnol* 29, 1046–1051 (2011). 68 kinase inhibitors × 379 kinases, Kd binarised at pKd > 5 as in the EviDTI paper. 25,772 pairs after the official SMILES-length filter |
| ESM-2 650M weights | `fair-esm` (`esm2_t33_650M_UR50D`), downloaded automatically by step 2 |
| Model code | Official EviDTI repository: https://github.com/zhaoyanpeng208/EviDTI (Apache-2.0). Our GPU scripts import it unchanged |

For the CPU steps, put `davis_total_cid_unid.csv` in `data/davis/`.

## Reproduce

**Tables and figures from our saved runs (CPU, about 1 minute):**

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -I scripts/run_analysis.py      # writes outputs/tables, outputs/figures
```

**Splits (CPU, about 10 minutes; `splits/` already holds ours):**

```bash
.venv/bin/python -I scripts/step1_make_splits.py
```

**Training (GPU).** Steps 2–4 run inside the official EviDTI repository, with the Davis folder from Zenodo in `EviDTI/dataset/davis/`. On a GPU server with the PBS scheduler, copy this folder to `$W/code`. The job scripts expect the workspace at `/scratch/$(whoami)/evidti`; set `EVIDTI_IMG` to your PyTorch container image and put your own project code in the `#PBS -P` line of each `.pbs` file. Then:

```bash
qsub scripts/server/prep.pbs                                                    # ESM-2 features + 1-epoch smoke test
for c in 0 1 2 3; do qsub -v CHUNK=$c,NCHUNK=4,PAR=3 scripts/server/train_chunk.pbs; done                               # 36 main runs
for c in 0 1 2 3; do qsub -v CHUNK=$c,NCHUNK=4,PAR=3,MANIFEST=manifest_seeds.txt scripts/server/train_chunk.pbs; done  # 43 extra runs
qsub scripts/server/perm.pbs                                                    # permutation test
```

A single run outside PBS: `python step3_train.py --encoder prottrans --split_file splits/cold_target.json --fold 0 --seed 1 --epochs 30`. That takes about 75 minutes on one A40.

Compute: GPU server with NVIDIA A40 GPUs. 36 main runs, 43 extra runs (seeds, paper setting, ablation) and one permutation-test job, about 70 GPU-hours in total.

## Where the numbers come from

| Claim in the talk | File |
|---|---|
| Reproduction at the paper's settings (AUROC 0.927) | `outputs/tables/table_paper_setting.csv` |
| Performance on the four splits | `outputs/tables/table_main.csv`, `outputs/tables/table_ood.csv` |
| Seed spread (5 seeds) | `outputs/tables/table_seeds.csv` |
| Target leakage, identity to the closest training kinase | `splits/split_report.csv`, `outputs/tables/table_target_leakage.csv`, `table_identity_gradient.csv` |
| Shuffling drugs / proteins at test time | `outputs/tables/table_permutation.csv` |
| Branch ablation | `outputs/tables/table_ablation.csv` |
| Lookup baselines (drug-only, protein-only) | `outputs/tables/table_lookup_baselines.csv` |
| ESM-2 vs ProtTrans, paired bootstrap | `outputs/tables/table_paired_esm2_vs_prottrans.csv` |
| Temperature scaling, ensembles, novelty-aware risk | `outputs/tables/table_temperature_scaling.csv`, `table_ensemble.csv`, `table_novelty_uncertainty.csv` |
| Uncertainty ranking (top-k precision) | `outputs/tables/table_ranking.csv` |

Every per-pair prediction behind these tables is in `outputs/runs/<tag>/preds_test.csv`.

## Manuscript analyses

The scripts in `analysis/` work on the saved predictions (CPU). Run them from the repository root
after `scripts/run_analysis.py`; `make_figures.py` and the dataset statistics also need
`data/davis/davis_total_cid_unid.csv`. Outputs go to `analysis/derived_tables/` and
`analysis/figures/`.

```bash
python analysis/make_tables.py
python analysis/analyze_within_compound.py
python analysis/analyze_ablation_ladder.py
python analysis/analyze_kinase_level.py
python analysis/analyze_operating_points.py
python analysis/analyze_matched_coverage.py
python analysis/analyze_paired_designs.py
python analysis/analyze_paired_error.py
python analysis/make_figures.py
python analysis/make_supporting_tables.py
```

| Result in the manuscript | Script |
|---|---|
| Same test kinases under both cold-target designs | `analysis/analyze_paired_designs.py` |
| Error ranking, vacuity against the probability control | `analysis/analyze_paired_error.py` |
| Novelty detection at pair, within-compound and kinase level | `analysis/analyze_paired_designs.py` |
| Target reliance and ablation ladder | `analysis/analyze_kinase_level.py` |
| Familiarity models, risk at coverage, precision at k | `analysis/analyze_paired_designs.py` |
| Figures 1 to 6 and the table-of-contents graphic | `analysis/make_figures.py` |
| Supporting Information tables | `analysis/make_supporting_tables.py` |

## Acknowledgement

Model code, Davis features and the original training loop come from the official EviDTI repository (Apache-2.0).
