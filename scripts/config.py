"""Paths shared by the CPU-side scripts (steps 1 and 5-10).

The GPU steps (2-4) run inside the official EviDTI repository on the GPU server and use that repo's
relative paths instead; see scripts/server/."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "davis"  # Davis files from Zenodo (local only, not uploaded)
DAVIS_CSV = DATA_DIR / "davis_total_cid_unid.csv"  # the only data file the CPU steps need
SPLITS_DIR = ROOT / "splits"  # step 1 output: split index files + identity matrix

OUTPUT_DIR = ROOT / "outputs"
RUNS_DIR = OUTPUT_DIR / "runs"  # one folder per training run, copied back from the server
TABLES_DIR = OUTPUT_DIR / "tables"  # every number in the slides comes from here
FIGURES_DIR = OUTPUT_DIR / "figures"

SPLITS = ["random", "cold_target_random", "cold_target", "cold_drug"]
ENCODERS = ["prottrans", "esm2"]
