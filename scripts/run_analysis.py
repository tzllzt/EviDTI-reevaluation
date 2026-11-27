"""Run every CPU analysis step on the runs in outputs/runs/ (about 1 minute).

Usage:  .venv/bin/python scripts/run_analysis.py [step ...]   (no step = steps 5-10)
Step 1 (splits) is run once and its output is already in splits/; steps 2-4 run on the GPU server."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import step5_analyze  # noqa: E402
import step6_extra_runs  # noqa: E402
import step7_baselines  # noqa: E402
import step8_leakage_figure  # noqa: E402
import step9_slide_figures  # noqa: E402
import step10_uncertainty_extensions  # noqa: E402

STEPS = {
    "5": ("Main tables and figures (seed-1 runs)", step5_analyze.main),
    "6": ("Extra runs: seed spread, 5-seed ensemble, paper settings", step6_extra_runs.main),
    "7": ("Lookup baselines and similarity gradient", step7_baselines.main),
    "8": ("Target-leakage figure", step8_leakage_figure.main),
    "9": ("Slide figures", step9_slide_figures.main),
    "10": ("Uncertainty extensions: temperature scaling, novelty-aware risk", step10_uncertainty_extensions.main),
}


def main(selected):
    for step in selected or STEPS:
        title, run = STEPS[step]
        print(f"\n=== Step {step}: {title} ===")
        sys.argv = sys.argv[:1]          # each step parses its own (default) arguments
        run()


if __name__ == "__main__":
    main(sys.argv[1:])
