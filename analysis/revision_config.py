from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT / "private_inputs"
DB_URI = os.getenv("NBA_DB_URI", "")

BASELINE_FILE = ROOT / "baseline_predictions.csv"
MC_AVERAGED_FILE = ROOT / "mc_predictions_run_average.csv"
MC_RUN_FILES = [
    ROOT / "mc_run_1.csv",
    ROOT / "mc_run_2.csv",
    ROOT / "mc_run_3.csv",
]
SCHEDULE_CSV = ROOT / "schedule.csv"
SCHEDULE_SQL_CANDIDATES = []
OUTPUT_DIR = REPO_ROOT / "analysis_outputs"
BOOTSTRAP_REPETITIONS = 1000
RANDOM_SEED = 20260720
