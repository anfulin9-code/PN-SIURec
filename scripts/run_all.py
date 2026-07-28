from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


COMMANDS = [
    [sys.executable, str(ROOT / "run_experiment.py"), "--config", str(ROOT / "configs/stress_low.yaml")],
    [sys.executable, str(ROOT / "run_experiment.py"), "--config", str(ROOT / "configs/stress_medium.yaml")],
    [sys.executable, str(ROOT / "run_experiment.py"), "--config", str(ROOT / "configs/stress_high.yaml")],
    [
        sys.executable,
        str(ROOT / "scripts/summarize_results.py"),
        str(ROOT / "results/raw/low_runs.csv"),
        str(ROOT / "results/raw/medium_runs.csv"),
        str(ROOT / "results/raw/high_runs.csv"),
        "--output",
        str(ROOT / "results/summary.csv"),
    ],
    [
        sys.executable,
        str(ROOT / "scripts/verify_results.py"),
        str(ROOT / "results/raw/low_runs.csv"),
        str(ROOT / "results/raw/medium_runs.csv"),
        str(ROOT / "results/raw/high_runs.csv"),
    ],
]


for command in COMMANDS:
    subprocess.run(command, check=True, cwd=ROOT)
