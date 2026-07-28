from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


METHODS = {
    "lightgcn",
    "siurec_lite",
    "neighbor_residual",
    "pn_relation",
    "pn_siurec",
}
SETTINGS = {"low", "medium", "high"}
DATA_SEEDS = {3101, 3102, 3103, 3104, 3105}
TRAIN_SEEDS = {2024, 2025, 2026}
METRICS = {
    "recall",
    "ndcg",
    "coverage",
    "tail_exposure",
    "pref_jsd_observed",
    "pref_jsd_clean",
    "neighbor_retention",
    "false_neighbor_rate",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"verification failed: {message}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate V2 completeness, uniqueness, and metric bounds"
    )
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()

    data = pd.concat([pd.read_csv(path) for path in args.files], ignore_index=True)
    required_columns = {
        "setting",
        "method",
        "data_seed",
        "train_seed",
    } | METRICS
    require(required_columns <= set(data.columns), "result columns are incomplete")
    require(set(data["setting"]) == SETTINGS, "low, medium, and high settings are required")
    require(set(data["method"]) == METHODS, "all five methods are required")
    require(set(data["data_seed"]) == DATA_SEEDS, "five graph seeds are required")
    require(set(data["train_seed"]) == TRAIN_SEEDS, "three training seeds are required")
    key = ["setting", "method", "data_seed", "train_seed"]
    require(not data.duplicated(key).any(), "duplicate runs found")
    expected = len(SETTINGS) * len(METHODS) * len(DATA_SEEDS) * len(TRAIN_SEEDS)
    require(len(data) == expected, f"expected exactly {expected} runs")

    observed = set(map(tuple, data[key].itertuples(index=False, name=None)))
    expected_keys = {
        (setting, method, data_seed, train_seed)
        for setting in SETTINGS
        for method in METHODS
        for data_seed in DATA_SEEDS
        for train_seed in TRAIN_SEEDS
    }
    require(observed == expected_keys, "one or more factorial combinations are missing")

    metric_values = data[sorted(METRICS)].to_numpy(dtype=float)
    require(np.isfinite(metric_values).all(), "metrics contain NaN or infinity")
    require(((metric_values >= 0.0) & (metric_values <= 1.0)).all(), "metrics leave [0, 1]")

    print(
        f"verification passed: {expected} runs are complete, unique, finite, and bounded"
    )


if __name__ == "__main__":
    main()
