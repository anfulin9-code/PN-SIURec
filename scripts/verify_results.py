from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


METHODS = {"lightgcn", "siurec_lite", "neighbor_smooth", "pn_siurec"}
SEEDS = {2024, 2025, 2026, 2027, 2028}
METRICS = {
    "recall",
    "ndcg",
    "coverage",
    "tail_exposure",
    "pref_jsd",
    "neighbor_retention",
    "false_neighbor_rate",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"verification failed: {message}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate completeness, bounds, and preregistered PN-Stress trends"
    )
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()

    frames = [pd.read_csv(path) for path in args.files]
    data = pd.concat(frames, ignore_index=True)
    required_columns = {"setting", "method", "seed"} | METRICS
    require(required_columns <= set(data.columns), "result columns are incomplete")
    require(set(data["setting"]) == {"medium", "high"}, "both settings are required")
    require(set(data["method"]) == METHODS, "all four methods are required")
    require(set(data["seed"]) == SEEDS, "seeds must be 2024 through 2028")
    require(not data.duplicated(["setting", "method", "seed"]).any(), "duplicate runs found")
    require(len(data) == 2 * len(METHODS) * len(SEEDS), "expected exactly 40 runs")

    metric_values = data[sorted(METRICS)].to_numpy(dtype=float)
    require(np.isfinite(metric_values).all(), "metrics contain NaN or infinity")
    require(((metric_values >= 0.0) & (metric_values <= 1.0)).all(), "metrics leave [0, 1]")

    means = data.groupby(["setting", "method"])[sorted(METRICS)].mean()
    high = means.loc["high"]
    require(
        high.loc["pn_siurec", "recall"] > high.loc["siurec_lite", "recall"],
        "high-stress PN-SIURec recall did not exceed SIURec-Lite",
    )
    require(
        high.loc["pn_siurec", "ndcg"] > high.loc["siurec_lite", "ndcg"],
        "high-stress PN-SIURec NDCG did not exceed SIURec-Lite",
    )
    require(
        high.loc["pn_siurec", "neighbor_retention"]
        > high.loc["siurec_lite", "neighbor_retention"],
        "high-stress neighbourhood retention did not improve",
    )
    require(
        high.loc["pn_siurec", "false_neighbor_rate"]
        < high.loc["siurec_lite", "false_neighbor_rate"],
        "high-stress false-neighbour rate did not decrease",
    )
    require(
        high.loc["pn_siurec", "coverage"] > high.loc["neighbor_smooth", "coverage"],
        "item-side regularisation did not recover coverage over NeighborSmooth",
    )
    require(
        high.loc["pn_siurec", "tail_exposure"]
        > high.loc["neighbor_smooth", "tail_exposure"],
        "item-side regularisation did not recover tail exposure over NeighborSmooth",
    )

    print("verification passed: 40 runs are complete and all preregistered trends hold")


if __name__ == "__main__":
    main()
