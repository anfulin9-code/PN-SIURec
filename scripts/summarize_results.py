from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", help="CSV files produced by run_experiment.py")
    parser.add_argument("--output", default="results/summary.csv")
    args = parser.parse_args()

    frames = [pd.read_csv(path) for path in args.files]
    data = pd.concat(frames, ignore_index=True)
    metric_columns = [
        "recall",
        "ndcg",
        "coverage",
        "tail_exposure",
        "pref_jsd",
        "neighbor_retention",
        "false_neighbor_rate",
    ]
    summary = data.groupby(["setting", "method"])[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)
    print(summary.round(4))
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
