from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


METRICS = [
    "recall",
    "ndcg",
    "coverage",
    "tail_exposure",
    "pref_jsd_observed",
    "pref_jsd_clean",
    "neighbor_retention",
    "false_neighbor_rate",
]

COMPARISONS = [
    ("pn_siurec", "siurec_lite"),
    ("pn_siurec", "neighbor_residual"),
    ("pn_siurec", "pn_relation"),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hierarchically summarise runs and test paired graph-level differences"
    )
    parser.add_argument("files", nargs="+", help="CSV files produced by run_experiment.py")
    parser.add_argument("--output", default="results/summary.csv")
    parser.add_argument(
        "--by-data-seed-output", default="results/summary_by_data_seed.csv"
    )
    parser.add_argument("--statistics-output", default="results/paired_statistics.csv")
    args = parser.parse_args()

    data = pd.concat([pd.read_csv(path) for path in args.files], ignore_index=True)
    missing = set(METRICS + ["setting", "method", "data_seed", "train_seed"]) - set(
        data.columns
    )
    if missing:
        raise SystemExit(f"missing result columns: {sorted(missing)}")

    # Training repetitions are first averaged within each independently generated graph.
    # Statistical inference then treats data_seed, not every optimiser run, as the unit.
    by_data_seed = (
        data.groupby(["setting", "method", "data_seed"], as_index=False)[METRICS]
        .mean()
        .sort_values(["setting", "method", "data_seed"])
    )

    summary = by_data_seed.groupby(["setting", "method"])[METRICS].agg(
        ["mean", "std"]
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()

    statistics_rows: list[dict[str, object]] = []
    for setting in sorted(by_data_seed["setting"].unique()):
        setting_frame = by_data_seed[by_data_seed["setting"] == setting]
        for treatment, baseline in COMPARISONS:
            left = setting_frame[setting_frame["method"] == treatment].set_index(
                "data_seed"
            )
            right = setting_frame[setting_frame["method"] == baseline].set_index(
                "data_seed"
            )
            common = left.index.intersection(right.index).sort_values()
            if len(common) < 2:
                continue
            for metric in METRICS:
                treatment_values = left.loc[common, metric].to_numpy(dtype=float)
                baseline_values = right.loc[common, metric].to_numpy(dtype=float)
                differences = treatment_values - baseline_values
                n = len(differences)
                mean_difference = float(differences.mean())
                standard_error = float(stats.sem(differences))
                critical = float(stats.t.ppf(0.975, df=n - 1))
                ci_low = mean_difference - critical * standard_error
                ci_high = mean_difference + critical * standard_error
                baseline_mean = float(baseline_values.mean())
                relative_change = (
                    100.0 * mean_difference / baseline_mean
                    if abs(baseline_mean) > 1e-12
                    else np.nan
                )
                statistics_rows.append(
                    {
                        "setting": setting,
                        "treatment": treatment,
                        "baseline": baseline,
                        "metric": metric,
                        "n_data_seeds": n,
                        "treatment_mean": float(treatment_values.mean()),
                        "baseline_mean": baseline_mean,
                        "mean_difference": mean_difference,
                        "relative_change_percent": relative_change,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "paired_t_pvalue": float(
                            stats.ttest_rel(treatment_values, baseline_values).pvalue
                        ),
                        "positive_graphs": int((differences > 0).sum()),
                        "negative_graphs": int((differences < 0).sum()),
                    }
                )

    statistics = pd.DataFrame(statistics_rows)
    statistics["holm_pvalue"] = np.nan
    for _, indexes in statistics.groupby(
        ["setting", "treatment", "baseline"]
    ).groups.items():
        indexes = list(indexes)
        ordered = sorted(indexes, key=lambda idx: statistics.loc[idx, "paired_t_pvalue"])
        adjusted: dict[int, float] = {}
        running = 0.0
        count = len(ordered)
        for rank, idx in enumerate(ordered):
            value = min(1.0, (count - rank) * statistics.loc[idx, "paired_t_pvalue"])
            running = max(running, value)
            adjusted[idx] = running
        for idx, value in adjusted.items():
            statistics.loc[idx, "holm_pvalue"] = value

    outputs = {
        Path(args.by_data_seed_output): by_data_seed,
        Path(args.output): summary,
        Path(args.statistics_output): statistics,
    }
    for path, frame in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        print(f"saved: {path}")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
