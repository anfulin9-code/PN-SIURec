from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import platform
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy
import torch
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pn_siurec.config import ExperimentConfig
from pn_siurec.data import generate_stress_dataset
from pn_siurec.trainer import train_one
from pn_siurec.utils import ensure_dir


METHODS = [
    "lightgcn",
    "siurec_lite",
    "neighbor_residual",
    "pn_relation",
    "pn_siurec",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the PN-SIURec controlled pre-study")
    parser.add_argument("--config", required=True, help="YAML configuration file")
    parser.add_argument("--method", choices=METHODS + ["all"], default="all")
    parser.add_argument(
        "--data-seeds",
        nargs="+",
        type=int,
        default=[3101, 3102, 3103, 3104, 3105],
        help="independent synthetic graph seeds",
    )
    parser.add_argument(
        "--train-seeds",
        nargs="+",
        type=int,
        default=[2024, 2025, 2026],
        help="optimisation seeds repeated within each graph",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="results/raw")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)
    methods = METHODS if args.method == "all" else [args.method]
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available in this PyTorch environment")
    device = torch.device(args.device)
    output = ensure_dir(args.output)
    config_path = Path(args.config).resolve()
    try:
        config_label = config_path.relative_to(ROOT).as_posix()
    except ValueError:
        config_label = config_path.name

    metadata = {
        "config": asdict(cfg),
        "config_path": config_label,
        "methods": methods,
        "data_seeds": args.data_seeds,
        "train_seeds": args.train_seeds,
        "device": str(device),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyyaml": yaml.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
        },
    }
    metadata_path = output / f"{cfg.name}_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    rows: list[dict[str, object]] = []
    for data_seed in args.data_seeds:
        seeded_cfg = replace(cfg, seed_data=data_seed)
        dataset = generate_stress_dataset(seeded_cfg)
        for method in methods:
            for train_seed in args.train_seeds:
                print(
                    f"[{cfg.name}] data_seed={data_seed}, {method}, train_seed={train_seed}",
                    flush=True,
                )
                result = train_one(seeded_cfg, dataset, method, train_seed, device)
                row: dict[str, object] = {
                    "setting": cfg.name,
                    "method": result.method,
                    "data_seed": data_seed,
                    "train_seed": result.seed,
                    **result.metrics.to_dict(),
                }
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)

    frame = pd.DataFrame(rows)
    result_path = output / f"{cfg.name}_runs.csv"
    frame.to_csv(result_path, index=False)
    print(f"saved: {metadata_path}")
    print(f"saved: {result_path}")


if __name__ == "__main__":
    main()
