from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class ExperimentConfig:
    name: str
    seed_data: int
    n_users: int
    n_items: int
    n_topics: int
    train_per_user: int
    train_count_jitter: int
    val_per_user: int
    test_per_user: int
    noise_rate: float
    hub_rate: float
    single_interest_ratio: float
    embedding_dim: int
    n_layers: int
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    eval_every: int
    topk: int
    neighbor_k: int
    neighbor_threshold: float
    false_neighbor_threshold: float
    uniformity_weight: float
    pn_weight: float
    item_uniformity_weight: float
    residual_beta: float
    margin_pos: float
    margin_sep: float
    temperature: float
    pair_sample_size: int

    def __post_init__(self) -> None:
        positive_integers = {
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_topics": self.n_topics,
            "train_per_user": self.train_per_user,
            "val_per_user": self.val_per_user,
            "test_per_user": self.test_per_user,
            "embedding_dim": self.embedding_dim,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "eval_every": self.eval_every,
            "topk": self.topk,
            "neighbor_k": self.neighbor_k,
            "pair_sample_size": self.pair_sample_size,
        }
        invalid = sorted(name for name, value in positive_integers.items() if value <= 0)
        if invalid:
            raise ValueError(f"Configuration values must be positive: {invalid}")
        if self.n_layers < 0:
            raise ValueError("n_layers must be non-negative")
        if self.train_count_jitter < 0:
            raise ValueError("train_count_jitter must be non-negative")
        if self.train_per_user - self.train_count_jitter < 2:
            raise ValueError("minimum train interactions per user must be at least two")
        if self.n_topics > self.n_items:
            raise ValueError("n_topics cannot exceed n_items")
        if self.neighbor_k >= self.n_users:
            raise ValueError("neighbor_k must be smaller than n_users")
        if self.topk > self.n_items:
            raise ValueError("topk cannot exceed n_items")
        probabilities = {
            "noise_rate": self.noise_rate,
            "hub_rate": self.hub_rate,
            "single_interest_ratio": self.single_interest_ratio,
        }
        invalid_probabilities = sorted(
            name for name, value in probabilities.items() if not 0.0 <= value <= 1.0
        )
        if invalid_probabilities:
            raise ValueError(
                f"Configuration probabilities must be in [0, 1]: {invalid_probabilities}"
            )
        if self.noise_rate + self.hub_rate > 1.0:
            raise ValueError("noise_rate + hub_rate cannot exceed 1")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        allowed = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"Unknown configuration fields: {unknown}")
        return cls(**data)
