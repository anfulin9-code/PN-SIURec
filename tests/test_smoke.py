from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from pn_siurec.config import ExperimentConfig
from pn_siurec.data import generate_stress_dataset
from pn_siurec.losses import separation_loss
from pn_siurec.trainer import train_one


ROOT = Path(__file__).resolve().parents[1]


def tiny_config() -> ExperimentConfig:
    base = ExperimentConfig.from_yaml(ROOT / "configs" / "stress_high.yaml")
    return replace(
        base,
        name="tiny",
        n_users=24,
        n_items=80,
        n_topics=4,
        train_per_user=4,
        train_count_jitter=1,
        val_per_user=2,
        test_per_user=2,
        embedding_dim=8,
        n_layers=1,
        epochs=2,
        batch_size=32,
        eval_every=1,
        topk=5,
        neighbor_k=3,
        pair_sample_size=64,
    )


def test_dataset_generation_and_split_isolation() -> None:
    cfg = tiny_config()
    dataset = generate_stress_dataset(cfg)
    counts = np.bincount(dataset.train_pairs[:, 0], minlength=cfg.n_users)
    assert counts.min() >= cfg.train_per_user - cfg.train_count_jitter
    assert counts.max() <= cfg.train_per_user + cfg.train_count_jitter
    assert np.unique(counts).size > 1
    assert len(dataset.test_items) == cfg.n_users
    assert dataset.neighbor_index.shape == (cfg.n_users, cfg.neighbor_k)
    assert dataset.interactions_per_user.shape == (cfg.n_users,)
    assert dataset.reliability_gate.shape == (cfg.n_users,)
    assert np.ptp(dataset.reliability_gate) > 0

    for user in range(cfg.n_users):
        train = dataset.user_train_items[user]
        validation = set(dataset.val_items[user])
        test = set(dataset.test_items[user])
        assert train.isdisjoint(validation)
        assert train.isdisjoint(test)
        assert validation.isdisjoint(test)

        for neighbour in dataset.neighbor_index[user]:
            if neighbour >= 0:
                assert neighbour != user
                assert user in dataset.neighbor_index[int(neighbour)]


def test_invalid_config_is_rejected() -> None:
    cfg = tiny_config()
    with pytest.raises(ValueError, match="neighbor_k"):
        replace(cfg, neighbor_k=cfg.n_users)


def test_separation_skips_anchors_without_low_preference_candidates() -> None:
    embedding = torch.randn(4, 6)
    preference_similarity = torch.ones(4, 4)
    neighbor_index = torch.tensor(
        [[1, -1], [0, -1], [3, -1], [2, -1]],
        dtype=torch.long,
    )
    loss = separation_loss(
        embedding,
        preference_similarity,
        neighbor_index,
        low_similarity_threshold=0.4,
        margin=0.15,
        temperature=0.2,
        candidate_size=8,
    )
    assert loss.item() == 0.0


@pytest.mark.parametrize(
    "method",
    [
        "lightgcn",
        "siurec_lite",
        "neighbor_residual",
        "pn_relation",
        "pn_siurec",
    ],
)
def test_all_methods_complete_tiny_training(method: str) -> None:
    cfg = tiny_config()
    dataset = generate_stress_dataset(cfg)
    result = train_one(cfg, dataset, method, seed=2024, device=torch.device("cpu"))
    assert result.method == method
    values = np.asarray(list(result.metrics.to_dict().values()), dtype=float)
    assert np.isfinite(values).all()
    assert ((values >= 0.0) & (values <= 1.0)).all()
