from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch

from .config import ExperimentConfig


@dataclass(slots=True)
class StressDataset:
    train_pairs: np.ndarray
    val_items: list[list[int]]
    test_items: list[list[int]]
    user_train_items: list[set[int]]
    item_topics: np.ndarray
    clean_user_preferences: np.ndarray
    observed_user_preferences: np.ndarray
    interactions_per_user: np.ndarray
    reliability_gate: np.ndarray
    item_degree: np.ndarray
    neighbor_index: np.ndarray
    neighbor_similarity: np.ndarray


def _normalise_rows(values: np.ndarray) -> np.ndarray:
    sums = values.sum(axis=1, keepdims=True)
    return values / np.clip(sums, 1e-12, None)


def _sample_without_seen(
    rng: np.random.Generator,
    candidates: np.ndarray,
    count: int,
    seen: set[int],
) -> list[int]:
    available = np.array([item for item in candidates if int(item) not in seen], dtype=np.int64)
    if len(available) < count:
        raise ValueError(
            f"Not enough unseen candidate items: requested {count}, available {len(available)}"
        )
    chosen = rng.choice(available, size=count, replace=False)
    return [int(item) for item in chosen]


def _build_preferences(cfg: ExperimentConfig, rng: np.random.Generator) -> np.ndarray:
    preferences = np.zeros((cfg.n_users, cfg.n_topics), dtype=np.float32)
    for user in range(cfg.n_users):
        if rng.random() < cfg.single_interest_ratio:
            count = 1
        else:
            count = int(rng.integers(2, 4))
        topics = rng.choice(cfg.n_topics, size=count, replace=False)
        weights = rng.dirichlet(np.ones(count) * 1.6)
        preferences[user, topics] = weights
    return preferences


def _reliable_neighbors(
    preference: np.ndarray,
    interactions_per_user: np.ndarray,
    k: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    norm = preference / np.clip(np.linalg.norm(preference, axis=1, keepdims=True), 1e-12, None)
    cosine = norm @ norm.T
    evidence = np.minimum.outer(interactions_per_user, interactions_per_user)
    shrink = evidence / (evidence + 8.0)
    similarity = cosine * shrink
    np.fill_diagonal(similarity, -1.0)

    top = np.argpartition(-similarity, kth=min(k, similarity.shape[1] - 1), axis=1)[:, :k]
    top_sets = [set(row.tolist()) for row in top]
    neighbors = np.full((preference.shape[0], k), -1, dtype=np.int64)
    weights = np.zeros((preference.shape[0], k), dtype=np.float32)

    for user in range(preference.shape[0]):
        mutual = [
            other
            for other in top[user]
            if user in top_sets[int(other)] and similarity[user, other] >= threshold
        ]
        mutual.sort(key=lambda other: similarity[user, other], reverse=True)
        for pos, other in enumerate(mutual[:k]):
            neighbors[user, pos] = int(other)
            weights[user, pos] = float(similarity[user, other])

    return neighbors, weights


def generate_stress_dataset(cfg: ExperimentConfig) -> StressDataset:
    rng = np.random.default_rng(cfg.seed_data)
    item_topics = np.repeat(np.arange(cfg.n_topics), cfg.n_items // cfg.n_topics)
    if len(item_topics) < cfg.n_items:
        item_topics = np.concatenate(
            [item_topics, rng.integers(0, cfg.n_topics, cfg.n_items - len(item_topics))]
        )
    rng.shuffle(item_topics)

    items_by_topic = [np.where(item_topics == topic)[0] for topic in range(cfg.n_topics)]
    hub_count = max(cfg.n_topics * 2, int(cfg.n_items * 0.025))
    hub_items = rng.choice(cfg.n_items, size=hub_count, replace=False)

    clean_preferences = _build_preferences(cfg, rng)
    train_pairs: list[tuple[int, int]] = []
    val_items: list[list[int]] = []
    test_items: list[list[int]] = []
    user_train_items: list[set[int]] = []
    observed_counts = np.zeros((cfg.n_users, cfg.n_topics), dtype=np.float32)

    for user in range(cfg.n_users):
        seen: set[int] = set()
        user_pairs: list[int] = []
        preferred_topics = np.flatnonzero(clean_preferences[user] > 0)
        preferred_weights = clean_preferences[user, preferred_topics]
        preferred_weights = preferred_weights / preferred_weights.sum()

        train_count = int(
            rng.integers(
                cfg.train_per_user - cfg.train_count_jitter,
                cfg.train_per_user + cfg.train_count_jitter + 1,
            )
        )
        for _ in range(train_count):
            draw = rng.random()
            if draw < cfg.noise_rate:
                item = int(rng.integers(cfg.n_items))
            elif draw < cfg.noise_rate + cfg.hub_rate:
                item = int(rng.choice(hub_items))
            else:
                topic = int(rng.choice(preferred_topics, p=preferred_weights))
                item = int(rng.choice(items_by_topic[topic]))
            tries = 0
            while item in seen and tries < 20:
                item = int(rng.integers(cfg.n_items))
                tries += 1
            seen.add(item)
            user_pairs.append(item)
            observed_counts[user, item_topics[item]] += 1
            train_pairs.append((user, item))

        clean_candidates = np.concatenate([items_by_topic[t] for t in preferred_topics])
        val = _sample_without_seen(rng, clean_candidates, cfg.val_per_user, seen)
        seen.update(val)
        test = _sample_without_seen(rng, clean_candidates, cfg.test_per_user, seen)
        val_items.append(val)
        test_items.append(test)
        user_train_items.append(set(user_pairs))

    observed_preferences = _normalise_rows(observed_counts + 0.35)
    interactions = observed_counts.sum(axis=1)
    entropy = -np.sum(
        observed_preferences * np.log(np.clip(observed_preferences, 1e-12, None)),
        axis=1,
    ) / np.log(cfg.n_topics)
    concentration = 1.0 - entropy
    raw_reliability = (interactions / (interactions + 8.0)) * (0.5 + 0.5 * concentration)
    reliability_gate = raw_reliability / np.clip(raw_reliability.mean(), 1e-12, None)
    reliability_gate = np.clip(reliability_gate, 0.5, 1.5).astype(np.float32)
    neighbors, neighbor_similarity = _reliable_neighbors(
        observed_preferences,
        interactions,
        cfg.neighbor_k,
        cfg.neighbor_threshold,
    )

    item_degree = np.zeros(cfg.n_items, dtype=np.int64)
    for _, item in train_pairs:
        item_degree[item] += 1

    return StressDataset(
        train_pairs=np.asarray(train_pairs, dtype=np.int64),
        val_items=val_items,
        test_items=test_items,
        user_train_items=user_train_items,
        item_topics=item_topics.astype(np.int64),
        clean_user_preferences=clean_preferences,
        observed_user_preferences=observed_preferences,
        interactions_per_user=interactions.astype(np.float32),
        reliability_gate=reliability_gate,
        item_degree=item_degree,
        neighbor_index=neighbors,
        neighbor_similarity=neighbor_similarity,
    )


def build_normalised_graph(
    train_pairs: np.ndarray,
    n_users: int,
    n_items: int,
    device: torch.device,
) -> torch.Tensor:
    users = torch.as_tensor(train_pairs[:, 0], dtype=torch.long)
    items = torch.as_tensor(train_pairs[:, 1] + n_users, dtype=torch.long)
    rows = torch.cat([users, items])
    cols = torch.cat([items, users])
    values = torch.ones(rows.numel(), dtype=torch.float32)

    degree = torch.zeros(n_users + n_items, dtype=torch.float32)
    degree.scatter_add_(0, rows, values)
    inv_sqrt = degree.clamp_min(1).pow(-0.5)
    norm_values = inv_sqrt[rows] * values * inv_sqrt[cols]
    graph = torch.sparse_coo_tensor(
        torch.stack([rows, cols]),
        norm_values,
        size=(n_users + n_items, n_users + n_items),
        check_invariants=True,
    )
    return graph.coalesce().to(device)


def sample_bpr_batch(
    dataset: StressDataset,
    batch_size: int,
    n_items: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = rng.integers(0, len(dataset.train_pairs), size=batch_size)
    batch = dataset.train_pairs[indices]
    users = batch[:, 0]
    positives = batch[:, 1]
    negatives = rng.integers(0, n_items, size=batch_size)

    for idx, user in enumerate(users):
        tries = 0
        while int(negatives[idx]) in dataset.user_train_items[int(user)] and tries < 30:
            negatives[idx] = rng.integers(0, n_items)
            tries += 1
        if int(negatives[idx]) in dataset.user_train_items[int(user)]:
            unseen = np.setdiff1d(
                np.arange(n_items, dtype=np.int64),
                np.fromiter(dataset.user_train_items[int(user)], dtype=np.int64),
                assume_unique=False,
            )
            if len(unseen) == 0:
                raise ValueError(f"User {int(user)} has interacted with every item")
            negatives[idx] = rng.choice(unseen)
    return users, positives, negatives
