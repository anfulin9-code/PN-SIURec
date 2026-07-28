from __future__ import annotations

from dataclasses import dataclass, asdict
import math

import numpy as np
import torch
import torch.nn.functional as F

from .data import StressDataset


@dataclass(slots=True)
class Metrics:
    recall: float
    ndcg: float
    coverage: float
    tail_exposure: float
    pref_jsd_observed: float
    pref_jsd_clean: float
    neighbor_retention: float
    false_neighbor_rate: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = p / np.clip(p.sum(), 1e-12, None)
    q = q / np.clip(q.sum(), 1e-12, None)
    m = 0.5 * (p + q)
    ratio_pm = np.divide(p, m, out=np.ones_like(p), where=m > 0)
    ratio_qm = np.divide(q, m, out=np.ones_like(q), where=m > 0)
    kl_pm = np.sum(np.where(p > 0, p * np.log(np.clip(ratio_pm, 1e-12, None)), 0.0))
    kl_qm = np.sum(np.where(q > 0, q * np.log(np.clip(ratio_qm, 1e-12, None)), 0.0))
    return float(0.5 * (kl_pm + kl_qm))


def evaluate(
    user_embedding: torch.Tensor,
    item_embedding: torch.Tensor,
    dataset: StressDataset,
    topk: int,
    split: str = "test",
    neighbor_k: int = 10,
    false_neighbor_metric_threshold: float = 0.50,
) -> Metrics:
    if split not in {"val", "test"}:
        raise ValueError(f"Unsupported evaluation split: {split}")
    mechanism_k = min(neighbor_k, user_embedding.shape[0] - 1)
    if mechanism_k <= 0:
        raise ValueError("At least two users are required for neighbourhood metrics")
    # BPR is trained with dot products, so ranking uses the same score function.
    # Cosine-normalised embeddings are used only for neighbourhood diagnostics.
    scores = user_embedding @ item_embedding.T
    for user, seen in enumerate(dataset.user_train_items):
        if seen:
            scores[user, torch.tensor(sorted(seen), device=scores.device)] = -1e9
        if split == "test" and dataset.val_items[user]:
            scores[user, torch.tensor(dataset.val_items[user], device=scores.device)] = -1e9

    ranking = scores.topk(topk, dim=1).indices.cpu().numpy()
    targets = dataset.test_items if split == "test" else dataset.val_items
    recalls: list[float] = []
    ndcgs: list[float] = []
    recommended = set()
    topic_distributions: list[np.ndarray] = []

    for user, row in enumerate(ranking):
        target = set(targets[user])
        hits = [1 if int(item) in target else 0 for item in row]
        recalls.append(sum(hits) / max(1, len(target)))
        dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
        ideal_hits = min(len(target), topk)
        idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
        ndcgs.append(dcg / idcg if idcg else 0.0)
        recommended.update(int(item) for item in row)
        counts = np.bincount(dataset.item_topics[row], minlength=dataset.clean_user_preferences.shape[1])
        topic_distributions.append(counts.astype(np.float64))

    degree_order = np.argsort(dataset.item_degree)
    tail_count = max(1, int(0.2 * len(degree_order)))
    tail = set(int(item) for item in degree_order[:tail_count])
    tail_count = sum(int(item) in tail for row in ranking for item in row)
    exposure = tail_count / ranking.size

    observed_jsd_values = [
        _jsd(topic_distributions[user], dataset.observed_user_preferences[user])
        for user in range(len(topic_distributions))
    ]
    clean_jsd_values = [
        _jsd(topic_distributions[user], dataset.clean_user_preferences[user])
        for user in range(len(topic_distributions))
    ]

    preference = torch.as_tensor(dataset.observed_user_preferences, dtype=torch.float32)
    preference = F.normalize(preference, dim=1)
    pref_similarity = (preference @ preference.T).numpy()
    normalised_users = F.normalize(user_embedding, dim=1)
    embedding_similarity = (normalised_users @ normalised_users.T).cpu().numpy()
    np.fill_diagonal(embedding_similarity, -np.inf)
    nearest = np.argpartition(
        -embedding_similarity,
        kth=mechanism_k - 1,
        axis=1,
    )[:, :mechanism_k]

    retention_values: list[float] = []
    false_values: list[float] = []
    for user in range(len(nearest)):
        reliable = set(int(v) for v in dataset.neighbor_index[user] if v >= 0)
        current = set(int(v) for v in nearest[user])
        retention_values.append(
            len(reliable & current) / max(1, min(mechanism_k, len(reliable)))
        )
        false_values.append(
            sum(
                pref_similarity[user, other] < false_neighbor_metric_threshold
                for other in current
            )
            / max(1, len(current))
        )

    return Metrics(
        recall=float(np.mean(recalls)),
        ndcg=float(np.mean(ndcgs)),
        coverage=len(recommended) / item_embedding.shape[0],
        tail_exposure=float(exposure),
        pref_jsd_observed=float(np.mean(observed_jsd_values)),
        pref_jsd_clean=float(np.mean(clean_jsd_values)),
        neighbor_retention=float(np.mean(retention_values)),
        false_neighbor_rate=float(np.mean(false_values)),
    )
