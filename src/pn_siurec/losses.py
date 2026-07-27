from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def uniformity_loss(embedding: torch.Tensor, sample_size: int) -> torch.Tensor:
    count = embedding.shape[0]
    sample_size = min(sample_size, count * 3)
    left = torch.randint(0, count, (sample_size,), device=embedding.device)
    right = torch.randint(0, count, (sample_size,), device=embedding.device)
    z_left = F.normalize(embedding[left], dim=1)
    z_right = F.normalize(embedding[right], dim=1)
    squared = (z_left - z_right).pow(2).sum(dim=1)
    return torch.log(torch.exp(-2.0 * squared).mean().clamp_min(1e-12))


def protection_loss(
    embedding: torch.Tensor,
    neighbor_index: torch.Tensor,
    neighbor_weight: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    valid = neighbor_index >= 0
    if not bool(valid.any()):
        return embedding.new_zeros(())
    users, positions = torch.where(valid)
    neighbors = neighbor_index[users, positions]
    weight = neighbor_weight[users, positions]
    cosine = F.cosine_similarity(embedding[users], embedding[neighbors], dim=1)
    return (weight * F.relu(margin - cosine).pow(2)).sum() / weight.sum().clamp_min(1e-8)


def separation_loss(
    embedding: torch.Tensor,
    preference_similarity: torch.Tensor,
    neighbor_index: torch.Tensor,
    low_similarity_threshold: float,
    margin: float,
    temperature: float,
    candidate_size: int = 64,
) -> torch.Tensor:
    n_users = embedding.shape[0]
    anchors = torch.arange(n_users, device=embedding.device)
    candidates = torch.randint(0, n_users, (n_users, candidate_size), device=embedding.device)
    candidates = torch.where(candidates == anchors[:, None], (candidates + 1) % n_users, candidates)
    low_pref = preference_similarity[anchors[:, None], candidates] < low_similarity_threshold

    norm = F.normalize(embedding, dim=1)
    candidate_cosine = (norm[anchors, None, :] * norm[candidates]).sum(dim=2)
    candidate_cosine = candidate_cosine.masked_fill(~low_pref, -2.0)
    false_position = candidate_cosine.argmax(dim=1)
    false_neighbor = candidates[anchors, false_position]

    positive = neighbor_index[:, 0]
    # An anchor without a sampled low-preference candidate must not silently use
    # an arbitrary user as its false neighbour.
    valid = (positive >= 0) & low_pref.any(dim=1)
    if not bool(valid.any()):
        return embedding.new_zeros(())
    anchor_valid = anchors[valid]
    pos_valid = positive[valid]
    false_valid = false_neighbor[valid]
    pos_score = (norm[anchor_valid] * norm[pos_valid]).sum(dim=1)
    false_score = (norm[anchor_valid] * norm[false_valid]).sum(dim=1)
    return F.softplus((false_score - pos_score + margin) / temperature).mean()


def preference_similarity_matrix(preferences: np.ndarray, device: torch.device) -> torch.Tensor:
    values = torch.as_tensor(preferences, dtype=torch.float32, device=device)
    values = F.normalize(values, dim=1)
    return values @ values.T
