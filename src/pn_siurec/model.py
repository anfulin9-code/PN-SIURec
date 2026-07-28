from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class LightGCN(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int,
        n_layers: int,
        graph: torch.Tensor,
    ) -> None:
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.n_layers = n_layers
        self.register_buffer("graph", graph, persistent=False)
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.08)
        nn.init.normal_(self.item_embedding.weight, std=0.08)

    def propagate(self) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        all_nodes = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        layers = [all_nodes]
        for _ in range(self.n_layers):
            all_nodes = torch.sparse.mm(self.graph, all_nodes)
            layers.append(all_nodes)
        users = [layer[: self.n_users] for layer in layers]
        items = [layer[self.n_users :] for layer in layers]
        return users, items

    @staticmethod
    def mean_layers(layers: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack(layers, dim=0).mean(dim=0)


def neighbour_residual(
    user_embedding: torch.Tensor,
    neighbor_index: torch.Tensor,
    neighbor_weight: torch.Tensor,
    beta: float | torch.Tensor,
) -> torch.Tensor:
    valid = neighbor_index >= 0
    safe_index = neighbor_index.clamp_min(0)
    gathered = user_embedding[safe_index]
    weights = neighbor_weight * valid
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    aggregate = (gathered * weights.unsqueeze(-1)).sum(dim=1)
    has_neighbor = valid.any(dim=1, keepdim=True)
    if isinstance(beta, torch.Tensor):
        beta_value = beta.to(device=user_embedding.device, dtype=user_embedding.dtype)
        if beta_value.ndim == 1:
            beta_value = beta_value[:, None]
    else:
        beta_value = user_embedding.new_tensor(float(beta))
    return user_embedding + beta_value * aggregate * has_neighbor


def bpr_loss(
    user_embedding: torch.Tensor,
    item_embedding: torch.Tensor,
    users: torch.Tensor,
    positives: torch.Tensor,
    negatives: torch.Tensor,
) -> torch.Tensor:
    user = user_embedding[users]
    positive = item_embedding[positives]
    negative = item_embedding[negatives]
    positive_score = (user * positive).sum(dim=1)
    negative_score = (user * negative).sum(dim=1)
    return -F.logsigmoid(positive_score - negative_score).mean()
