from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import ExperimentConfig
from .data import StressDataset, build_normalised_graph, sample_bpr_batch
from .losses import (
    preference_similarity_matrix,
    protection_loss,
    separation_loss,
    uniformity_loss,
)
from .metrics import Metrics, evaluate
from .model import LightGCN, bpr_loss, neighbour_residual
from .utils import set_seed


@dataclass(slots=True)
class RunResult:
    method: str
    seed: int
    metrics: Metrics


def train_one(
    cfg: ExperimentConfig,
    dataset: StressDataset,
    method: str,
    seed: int,
    device: torch.device,
) -> RunResult:
    if method not in {
        "lightgcn",
        "siurec_lite",
        "neighbor_residual",
        "pn_relation",
        "pn_siurec",
    }:
        raise ValueError(f"Unsupported method: {method}")

    set_seed(seed)
    rng = np.random.default_rng(seed)
    graph = build_normalised_graph(dataset.train_pairs, cfg.n_users, cfg.n_items, device)
    model = LightGCN(
        cfg.n_users,
        cfg.n_items,
        cfg.embedding_dim,
        cfg.n_layers,
        graph,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    neighbor_index = torch.as_tensor(dataset.neighbor_index, dtype=torch.long, device=device)
    neighbor_weight = torch.as_tensor(dataset.neighbor_similarity, dtype=torch.float32, device=device)
    pref_similarity = preference_similarity_matrix(dataset.observed_user_preferences, device)
    reliability_gate = torch.as_tensor(dataset.reliability_gate, dtype=torch.float32, device=device)
    adaptive_beta = cfg.residual_beta * reliability_gate
    steps_per_epoch = max(1, len(dataset.train_pairs) // cfg.batch_size)

    def apply_residual(values: torch.Tensor) -> torch.Tensor:
        if method == "neighbor_residual":
            beta: float | torch.Tensor = cfg.residual_beta
        elif method in {"pn_relation", "pn_siurec"}:
            beta = adaptive_beta
        else:
            return values
        return neighbour_residual(values, neighbor_index, neighbor_weight, beta)

    best_score = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for _ in range(steps_per_epoch):
            users_np, positives_np, negatives_np = sample_bpr_batch(
                dataset, cfg.batch_size, cfg.n_items, rng
            )
            users = torch.as_tensor(users_np, dtype=torch.long, device=device)
            positives = torch.as_tensor(positives_np, dtype=torch.long, device=device)
            negatives = torch.as_tensor(negatives_np, dtype=torch.long, device=device)

            user_layers, item_layers = model.propagate()
            user_final = model.mean_layers(user_layers)
            item_final = model.mean_layers(item_layers)
            user_rank = apply_residual(user_final)

            loss = bpr_loss(user_rank, item_final, users, positives, negatives)

            if method == "siurec_lite":
                uniformity = []
                for user_layer, item_layer in zip(user_layers, item_layers):
                    uniformity.append(uniformity_loss(user_layer, cfg.pair_sample_size))
                    uniformity.append(uniformity_loss(item_layer, cfg.pair_sample_size))
                loss = loss + cfg.uniformity_weight * torch.stack(uniformity).mean()

            if method in {"pn_relation", "pn_siurec"}:
                relation_terms = []
                item_terms = []
                layer_count = len(user_layers)
                protect_schedule = torch.linspace(1.5, 0.5, layer_count, device=device)
                separate_schedule = torch.linspace(0.5, 1.5, layer_count, device=device)
                for layer_idx, (user_layer, item_layer) in enumerate(
                    zip(user_layers, item_layers)
                ):
                    protect = protection_loss(
                        user_layer,
                        neighbor_index,
                        neighbor_weight,
                        cfg.margin_pos,
                    )
                    separate = separation_loss(
                        user_layer,
                        pref_similarity,
                        neighbor_index,
                        cfg.false_neighbor_threshold,
                        cfg.margin_sep,
                        cfg.temperature,
                    )
                    relation_terms.append(
                        protect_schedule[layer_idx] * protect
                        + separate_schedule[layer_idx] * separate
                    )
                    item_terms.append(uniformity_loss(item_layer, cfg.pair_sample_size))
                loss = loss + cfg.pn_weight * torch.stack(relation_terms).mean()
                if method == "pn_siurec":
                    loss = loss + cfg.item_uniformity_weight * torch.stack(item_terms).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            model.eval()
            with torch.no_grad():
                user_layers, item_layers = model.propagate()
                user_final = model.mean_layers(user_layers)
                item_final = model.mean_layers(item_layers)
                user_final = apply_residual(user_final)
                metrics = evaluate(
                    user_final,
                    item_final,
                    dataset,
                    cfg.topk,
                    split="val",
                    neighbor_k=cfg.neighbor_k,
                    false_neighbor_metric_threshold=cfg.neighbor_threshold,
                )
                if metrics.ndcg > best_score:
                    best_score = metrics.ndcg
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }

    if best_state is None:
        raise RuntimeError("No checkpoint was selected")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        user_layers, item_layers = model.propagate()
        user_final = model.mean_layers(user_layers)
        item_final = model.mean_layers(item_layers)
        user_final = apply_residual(user_final)
        metrics = evaluate(
            user_final,
            item_final,
            dataset,
            cfg.topk,
            split="test",
            neighbor_k=cfg.neighbor_k,
            false_neighbor_metric_threshold=cfg.neighbor_threshold,
        )
    return RunResult(method=method, seed=seed, metrics=metrics)
