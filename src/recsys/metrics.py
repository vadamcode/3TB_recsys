from __future__ import annotations

import numpy as np


def target_ranks(scores: np.ndarray, targets: np.ndarray) -> np.ndarray:
    target_scores = scores[np.arange(len(targets)), targets][:, None]
    return (scores > target_scores).sum(axis=1)


def hit_rate(ranks: np.ndarray, k: int) -> float:
    return float(np.mean(ranks < k))


def ndcg(ranks: np.ndarray, k: int) -> float:
    gains = np.where(ranks < k, 1.0 / np.log2(ranks + 2.0), 0.0)
    return float(np.mean(gains))


def mrr(ranks: np.ndarray) -> float:
    return float(np.mean(1.0 / (ranks + 1.0)))


def catalog_coverage(top_items: np.ndarray, n_items: int) -> float:
    return float(len(np.unique(top_items)) / n_items)


def novelty(top_items: np.ndarray, item_popularity: np.ndarray, n_users: int) -> float:
    p = np.clip(item_popularity[top_items] / n_users, 1e-12, None)
    return float(np.mean(-np.log2(p)))


def intra_list_diversity(top_items: np.ndarray, genre_matrix: np.ndarray) -> float:
    g = genre_matrix[top_items]
    g = g / np.clip(np.linalg.norm(g, axis=2, keepdims=True), 1e-12, None)
    sim = np.einsum("uid,ujd->uij", g, g)
    k = top_items.shape[1]
    off_diag = (sim.sum(axis=(1, 2)) - np.trace(sim, axis1=1, axis2=2)) / (k * (k - 1))
    return float(np.mean(1.0 - off_diag))


def average_popularity_percentile(top_items: np.ndarray, item_popularity: np.ndarray) -> float:
    order = np.argsort(np.argsort(item_popularity[1:]))
    percentile = np.concatenate([[0.0], order / max(len(order) - 1, 1)])
    return float(np.mean(percentile[top_items]))
