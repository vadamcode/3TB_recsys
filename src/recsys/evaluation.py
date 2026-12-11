from __future__ import annotations

import numpy as np

from recsys import metrics
from recsys.data import Dataset, Split
from recsys.models.base import Recommender, mask_seen, top_k

ACTIVITY_BUCKETS = [(0, 50), (50, 100), (100, 250), (250, 500), (500, 10_000)]


def score_split(model: Recommender, split: Split, batch: int = 1024):
    n = len(split.targets)
    users = np.arange(n)
    for b in range(0, n, batch):
        sl = slice(b, b + batch)
        s = model.score(split.histories[sl], split.history_times[sl], split.history_ratings[sl], users[sl])
        yield sl, mask_seen(s, split.histories[sl])


def evaluate(model: Recommender, ds: Dataset, split: Split, popularity: np.ndarray, genre_matrix: np.ndarray) -> tuple[dict, np.ndarray]:
    ranks, tops = [], []
    for sl, s in score_split(model, split):
        ranks.append(metrics.target_ranks(s, split.targets[sl]))
        tops.append(top_k(s, 10))
    ranks = np.concatenate(ranks)
    tops = np.concatenate(tops)
    result = {
        "HR@5": metrics.hit_rate(ranks, 5),
        "HR@10": metrics.hit_rate(ranks, 10),
        "HR@20": metrics.hit_rate(ranks, 20),
        "NDCG@10": metrics.ndcg(ranks, 10),
        "NDCG@20": metrics.ndcg(ranks, 20),
        "MRR": metrics.mrr(ranks),
        "Coverage@10": metrics.catalog_coverage(tops, ds.n_items),
        "Novelty@10": metrics.novelty(tops, popularity, ds.n_users),
        "Diversity@10": metrics.intra_list_diversity(tops, genre_matrix),
        "PopularityPct@10": metrics.average_popularity_percentile(tops, popularity),
    }
    lengths = np.array([len(h) for h in split.histories])
    for lo, hi in ACTIVITY_BUCKETS:
        sel = (lengths >= lo) & (lengths < hi)
        if sel.any():
            result[f"HR@10 users {lo}-{hi if hi < 10_000 else '+'}"] = metrics.hit_rate(ranks[sel], 10)
    return result, ranks
