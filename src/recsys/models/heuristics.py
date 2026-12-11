from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from recsys.data import Dataset, Split
from recsys.models.base import Recommender


def _broadcast(vector: np.ndarray, n: int) -> np.ndarray:
    return np.repeat(vector[None, :].astype(np.float32), n, axis=0)


class MostPopular(Recommender):
    name = "popular"
    label = "Most popular"
    family = "heuristic"
    description = "Movies watched by the largest number of users."

    def fit(self, ds: Dataset, split: Split) -> "MostPopular":
        counts = np.bincount(np.concatenate(split.histories), minlength=ds.n_items + 1).astype(np.float32)
        counts[0] = 0
        self.scores_ = np.log1p(counts)
        return self

    def score(self, histories, times=None, ratings=None, users=None):
        return _broadcast(self.scores_, len(histories))


class TrendingNow(Recommender):
    name = "trending"
    label = "Trending now"
    family = "heuristic"
    description = "Popularity with exponential time decay, so recent views count more."

    def __init__(self, half_life_days: float = 30.0):
        self.half_life_days = half_life_days

    def fit(self, ds: Dataset, split: Split) -> "TrendingNow":
        items = np.concatenate(split.histories)
        ts = np.concatenate(split.history_times).astype(np.float64)
        age_days = (ts.max() - ts) / 86400.0
        w = np.power(0.5, age_days / self.half_life_days)
        s = np.bincount(items, weights=w, minlength=ds.n_items + 1).astype(np.float32)
        s[0] = 0
        self.scores_ = s
        return self

    def score(self, histories, times=None, ratings=None, users=None):
        return _broadcast(self.scores_, len(histories))


class TopRated(Recommender):
    name = "top_rated"
    label = "Top rated (Bayesian average)"
    family = "heuristic"
    description = "IMDb-style weighted rating that shrinks rarely rated movies towards the global mean."

    def __init__(self, min_votes: int = 50):
        self.min_votes = min_votes

    def fit(self, ds: Dataset, split: Split) -> "TopRated":
        items = np.concatenate(split.histories)
        r = np.concatenate(split.history_ratings)
        n = np.bincount(items, minlength=ds.n_items + 1).astype(np.float32)
        total = np.bincount(items, weights=r, minlength=ds.n_items + 1).astype(np.float32)
        c = r.mean()
        m = self.min_votes
        self.scores_ = (total + m * c) / (n + m)
        self.scores_[0] = 0
        return self

    def score(self, histories, times=None, ratings=None, users=None):
        return _broadcast(self.scores_, len(histories))


class GenrePopular(Recommender):
    name = "genre_popular"
    label = "Popular in your favourite genres"
    family = "heuristic"
    description = "Ranks popular movies by how well their genres match the genres a user watches most."

    def fit(self, ds: Dataset, split: Split) -> "GenrePopular":
        g = ds.genre_matrix()
        self.item_genres_ = g / np.clip(g.sum(axis=1, keepdims=True), 1, None)
        counts = np.bincount(np.concatenate(split.histories), minlength=ds.n_items + 1).astype(np.float32)
        self.pop_ = np.log1p(counts) / np.log1p(counts.max())
        self.global_pref_ = self.item_genres_[np.concatenate(split.histories)].mean(axis=0)
        return self

    def score(self, histories, times=None, ratings=None, users=None):
        prefs = np.stack([
            self.item_genres_[h].mean(axis=0) if len(h) else self.global_pref_ for h in histories
        ])
        prefs = prefs / np.clip(prefs.max(axis=1, keepdims=True), 1e-9, None)
        affinity = prefs @ self.item_genres_.T
        return (affinity * self.pop_[None, :]).astype(np.float32)


class CoWatch(Recommender):
    name = "cowatch"
    label = "Frequently watched together"
    family = "heuristic"
    description = "Movies that other people watched right before or after the movies you watched recently."

    def __init__(self, window: int = 5, recent: int = 10, top_neighbours: int = 200):
        self.window = window
        self.recent = recent
        self.top_neighbours = top_neighbours

    def fit(self, ds: Dataset, split: Split) -> "CoWatch":
        n = ds.n_items + 1
        rows, cols = [], []
        for h in split.histories:
            for offset in range(1, self.window + 1):
                if len(h) > offset:
                    rows.append(h[:-offset])
                    cols.append(h[offset:])
        r = np.concatenate(rows)
        c = np.concatenate(cols)
        m = sp.coo_matrix((np.ones(len(r), np.float32), (r, c)), shape=(n, n)).tocsr()
        m = m + m.T
        pop = np.bincount(np.concatenate(split.histories), minlength=n).astype(np.float32)
        norm = 1.0 / np.sqrt(np.clip(pop, 1, None))
        m = sp.diags(norm) @ m @ sp.diags(norm)
        self.matrix_ = keep_top(m.tocsr(), self.top_neighbours)
        return self

    def score(self, histories, times=None, ratings=None, users=None):
        n = self.matrix_.shape[0]
        rows, cols, vals = [], [], []
        for u, h in enumerate(histories):
            recent = h[-self.recent:]
            w = np.linspace(0.5, 1.0, len(recent)) if len(recent) else []
            rows.extend([u] * len(recent))
            cols.extend(recent.tolist())
            vals.extend(list(w))
        q = sp.csr_matrix((vals, (rows, cols)), shape=(len(histories), n), dtype=np.float32)
        return np.asarray((q @ self.matrix_).todense(), dtype=np.float32)

    def similar(self, item: int, k: int) -> list[tuple[int, float]]:
        row = self.matrix_.getrow(item)
        order = np.argsort(-row.data)[:k]
        return [(int(row.indices[i]), float(row.data[i])) for i in order]


def keep_top(m: sp.csr_matrix, k: int) -> sp.csr_matrix:
    m = m.tolil()
    m.setdiag(0)
    m = m.tocsr()
    m.eliminate_zeros()
    rows, cols, vals = [], [], []
    for i in range(m.shape[0]):
        start, end = m.indptr[i], m.indptr[i + 1]
        if end == start:
            continue
        data = m.data[start:end]
        idx = m.indices[start:end]
        keep = np.argsort(-data)[:k]
        rows.append(np.full(len(keep), i))
        cols.append(idx[keep])
        vals.append(data[keep])
    if not rows:
        return sp.csr_matrix(m.shape, dtype=np.float32)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=m.shape, dtype=np.float32)

