from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from recsys.data import GENRES, Dataset, Split, interaction_matrix, title_tokens
from recsys.models.base import Recommender, zscore
from recsys.models.heuristics import keep_top


def _query_matrix(histories: list[np.ndarray], n_cols: int, values: list[np.ndarray] | None = None) -> sp.csr_matrix:
    rows = np.concatenate([np.full(len(h), u) for u, h in enumerate(histories)]) if histories else np.array([], int)
    cols = np.concatenate(histories) if histories else np.array([], int)
    data = np.concatenate(values) if values is not None and histories else np.ones(len(cols), np.float32)
    return sp.csr_matrix((data, (rows, cols)), shape=(len(histories), n_cols), dtype=np.float32)


def _l2_rows(m: sp.csr_matrix) -> sp.csr_matrix:
    norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    return sp.diags(1.0 / np.clip(norms, 1e-9, None)) @ m


class ContentBased(Recommender):
    name = "content"
    label = "Content-based (TF-IDF)"
    family = "classic"
    description = "Builds a taste profile from genres, decade and title words of rated movies and finds the closest movies."

    def fit(self, ds: Dataset, split: Split) -> "ContentBased":
        genres = ds.genre_matrix()
        years = ds.years()
        titles = ds.titles()
        docs = [""]
        for i in range(1, ds.n_items + 1):
            tokens = [f"genre_{GENRES[g].replace(chr(39), '').replace('-', '')}" for g in np.flatnonzero(genres[i])] * 3
            tokens.append(f"decade_{years[i] // 10 * 10}")
            tokens.extend(title_tokens(titles[i]))
            docs.append(" ".join(tokens))
        self.vectorizer_ = TfidfVectorizer(token_pattern=r"[^ ]+", min_df=2, sublinear_tf=True)
        features = self.vectorizer_.fit_transform(docs).astype(np.float32)
        self.item_features_ = _l2_rows(features.tocsr())
        return self

    def profile(self, histories, ratings=None) -> sp.csr_matrix:
        if ratings is None:
            weights = [np.ones(len(h), np.float32) for h in histories]
        else:
            weights = [np.asarray(r, np.float32) - (np.mean(r) if len(r) else 0) + 0.5 for r in ratings]
        q = _query_matrix(histories, self.item_features_.shape[0], weights)
        return _l2_rows(q @ self.item_features_)

    def score(self, histories, times=None, ratings=None, users=None):
        p = self.profile(histories, ratings)
        return np.asarray((p @ self.item_features_.T).todense(), dtype=np.float32)

    def similar(self, item: int, k: int) -> list[tuple[int, float]]:
        sims = np.asarray((self.item_features_[item] @ self.item_features_.T).todense()).ravel()
        sims[[0, item]] = -np.inf
        idx = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in idx]


class UserKNN(Recommender):
    name = "user_knn"
    label = "User-based collaborative filtering"
    family = "classic"
    description = "Finds users with similar viewing histories and recommends what they watched."

    def __init__(self, neighbours: int = 100, alpha: float = 0.5):
        self.neighbours = neighbours
        self.alpha = alpha

    def fit(self, ds: Dataset, split: Split) -> "UserKNN":
        x = interaction_matrix(split.histories, ds.n_items)
        pop = np.asarray(x.sum(axis=0)).ravel()
        self.idf_ = np.log((x.shape[0] + 1) / (pop + 1)).astype(np.float32)
        self.x_ = x
        self.xn_ = _l2_rows(x @ sp.diags(self.idf_))
        return self

    def score(self, histories, times=None, ratings=None, users=None):
        q = _l2_rows(_query_matrix(histories, self.x_.shape[1]) @ sp.diags(self.idf_))
        sims = np.asarray((q @ self.xn_.T).todense(), dtype=np.float32)
        if users is not None:
            sims[np.arange(len(users)), users] = 0.0
        k = min(self.neighbours, sims.shape[1] - 1)
        thresh = -np.partition(-sims, k - 1, axis=1)[:, k - 1:k]
        sims = np.where(sims >= thresh, sims, 0.0) ** (1.0 + self.alpha)
        return np.asarray((sp.csr_matrix(sims) @ self.x_).todense(), dtype=np.float32)


class ItemKNN(Recommender):
    name = "item_knn"
    label = "Item-based collaborative filtering"
    family = "classic"
    description = "Movies that are watched by the same people as the movies in your history."

    def __init__(self, neighbours: int = 100, shrink: float = 10.0):
        self.neighbours = neighbours
        self.shrink = shrink

    def fit(self, ds: Dataset, split: Split) -> "ItemKNN":
        x = interaction_matrix(split.histories, ds.n_items)
        co = (x.T @ x).tocsr()
        pop = np.asarray(x.sum(axis=0)).ravel()
        norm = np.sqrt(pop)
        co = co.tocoo()
        data = co.data / (norm[co.row] * norm[co.col] + self.shrink)
        sim = sp.csr_matrix((data.astype(np.float32), (co.row, co.col)), shape=co.shape)
        self.sim_ = keep_top(sim, self.neighbours)
        return self

    def score(self, histories, times=None, ratings=None, users=None):
        q = _query_matrix(histories, self.sim_.shape[0])
        return np.asarray((q @ self.sim_).todense(), dtype=np.float32)

    def similar(self, item: int, k: int) -> list[tuple[int, float]]:
        row = self.sim_.getrow(item)
        order = np.argsort(-row.data)[:k]
        return [(int(row.indices[i]), float(row.data[i])) for i in order]


class ImplicitALS(Recommender):
    name = "als"
    label = "Matrix factorisation (implicit ALS)"
    family = "classic"
    description = "Learns hidden taste factors for users and movies (Hu, Koren and Volinsky, 2008)."

    def __init__(self, factors: int = 64, reg: float = 0.05, alpha: float = 10.0, iterations: int = 12, seed: int = 42):
        self.factors = factors
        self.reg = reg
        self.alpha = alpha
        self.iterations = iterations
        self.seed = seed

    def _solve(self, fixed: np.ndarray, rows: list[np.ndarray]) -> np.ndarray:
        gram = fixed.T @ fixed + self.reg * np.eye(self.factors, dtype=np.float32)
        out = np.zeros((len(rows), self.factors), np.float32)
        for i, idx in enumerate(rows):
            if len(idx) == 0:
                continue
            y = fixed[idx]
            a = gram + self.alpha * (y.T @ y)
            b = (1.0 + self.alpha) * y.sum(axis=0)
            out[i] = np.linalg.solve(a, b)
        return out

    def fit(self, ds: Dataset, split: Split) -> "ImplicitALS":
        rng = np.random.default_rng(self.seed)
        x = interaction_matrix(split.histories, ds.n_items)
        x.data[:] = 1.0
        xt = x.T.tocsr()
        user_rows = [x.indices[x.indptr[i]:x.indptr[i + 1]] for i in range(x.shape[0])]
        item_rows = [xt.indices[xt.indptr[i]:xt.indptr[i + 1]] for i in range(xt.shape[0])]
        self.item_factors_ = (rng.standard_normal((x.shape[1], self.factors)) * 0.01).astype(np.float32)
        for _ in range(self.iterations):
            self.user_factors_ = self._solve(self.item_factors_, user_rows)
            self.item_factors_ = self._solve(self.user_factors_, item_rows)
        return self

    def score(self, histories, times=None, ratings=None, users=None):
        u = self._solve(self.item_factors_, [np.unique(h) for h in histories])
        return (u @ self.item_factors_.T).astype(np.float32)


class Hybrid(Recommender):
    name = "hybrid"
    label = "Hybrid (weighted + switching)"
    family = "classic"
    description = "Blends collaborative, content and popularity signals; falls back to genre popularity for new users."

    def __init__(self, components: dict[str, Recommender], weights: dict[str, float] | None = None,
                 cold_threshold: int = 5, cold_model: Recommender | None = None):
        self.components = components
        self.weights = weights or {k: 1.0 for k in components}
        self.cold_threshold = cold_threshold
        self.cold_model = cold_model

    def fit(self, ds: Dataset, split: Split) -> "Hybrid":
        return self

    def score(self, histories, times=None, ratings=None, users=None):
        total = None
        for key, model in self.components.items():
            w = self.weights.get(key, 0.0)
            if w == 0.0:
                continue
            s = w * zscore(model.score(histories, times, ratings, users))
            total = s if total is None else total + s
        if self.cold_model is not None:
            cold = np.array([len(h) < self.cold_threshold for h in histories])
            if cold.any():
                idx = np.flatnonzero(cold)
                total[idx] = zscore(self.cold_model.score([histories[i] for i in idx]))
        return total.astype(np.float32)

    def component_scores(self, histories, times=None, ratings=None, users=None) -> dict[str, np.ndarray]:
        return {k: zscore(m.score(histories, times, ratings, users)) for k, m in self.components.items()}
