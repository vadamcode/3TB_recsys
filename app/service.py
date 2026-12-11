from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from recsys import registry
from recsys.models.base import mask_seen, top_k

DEFAULT_MODEL_ORDER = ["hstu", "hstu_large", "sasrec", "hybrid", "cowatch", "als", "item_knn", "popular"]
SIMILARITY_METHODS = {"item_knn", "content", "cowatch", "hstu", "hstu_large", "sasrec"}


class UnknownModel(KeyError):
    pass


class RecommenderService:
    def __init__(self, artifacts: str | Path):
        self.ds, self.models = registry.load_all(artifacts)
        self.movies = self.ds.movies.set_index("movie_id")
        self.default_model = next((m for m in DEFAULT_MODEL_ORDER if m in self.models), next(iter(self.models)))

    def model(self, name: str | None):
        name = name or self.default_model
        if name not in self.models:
            raise UnknownModel(name)
        return name, self.models[name]

    def movie(self, movie_id: int) -> dict:
        row = self.movies.loc[movie_id]
        return {"movie_id": int(movie_id), "title": row["title"], "genres": list(row["genres"]), "year": int(row["year"])}

    def has_movie(self, movie_id: int) -> bool:
        return movie_id in self.ds.movie_index

    def has_user(self, user_id: int) -> bool:
        return user_id in self.ds.user_index

    def _ranked(self, items: np.ndarray, scores: np.ndarray) -> list[dict]:
        out = []
        for rank, (i, s) in enumerate(zip(items, scores), start=1):
            out.append({**self.movie(int(self.ds.movie_ids[i - 1])), "rank": rank, "score": float(s)})
        return out

    def _recommend(self, model, history, times, ratings, users, k: int, exclude_seen: bool) -> list[dict]:
        scores = model.score([history], [times], [ratings], users)
        scores = mask_seen(scores, [history] if exclude_seen else [np.array([], dtype=np.int64)])
        items = top_k(scores, k)[0]
        items = items[np.isfinite(scores[0, items])]
        return self._ranked(items, scores[0, items])

    def recommend_for_user(self, user_id: int, model_name: str | None, k: int, exclude_seen: bool = True):
        name, model = self.model(model_name)
        u = self.ds.user_index[user_id]
        history = self.ds.sequences[u]
        return name, self._recommend(model, history, self.ds.timestamps[u], self.ds.ratings[u], np.array([u]), k, exclude_seen)

    def recommend_for_session(self, movie_ids: list[int], ratings: list[float] | None, model_name: str | None, k: int):
        name, model = self.model(model_name)
        history = np.array([self.ds.movie_index[m] for m in movie_ids], dtype=np.int64)
        times = np.arange(len(history), dtype=np.int64) * 3600
        r = np.asarray(ratings if ratings else [4.0] * len(history), dtype=np.float32)
        return name, self._recommend(model, history, times, r, None, k, True)

    def similar(self, movie_id: int, method: str, k: int) -> list[dict]:
        if method not in SIMILARITY_METHODS or method not in self.models:
            raise UnknownModel(method)
        item = self.ds.movie_index[movie_id]
        pairs = self.models[method].similar(item, k)
        return self._ranked(np.array([p[0] for p in pairs], dtype=np.int64), np.array([p[1] for p in pairs]))

    def history(self, user_id: int, limit: int) -> tuple[int, list[dict]]:
        u = self.ds.user_index[user_id]
        seq, ts, r = self.ds.sequences[u], self.ds.timestamps[u], self.ds.ratings[u]
        items = []
        for i, t, v in list(zip(seq, ts, r))[::-1][:limit]:
            items.append({**self.movie(int(self.ds.movie_ids[i - 1])), "rating": float(v), "timestamp": int(t)})
        return len(seq), items

    def search(self, query: str, limit: int) -> list[dict]:
        hits = self.ds.movies[self.ds.movies["title"].str.contains(query, case=False, regex=False)]
        return [self.movie(int(m)) for m in hits["movie_id"].head(limit)]


@lru_cache(maxsize=1)
def get_service() -> RecommenderService:
    return RecommenderService(os.environ.get("RECSYS_ARTIFACTS", "artifacts"))
