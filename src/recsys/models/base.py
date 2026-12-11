from __future__ import annotations

import numpy as np

from recsys.data import Dataset, Split


class Recommender:
    name = "base"
    label = "Base"
    family = "base"
    description = ""

    def fit(self, ds: Dataset, split: Split) -> "Recommender":
        raise NotImplementedError

    def score(self, histories: list[np.ndarray], times: list[np.ndarray] | None = None,
              ratings: list[np.ndarray] | None = None, users: np.ndarray | None = None) -> np.ndarray:
        raise NotImplementedError


def zscore(scores: np.ndarray) -> np.ndarray:
    s = scores[:, 1:]
    mu = s.mean(axis=1, keepdims=True)
    sd = s.std(axis=1, keepdims=True) + 1e-9
    out = np.zeros_like(scores)
    out[:, 1:] = (s - mu) / sd
    return out


def mask_seen(scores: np.ndarray, histories: list[np.ndarray]) -> np.ndarray:
    scores = scores.astype(np.float32, copy=True)
    scores[:, 0] = -np.inf
    for row, h in enumerate(histories):
        if len(h):
            scores[row, h] = -np.inf
    return scores


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, scores.shape[1] - 1)
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)
