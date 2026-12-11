from __future__ import annotations

from pathlib import Path

import torch

from recsys.data import Dataset
from recsys.models.base import Recommender
from recsys.models.classic import ContentBased, ImplicitALS, ItemKNN, UserKNN
from recsys.models.heuristics import CoWatch, GenrePopular, MostPopular, TopRated, TrendingNow
from recsys.models.sequential import SequentialRecommender

HEURISTICS = ["popular", "trending", "top_rated", "genre_popular", "cowatch"]
CLASSIC = ["content", "user_knn", "item_knn", "als"]
HYBRID_PARTS = ["cowatch", "item_knn", "user_knn", "als", "content", "popular"]
SEQUENTIAL = ["sasrec", "hstu", "hstu_large"]

SEQUENTIAL_CONFIGS = {
    "sasrec": dict(arch="sasrec", dim=50, layers=2, heads=1),
    "hstu": dict(arch="hstu", dim=50, layers=2, heads=1),
    "hstu_large": dict(arch="hstu", dim=50, layers=8, heads=2, epochs=60),
}


def build_simple(name: str, fast: bool = False) -> Recommender:
    factories = {
        "popular": MostPopular,
        "trending": TrendingNow,
        "top_rated": TopRated,
        "genre_popular": GenrePopular,
        "cowatch": CoWatch,
        "content": ContentBased,
        "user_knn": UserKNN,
        "item_knn": ItemKNN,
        "als": (lambda: ImplicitALS(factors=16, iterations=3)) if fast else ImplicitALS,
    }
    return factories[name]()


def build_sequential(name: str, fast: bool = False, **overrides) -> SequentialRecommender:
    cfg = dict(SEQUENTIAL_CONFIGS[name])
    if fast:
        cfg.update(dim=16, max_len=20, epochs=2, eval_every=1, batch_size=32)
    cfg.update(overrides)
    return SequentialRecommender(**cfg)


def save(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)


def load(path: str | Path):
    return torch.load(path, weights_only=False)


def load_all(artifacts: str | Path) -> tuple[Dataset, dict[str, Recommender]]:
    artifacts = Path(artifacts)
    ds = load(artifacts / "dataset.pt")
    models: dict[str, Recommender] = {}
    if (artifacts / "classic.pt").exists():
        models.update(load(artifacts / "classic.pt"))
    for name in SEQUENTIAL:
        p = artifacts / f"{name}.pt"
        if p.exists():
            models[name] = load(p)
    return ds, models

