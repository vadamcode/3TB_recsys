from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from recsys import metrics, registry
from recsys.data import build_dataset, leave_one_out
from recsys.evaluation import score_split
from recsys.models.base import zscore
from recsys.models.classic import Hybrid
from recsys.models.heuristics import GenrePopular

WEIGHT_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]


def tune_hybrid(ds, valid, fast: bool, max_trials: int, seed: int = 42) -> tuple[dict, float]:
    parts = {name: registry.build_simple(name, fast).fit(ds, valid) for name in registry.HYBRID_PARTS}
    scores = {name: [] for name in parts}
    masks = []
    for name, model in parts.items():
        for sl, s in score_split(model, valid):
            scores[name].append(zscore(np.where(np.isfinite(s), s, 0.0)))
            if name == registry.HYBRID_PARTS[0]:
                masks.append(~np.isfinite(s))
    scores = {k: np.concatenate(v) for k, v in scores.items()}
    mask = np.concatenate(masks)
    rng = np.random.default_rng(seed)
    combos = list(itertools.product(WEIGHT_GRID, repeat=len(parts)))
    combos = [c for c in combos if any(c)]
    picks = [combos[i] for i in rng.choice(len(combos), size=min(max_trials, len(combos)), replace=False)]
    picks.append(tuple(1.0 for _ in parts))
    best, best_w = -1.0, None
    names = list(parts)
    for combo in picks:
        total = sum(w * scores[n] for w, n in zip(combo, names) if w)
        total = np.where(mask, -np.inf, total)
        value = metrics.ndcg(metrics.target_ranks(total, valid.targets), 10)
        if value > best:
            best, best_w = value, dict(zip(names, combo))
    return best_w, best


def run(data, artifacts, results, models=("classic", "sasrec", "hstu"), epochs=None, hybrid_trials=200,
        threads=None, fast=False) -> None:
    artifacts, results = Path(artifacts), Path(results)
    results.mkdir(parents=True, exist_ok=True)
    ds = build_dataset(data)
    valid, test = leave_one_out(ds, "valid"), leave_one_out(ds, "test")
    registry.save(ds, artifacts / "dataset.pt")

    if "classic" in models:
        start = time.time()
        weights, valid_ndcg = tune_hybrid(ds, valid, fast, hybrid_trials)
        fitted = {name: registry.build_simple(name, fast).fit(ds, test)
                  for name in registry.HEURISTICS + registry.CLASSIC}
        cold = GenrePopular().fit(ds, test)
        fitted["hybrid"] = Hybrid({n: fitted[n] for n in registry.HYBRID_PARTS}, weights, cold_model=cold)
        registry.save(fitted, artifacts / "classic.pt")
        (results / "hybrid_weights.json").write_text(json.dumps({"weights": weights, "valid_NDCG@10": valid_ndcg}, indent=2))
        print(f"classic models trained in {time.time() - start:.1f}s, hybrid weights {weights}", flush=True)

    for name in registry.SEQUENTIAL:
        if name not in models:
            continue
        overrides = {"threads": threads}
        if epochs:
            overrides["epochs"] = epochs
        model = registry.build_sequential(name, fast, **overrides)
        start = time.time()
        model.fit(ds, valid, valid)
        model.train_seconds_ = time.time() - start
        registry.save(model, artifacts / f"{name}.pt")
        (results / f"{name}_history.json").write_text(json.dumps(model.history_, indent=2))
        print(f"{name} trained in {model.train_seconds_:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Train every recommender on MovieLens-1M.")
    p.add_argument("--data", default="data/ml-1m")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--results", default="results")
    p.add_argument("--models", nargs="+", default=["classic", "sasrec", "hstu"],
                   help="any of: classic sasrec hstu hstu_large")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--hybrid-trials", type=int, default=200)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--fast", action="store_true", help="tiny settings for smoke tests")
    args = p.parse_args()
    run(args.data, args.artifacts, args.results, args.models, args.epochs, args.hybrid_trials, args.threads, args.fast)


if __name__ == "__main__":
    main()
