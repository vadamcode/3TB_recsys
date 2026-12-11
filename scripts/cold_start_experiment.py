from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from recsys import metrics, registry
from recsys.data import Split, leave_one_out
from recsys.models.base import mask_seen

HISTORY_LENGTHS = [1, 3, 5, 10, 20, 50]
MODELS = ["popular", "genre_popular", "cowatch", "item_knn", "als", "hybrid", "sasrec", "hstu"]


def truncate(split: Split, n: int) -> Split:
    return Split(f"last{n}", [h[-n:] for h in split.histories], [t[-n:] for t in split.history_times],
                 [r[-n:] for r in split.history_ratings], split.targets, split.target_times)


def main() -> None:
    p = argparse.ArgumentParser(description="Simulated cold start: models see only the last n ratings of each user.")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--results", default="results")
    args = p.parse_args()
    ds, models = registry.load_all(args.artifacts)
    test = leave_one_out(ds, "test")
    rows = {}
    for name in [m for m in MODELS if m in models]:
        rows[name] = {}
        for n in HISTORY_LENGTHS:
            split = truncate(test, n)
            ranks = []
            for b in range(0, len(split.targets), 1024):
                sl = slice(b, b + 1024)
                s = models[name].score(split.histories[sl], split.history_times[sl], split.history_ratings[sl])
                ranks.append(metrics.target_ranks(mask_seen(s, test.histories[sl]), split.targets[sl]))
            ranks = np.concatenate(ranks)
            rows[name][n] = metrics.hit_rate(ranks, 10)
        print(name, {k: round(v, 4) for k, v in rows[name].items()}, flush=True)
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cold_start.json").write_text(json.dumps({"history_lengths": HISTORY_LENGTHS, "hr10": rows}, indent=2))


if __name__ == "__main__":
    main()
