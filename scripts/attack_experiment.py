from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from recsys import registry
from recsys.data import Split, leave_one_out
from recsys.evaluation import score_split

FRACTIONS = [0.0, 0.01, 0.02, 0.05]
SIMPLE_MODELS = ["popular", "cowatch", "item_knn", "als"]


def pick_target(popularity: np.ndarray) -> int:
    candidates = np.flatnonzero(popularity >= 20)
    order = candidates[np.argsort(popularity[candidates])]
    return int(order[len(order) // 2])


def fake_profiles(n_fake: int, target: int, popularity: np.ndarray, start_time: int, rng) -> tuple[list, list, list]:
    popular = np.argsort(-popularity)[:100]
    hist, times, rates = [], [], []
    for f in range(n_fake):
        filler = rng.choice(popular[popular != target], size=40, replace=False)
        seq = np.append(filler, target).astype(np.int64)
        hist.append(seq)
        times.append(start_time + f * 10 + np.arange(len(seq), dtype=np.int64))
        rates.append(np.full(len(seq), 5.0, np.float32))
    return hist, times, rates


def poisoned_split(clean: Split, hist, times, rates) -> Split:
    return Split("poisoned", clean.histories + hist, clean.history_times + times, clean.history_ratings + rates,
                 np.concatenate([clean.targets, np.zeros(len(hist), np.int64)]),
                 np.concatenate([clean.target_times, np.zeros(len(hist), np.int64)]))


def exposure(model, real: Split, target: int) -> dict:
    ranks = []
    for _, s in score_split(model, real):
        valid = np.isfinite(s[:, target])
        r = (s > s[:, [target]]).sum(axis=1)
        ranks.append(r[valid])
    ranks = np.concatenate(ranks)
    return {"top10": float(np.mean(ranks < 10)), "top50": float(np.mean(ranks < 50)), "median_rank": float(np.median(ranks) + 1)}


def detect(split: Split, popularity: np.ndarray) -> np.ndarray:
    pct = np.argsort(np.argsort(popularity)) / len(popularity)
    flags = []
    for h, t, r in zip(split.histories, split.history_times, split.history_ratings):
        burst = (t.max() - t.min()) < 3600
        uniform = np.std(r) < 0.1
        mainstream = pct[h].mean() > 0.9
        flags.append(burst and uniform and mainstream)
    return np.array(flags)


def main() -> None:
    p = argparse.ArgumentParser(description="Shilling (data poisoning) experiment.")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--results", default="results")
    p.add_argument("--hstu-epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    ds, models = registry.load_all(args.artifacts)
    clean = leave_one_out(ds, "test")
    popularity = np.bincount(np.concatenate(clean.histories), minlength=ds.n_items + 1).astype(np.float64)
    target = pick_target(popularity)
    start = int(max(t.max() for t in clean.history_times)) + 1
    rows = []
    for frac in FRACTIONS:
        n_fake = int(round(frac * ds.n_users))
        hist, times, rates = fake_profiles(n_fake, target, popularity, start, rng)
        split = poisoned_split(clean, hist, times, rates)
        for defended in ([False, True] if n_fake else [False]):
            train_split = split
            detection = None
            if defended:
                flags = detect(split, popularity)
                keep = np.flatnonzero(~flags)
                caught = int(flags[ds.n_users:].sum())
                false_pos = int(flags[:ds.n_users].sum())
                detection = {"fake_caught": caught, "fake_total": n_fake, "real_flagged": false_pos}
                train_split = Split("defended", [split.histories[i] for i in keep], [split.history_times[i] for i in keep],
                                    [split.history_ratings[i] for i in keep], split.targets[keep], split.target_times[keep])
            row = {"fraction": frac, "fake_users": n_fake, "defended": defended, "detection": detection}
            for name in SIMPLE_MODELS:
                m = registry.build_simple(name).fit(ds, train_split)
                row[name] = exposure(m, clean, target)
            if "hstu" in models:
                m = copy.deepcopy(models["hstu"])
                m.epochs, m.verbose = args.hstu_epochs, False
                m.fit(ds, train_split, resume=True)
                row["hstu"] = exposure(m, clean, target)
            rows.append(row)
            print(json.dumps(row), flush=True)
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    title = ds.movies.set_index("movie_id").loc[int(ds.movie_ids[target - 1]), "title"]
    (out / "attack.json").write_text(json.dumps({"target_movie": title, "target_views": int(popularity[target]),
                                                 "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
