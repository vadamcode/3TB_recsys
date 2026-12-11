from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recsys import registry
from recsys.data import leave_one_out
from recsys.evaluation import evaluate


def run(artifacts, results) -> list[dict]:
    ds, models = registry.load_all(artifacts)
    test = leave_one_out(ds, "test")
    popularity = np.bincount(np.concatenate(test.histories), minlength=ds.n_items + 1).astype(np.float64)
    genres = ds.genre_matrix()
    rows, ranks = [], {}
    for name, model in models.items():
        res, r = evaluate(model, ds, test, popularity, genres)
        rows.append({"model": name, "label": model.label, "family": model.family, **res})
        ranks[name] = r.tolist()
        print(f"{name:14s} HR@10={res['HR@10']:.4f} NDCG@10={res['NDCG@10']:.4f} Coverage={res['Coverage@10']:.3f}", flush=True)
    out = Path(results)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(rows, indent=2))
    (out / "test_ranks.json").write_text(json.dumps(ranks))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate trained recommenders on the held-out last interaction.")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--results", default="results")
    args = p.parse_args()
    run(args.artifacts, args.results)


if __name__ == "__main__":
    main()
