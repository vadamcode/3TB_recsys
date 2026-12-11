from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recsys.data import build_dataset

FAMILY_COLORS = {"heuristic": "#f47230", "classic": "#257de0", "modern": "#00b894"}
FAMILY_NAMES = {"heuristic": "Heuristic baseline", "classic": "Classic RecSys", "modern": "Modern (transformer)"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
})


def _legend(ax):
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLORS.values()]
    ax.legend(handles, FAMILY_NAMES.values(), frameon=False, loc="lower right")


def accuracy(table: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    t = table.sort_values("NDCG@10")
    for ax, metric in zip(axes, ["HR@10", "NDCG@10"]):
        ax.barh(t["label"], t[metric], color=[FAMILY_COLORS[f] for f in t["family"]], height=0.7,
                edgecolor="white", linewidth=2)
        for y, v in enumerate(t[metric]):
            ax.text(v + t[metric].max() * 0.01, y, f"{v:.3f}", va="center", fontsize=8, color=TEXT)
        ax.set_title(metric, loc="left", fontsize=11, color=TEXT)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, t[metric].max() * 1.15)
    _legend(axes[1])
    fig.suptitle("Next-movie accuracy on the held-out last rating (6,040 users, full ranking)", x=0.01, y=1.02, ha="left", color=TEXT)
    fig.savefig(out / "accuracy.png")
    plt.close(fig)


def beyond_accuracy(table: pd.DataFrame, out: Path) -> None:
    metrics = [("Coverage@10", "Catalogue coverage (higher = more of the catalogue shown)"),
               ("Novelty@10", "Novelty in bits (higher = less obvious movies)"),
               ("PopularityPct@10", "Average popularity percentile (lower = less popularity bias)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    t = table.sort_values("NDCG@10")
    for ax, (metric, title) in zip(axes, metrics):
        ax.barh(t["label"], t[metric], color=[FAMILY_COLORS[f] for f in t["family"]], height=0.7,
                edgecolor="white", linewidth=2)
        for y, v in enumerate(t[metric]):
            ax.text(v + t[metric].max() * 0.01, y, f"{v:.2f}", va="center", fontsize=8, color=TEXT)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, t[metric].max() * 1.18)
    _legend(axes[0])
    fig.savefig(out / "beyond_accuracy.png")
    plt.close(fig)


def activity(table: pd.DataFrame, out: Path) -> None:
    cols = [c for c in table.columns if c.startswith("HR@10 users")]
    picks = {"popular": "#f47230", "hybrid": "#257de0", "hstu": "#00b894"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(cols))
    for name, color in picks.items():
        row = table[table["model"] == name]
        if row.empty:
            continue
        y = row[cols].to_numpy().ravel()
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.text(x[-1] + 0.08, y[-1], row["label"].iloc[0].split(" (")[0], va="center", fontsize=9, color=TEXT)
    ax.set_xticks(x, [_bucket_label(c) for c in cols])
    ax.set_xlabel("Ratings in the user's history")
    ax.set_ylabel("HR@10")
    ax.set_xlim(-0.2, len(cols) + 0.9)
    ax.set_title("Accuracy by how much history a user has", loc="left", color=TEXT)
    fig.savefig(out / "activity_buckets.png")
    plt.close(fig)


def _bucket_label(col: str) -> str:
    lo, hi = col.replace("HR@10 users ", "").split("-")
    return f"{lo}+" if hi == "+" else f"{lo}-{int(hi) - 1}"


def training(results: Path, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = {"sasrec": "#f47230", "hstu": "#257de0", "hstu_large": "#00b894"}
    names = {"sasrec": "SASRec", "hstu": "HSTU", "hstu_large": "HSTU-large"}
    for name, color in colors.items():
        p = results / f"{name}_history.json"
        if not p.exists():
            continue
        h = [r for r in json.loads(p.read_text()) if "valid_ndcg10" in r]
        x = [r["epoch"] for r in h]
        y = [r["valid_ndcg10"] for r in h]
        ax.plot(x, y, color=color, linewidth=2)
        ax.text(x[-1] + 1, y[-1], names[name], va="center", fontsize=9, color=TEXT)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation NDCG@10")
    ax.set_title("Learning curves of the transformer recommenders", loc="left", color=TEXT)
    fig.savefig(out / "training_curves.png")
    plt.close(fig)


def eda(data: Path, out: Path) -> None:
    ds = build_dataset(data)
    lengths = np.array([len(s) for s in ds.sequences])
    pop = np.sort(np.bincount(np.concatenate(ds.sequences))[1:])[::-1]
    ratings = np.concatenate(ds.ratings)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].hist(lengths, bins=np.logspace(np.log10(20), np.log10(lengths.max()), 30), color="#257de0",
                 edgecolor="white", linewidth=1)
    axes[0].set_xscale("log")
    axes[0].set_title(f"Ratings per user (median {int(np.median(lengths))})", loc="left", fontsize=10, color=TEXT)
    axes[0].set_xlabel("Number of ratings (log scale)")
    share = np.cumsum(pop) / pop.sum()
    axes[1].plot(np.arange(1, len(pop) + 1) / len(pop) * 100, share * 100, color="#257de0", linewidth=2)
    k = int(np.searchsorted(share, 0.5)) + 1
    axes[1].axvline(k / len(pop) * 100, color=MUTED, linewidth=1, linestyle="--")
    axes[1].text(k / len(pop) * 100 + 2, 30, f"{k / len(pop) * 100:.1f}% of movies\nget 50% of ratings", fontsize=9, color=TEXT)
    axes[1].set_title("Long tail: cumulative share of ratings", loc="left", fontsize=10, color=TEXT)
    axes[1].set_xlabel("% of movies (most popular first)")
    axes[1].set_ylabel("% of all ratings")
    values, counts = np.unique(ratings, return_counts=True)
    axes[2].bar(values, counts / counts.sum() * 100, color="#257de0", width=0.6, edgecolor="white", linewidth=2)
    for v, c in zip(values, counts / counts.sum() * 100):
        axes[2].text(v, c + 0.5, f"{c:.0f}%", ha="center", fontsize=9, color=TEXT)
    axes[2].set_title("Rating distribution", loc="left", fontsize=10, color=TEXT)
    axes[2].set_xlabel("Stars")
    axes[2].grid(axis="x", visible=False)
    fig.savefig(out / "dataset_overview.png")
    plt.close(fig)


def attack(results: Path, out: Path) -> None:
    p = results / "attack.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    rows = [r for r in data["rows"] if not r["defended"]]
    models = [m for m in ["popular", "cowatch", "item_knn", "als", "hstu"] if m in rows[0]]
    names = {"popular": "Most popular", "cowatch": "Watched together", "item_knn": "Item-KNN", "als": "ALS", "hstu": "HSTU"}
    fig, axes = plt.subplots(1, len(models), figsize=(3 * len(models), 3.6), sharey=True)
    for ax, m in zip(axes, models):
        x = [r["fraction"] * 100 for r in rows]
        y = [r[m]["median_rank"] for r in rows]
        ax.plot(x, y, color="#ec4647", linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2)
        defended = [r for r in data["rows"] if r["defended"]]
        ax.plot([r["fraction"] * 100 for r in defended], [r[m]["median_rank"] for r in defended], color="#257de0",
                linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.set_title(names[m], loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("Fake users (% of real)")
    axes[0].set_ylabel("Median rank of the target (lower = pushed up)")
    axes[0].invert_yaxis()
    axes[-1].text(1.02, 0.75, "Attacked", color="#ec4647", transform=axes[-1].transAxes, fontsize=9)
    axes[-1].text(1.02, 0.6, "With detector", color="#257de0", transform=axes[-1].transAxes, fontsize=9)
    fig.suptitle(f"Shilling attack on '{data['target_movie']}'", x=0.01, y=1.05, ha="left", color=TEXT)
    fig.savefig(out / "attack.png")
    plt.close(fig)


def cold_start(results: Path, out: Path) -> None:
    p = results / "cold_start.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    picks = {"popular": ("#f47230", "Most popular"), "hybrid": ("#257de0", "Hybrid"), "hstu": ("#00b894", "HSTU")}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = data["history_lengths"]
    for name, (color, label) in picks.items():
        if name not in data["hr10"]:
            continue
        y = [data["hr10"][name][str(n)] for n in x]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.text(x[-1] * 1.08, y[-1], label, va="center", fontsize=9, color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks(x, [str(n) for n in x])
    ax.minorticks_off()
    ax.set_xlim(0.8, x[-1] * 1.8)
    ax.set_xlabel("Ratings the model is allowed to see (most recent)")
    ax.set_ylabel("HR@10")
    ax.set_title("Simulated cold start: accuracy from only the last few ratings", loc="left", color=TEXT)
    fig.savefig(out / "cold_start.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Draw the result figures used in the report.")
    p.add_argument("--data", default="data/ml-1m")
    p.add_argument("--results", default="results")
    args = p.parse_args()
    results = Path(args.results)
    out = results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(results / "metrics.csv")
    accuracy(table, out)
    beyond_accuracy(table, out)
    activity(table, out)
    training(results, out)
    eda(Path(args.data), out)
    attack(results, out)
    cold_start(results, out)


if __name__ == "__main__":
    main()
