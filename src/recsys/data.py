from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

GENRES = [
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


def _read_dat(path: Path, names: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, sep="::", engine="python", names=names, encoding="latin-1")


def load_raw(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    ratings = _read_dat(data_dir / "ratings.dat", ["user_id", "movie_id", "rating", "timestamp"])
    movies = _read_dat(data_dir / "movies.dat", ["movie_id", "title", "genres"])
    users = _read_dat(data_dir / "users.dat", ["user_id", "gender", "age", "occupation", "zip"])
    year = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0]
    movies["year"] = pd.to_numeric(year, errors="coerce").fillna(0).astype(int)
    movies["genres"] = movies["genres"].str.split("|")
    return ratings, movies, users


@dataclass
class Dataset:
    movies: pd.DataFrame
    users: pd.DataFrame
    user_ids: np.ndarray
    movie_ids: np.ndarray
    sequences: list[np.ndarray]
    timestamps: list[np.ndarray]
    ratings: list[np.ndarray]
    user_index: dict[int, int] = field(default_factory=dict)
    movie_index: dict[int, int] = field(default_factory=dict)

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.movie_ids)

    def genre_matrix(self) -> np.ndarray:
        m = np.zeros((self.n_items + 1, len(GENRES)), dtype=np.float32)
        lookup = self.movies.set_index("movie_id")["genres"]
        for idx, mid in enumerate(self.movie_ids, start=1):
            for g in lookup.get(mid, []):
                if g in GENRES:
                    m[idx, GENRES.index(g)] = 1.0
        return m

    def years(self) -> np.ndarray:
        y = np.zeros(self.n_items + 1, dtype=np.int32)
        lookup = self.movies.set_index("movie_id")["year"]
        for idx, mid in enumerate(self.movie_ids, start=1):
            y[idx] = int(lookup.get(mid, 0))
        return y

    def titles(self) -> list[str]:
        lookup = self.movies.set_index("movie_id")["title"]
        return [""] + [str(lookup.get(mid, "")) for mid in self.movie_ids]


def build_dataset(data_dir: str | Path) -> Dataset:
    ratings, movies, users = load_raw(data_dir)
    ratings = ratings.reset_index().sort_values(["user_id", "timestamp", "index"], kind="stable")
    user_ids = np.sort(ratings["user_id"].unique())
    movie_ids = np.sort(ratings["movie_id"].unique())
    user_index = {int(u): i for i, u in enumerate(user_ids)}
    movie_index = {int(m): i + 1 for i, m in enumerate(movie_ids)}
    ratings["item"] = ratings["movie_id"].map(movie_index)
    sequences, timestamps, values = [], [], []
    for _, g in ratings.groupby("user_id", sort=True):
        sequences.append(g["item"].to_numpy(np.int64))
        timestamps.append(g["timestamp"].to_numpy(np.int64))
        values.append(g["rating"].to_numpy(np.float32))
    movies = movies[movies["movie_id"].isin(movie_index)].reset_index(drop=True)
    return Dataset(movies, users, user_ids, movie_ids, sequences, timestamps, values, user_index, movie_index)


@dataclass
class Split:
    name: str
    histories: list[np.ndarray]
    history_times: list[np.ndarray]
    history_ratings: list[np.ndarray]
    targets: np.ndarray
    target_times: np.ndarray


def leave_one_out(ds: Dataset, stage: str) -> Split:
    cut = 2 if stage == "valid" else 1
    hist, times, rates, targets, ttimes = [], [], [], [], []
    for seq, ts, r in zip(ds.sequences, ds.timestamps, ds.ratings):
        end = len(seq) - cut
        hist.append(seq[:end])
        times.append(ts[:end])
        rates.append(r[:end])
        targets.append(seq[end])
        ttimes.append(ts[end])
    return Split(stage, hist, times, rates, np.asarray(targets), np.asarray(ttimes))


def interaction_matrix(histories: list[np.ndarray], n_items: int, values: list[np.ndarray] | None = None) -> sp.csr_matrix:
    rows = np.concatenate([np.full(len(h), u) for u, h in enumerate(histories)])
    cols = np.concatenate(histories)
    data = np.concatenate(values) if values is not None else np.ones(len(cols), dtype=np.float32)
    return sp.csr_matrix((data, (rows, cols)), shape=(len(histories), n_items + 1), dtype=np.float32)


def title_tokens(title: str) -> list[str]:
    title = re.sub(r"\(\d{4}\)\s*$", "", title).lower()
    return [t for t in re.findall(r"[a-z0-9]+", title) if len(t) > 2]
