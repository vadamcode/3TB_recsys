from __future__ import annotations

import importlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from recsys import evaluate, train
from recsys.data import GENRES

N_USERS = 40
N_MOVIES = 60


def write_synthetic_movielens(path) -> None:
    rng = np.random.default_rng(0)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "movies.dat", "w", encoding="latin-1") as f:
        for m in range(1, N_MOVIES + 1):
            genres = "|".join(rng.choice(GENRES, size=rng.integers(1, 4), replace=False))
            f.write(f"{m}::Movie {m} Story ({1980 + m % 20})::{genres}\n")
    with open(path / "users.dat", "w", encoding="latin-1") as f:
        for u in range(1, N_USERS + 1):
            f.write(f"{u}::{'MF'[u % 2]}::25::{u % 20}::{10000 + u}\n")
    with open(path / "ratings.dat", "w", encoding="latin-1") as f:
        for u in range(1, N_USERS + 1):
            n = int(rng.integers(8, 30))
            start = int(rng.integers(0, N_MOVIES))
            movies = [(start + i * (1 + u % 3)) % N_MOVIES + 1 for i in range(n)]
            seen = list(dict.fromkeys(movies))
            for i, m in enumerate(seen):
                f.write(f"{u}::{m}::{int(rng.integers(1, 6))}::{978300000 + u * 1000 + i * 60}\n")


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("ml") / "ml-1m"
    write_synthetic_movielens(path)
    return path


@pytest.fixture(scope="session")
def trained(tmp_path_factory, data_dir):
    root = tmp_path_factory.mktemp("run")
    artifacts, results = root / "artifacts", root / "results"
    train.run(data_dir, artifacts, results, models=["classic", "sasrec", "hstu"], hybrid_trials=10, fast=True)
    evaluate.run(artifacts, results)
    return artifacts, results


@pytest.fixture(scope="session")
def client(trained):
    artifacts, results = trained
    mp = pytest.MonkeyPatch()
    mp.setenv("RECSYS_ARTIFACTS", str(artifacts))
    mp.setenv("RECSYS_RESULTS", str(results))
    import app.service
    app.service.get_service.cache_clear()
    import app.main
    importlib.reload(app.main)
    with TestClient(app.main.app) as c:
        yield c
    app.service.get_service.cache_clear()
    mp.undo()
