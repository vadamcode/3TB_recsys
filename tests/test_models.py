import numpy as np
import pytest

from recsys import registry
from recsys.data import build_dataset, leave_one_out
from recsys.models.base import mask_seen, top_k, zscore
from recsys.models.classic import Hybrid

SIMPLE = registry.HEURISTICS + registry.CLASSIC


@pytest.fixture(scope="module")
def setup(data_dir):
    ds = build_dataset(data_dir)
    return ds, leave_one_out(ds, "test")


@pytest.mark.parametrize("name", SIMPLE)
def test_simple_model_scores_every_item(setup, name):
    ds, split = setup
    model = registry.build_simple(name, fast=True).fit(ds, split)
    scores = model.score(split.histories[:5], split.history_times[:5], split.history_ratings[:5], np.arange(5))
    assert scores.shape == (5, ds.n_items + 1)
    assert np.isfinite(scores[:, 1:]).all()


@pytest.mark.parametrize("name", SIMPLE)
def test_recommendations_exclude_seen_items(setup, name):
    ds, split = setup
    model = registry.build_simple(name, fast=True).fit(ds, split)
    scores = mask_seen(model.score(split.histories[:5], split.history_times[:5], split.history_ratings[:5]), split.histories[:5])
    for row, items in enumerate(top_k(scores, 5)):
        assert not set(items) & set(split.histories[row].tolist())
        assert 0 not in items


@pytest.mark.parametrize("name", ["sasrec", "hstu"])
def test_sequential_model_trains_and_scores(setup, name):
    ds, split = setup
    model = registry.build_sequential(name, fast=True, verbose=False).fit(ds, split)
    assert model.history_ and np.isfinite(model.history_[-1]["loss"])
    scores = model.score(split.histories[:3], split.history_times[:3])
    assert scores.shape == (3, ds.n_items + 1)
    assert np.isneginf(scores[:, 0]).all()


def test_sequential_model_handles_unseen_session(setup):
    ds, split = setup
    model = registry.build_sequential("hstu", fast=True, verbose=False).fit(ds, split)
    scores = model.score([np.array([1, 2, 3])])
    assert np.isfinite(scores[0, 1:]).all()


def test_hybrid_switches_to_cold_start_model(setup):
    ds, split = setup
    parts = {n: registry.build_simple(n, fast=True).fit(ds, split) for n in ["item_knn", "popular"]}
    cold = registry.build_simple("genre_popular").fit(ds, split)
    hybrid = Hybrid(parts, {"item_knn": 1.0, "popular": 0.5}, cold_threshold=3, cold_model=cold)
    short = [np.array([1])]
    assert np.allclose(hybrid.score(short), zscore(cold.score(short)))


def test_top_k_is_sorted():
    scores = np.array([[0.0, 0.3, 0.9, 0.1, 0.5]])
    assert top_k(scores, 3).tolist() == [[2, 4, 1]]


def test_sampled_softmax_training_path(setup):
    ds, split = setup
    model = registry.build_sequential("hstu", fast=True, verbose=False, negatives=8).fit(ds, split)
    assert np.isfinite(model.history_[-1]["loss"])
