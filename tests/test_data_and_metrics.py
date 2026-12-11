import numpy as np
import pytest

from recsys import metrics
from recsys.data import build_dataset, leave_one_out


def test_dataset_indexes_are_contiguous(data_dir):
    ds = build_dataset(data_dir)
    items = np.concatenate(ds.sequences)
    assert items.min() == 1
    assert items.max() == ds.n_items
    assert len(ds.sequences) == ds.n_users


def test_sequences_are_chronological(data_dir):
    ds = build_dataset(data_dir)
    for ts in ds.timestamps:
        assert np.all(np.diff(ts) >= 0)


def test_leave_one_out_holds_out_last_items(data_dir):
    ds = build_dataset(data_dir)
    valid, test = leave_one_out(ds, "valid"), leave_one_out(ds, "test")
    for seq, hv, vt, ht, tt in zip(ds.sequences, valid.histories, valid.targets, test.histories, test.targets):
        assert tt == seq[-1]
        assert vt == seq[-2]
        assert len(ht) == len(seq) - 1
        assert len(hv) == len(seq) - 2


def test_ranking_metrics_on_known_ranks():
    ranks = np.array([0, 1, 9, 10, 50])
    assert metrics.hit_rate(ranks, 10) == pytest.approx(0.6)
    assert metrics.ndcg(np.array([0]), 10) == pytest.approx(1.0)
    assert metrics.ndcg(np.array([1]), 10) == pytest.approx(1 / np.log2(3))
    assert metrics.mrr(np.array([0, 1])) == pytest.approx(0.75)


def test_target_ranks_counts_strictly_better_items():
    scores = np.array([[0.0, 0.9, 0.5, 0.7], [0.0, 0.1, 0.2, 0.3]])
    assert metrics.target_ranks(scores, np.array([2, 3])).tolist() == [2, 0]


def test_beyond_accuracy_metrics_are_bounded():
    top = np.array([[1, 2], [2, 3]])
    genres = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
    pop = np.array([0, 10, 5, 1], dtype=float)
    assert metrics.catalog_coverage(top, 3) == pytest.approx(1.0)
    assert 0.0 <= metrics.intra_list_diversity(top, genres) <= 1.0
    assert metrics.novelty(top, pop, 10) > 0
    assert 0.0 <= metrics.average_popularity_percentile(top, pop) <= 1.0
