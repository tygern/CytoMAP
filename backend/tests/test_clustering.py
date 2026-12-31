"""Rows are put into groups by what they hold, never by the order that they are in."""

import numpy as np
import pytest
from helpers import BLOBS, TRUTH
from sklearn.cluster import DBSCAN

from cytomap.core import clustering
from cytomap.core.clustering import Algorithm, Criterion
from cytomap.core.model import Model


def same_groups(a: np.ndarray, b: np.ndarray) -> bool:
    return len(np.unique(np.column_stack([a, b]), axis=0)) == len(np.unique(a)) == len(np.unique(b))


@pytest.mark.parametrize("algorithm", [Algorithm.SOM, Algorithm.KMEANS, Algorithm.GAUSSIAN])
def test_clusters_separate_groups(algorithm: Algorithm) -> None:
    found = clustering.fit(BLOBS, algorithm, 3)
    assert same_groups(found.labels, TRUTH)
    turned = found.reordered(np.array([2, 0, 1]))
    assert same_groups(turned.labels, TRUTH)
    model = Model("m", algorithm, "cells", {}, 3, turned.centres, turned.mixture)
    np.testing.assert_array_equal(clustering.predict(model, BLOBS), turned.labels + 1)


@pytest.mark.parametrize("k", [1, 2, 5, 7, 10, 24])
def test_self_organising_map_uses_every_number(k: int) -> None:
    labels = clustering.fit(BLOBS, Algorithm.SOM, k).labels
    np.testing.assert_array_equal(np.unique(labels), np.arange(k))


def test_self_organising_map_with_few_different_rows() -> None:
    labels = clustering.fit(np.repeat(np.eye(3), 5, axis=0), Algorithm.SOM, 6).labels
    assert len(np.unique(labels)) == 3


@pytest.mark.parametrize(
    "criterion", [Criterion.DAVIES_BOULDIN, Criterion.CALINSKI_HARABASZ, Criterion.GAP]
)
def test_finds_the_number_of_clusters(criterion: Criterion) -> None:
    assert clustering.choose_number(BLOBS, Algorithm.KMEANS, criterion, 6)[0] == 3


def test_gaussian_mixture_separates_compositions() -> None:
    random = np.random.default_rng(0)
    shares = [[0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.3, 0.2, 0.5]]
    rows = np.vstack([random.multinomial(60, share, 500) / 60 for share in shares])
    for scale in (1, 1000):
        labels = clustering.fit(rows * scale, Algorithm.GAUSSIAN, 3).labels.reshape(3, 500)
        usual = [np.bincount(part).argmax() for part in labels]
        assert sorted(usual) == [0, 1, 2]
        assert np.mean(labels == np.array(usual)[:, None]) > 0.95
    with pytest.raises(ValueError, match="at least 2 rows"):
        clustering.fit(rows[:1], Algorithm.GAUSSIAN, 1)


def test_unused_regions_are_mentioned() -> None:
    assert clustering.empty_note(np.array([0, 1, -1]), 2) is None
    note = clustering.empty_note(np.array([0, 0, -1]), 3)
    assert note and "1 of 3" in note


# DBSCAN


def test_dbscan_leaves_out_noise() -> None:
    found = clustering.dbscan(np.vstack([BLOBS, [[99, 99, 99]]]), 1.5, 5)
    assert found.n_clusters == 3 and found.labels[-1] == -1
    assert found.reordered(np.array([1, 2, 0])).labels[-1] == -1


def test_dbscan_treats_rounding_at_the_limit_as_equal() -> None:
    for steps in (np.arange(11) / 10, np.arange(11) / 10 + 1000, np.arange(11) / 30):
        rows = np.repeat(steps, 20)[:, None]
        reach = 1 / 30 if steps[-1] < 1 else 0.1
        assert clustering.dbscan(rows, reach, 10).n_clusters == 1
        assert clustering.dbscan(rows, reach * 0.9999, 10).n_clusters == 11


@pytest.mark.parametrize("weight", [1, 2, 5])
def test_dbscan_keeps_groups_of_identical_rows_apart(weight: float) -> None:
    rows = weight * np.repeat([0.0, 1.0], 10)[:, None]
    assert clustering.dbscan(rows, 0, 10).n_clusters == 2


def test_dbscan_matches_scikit_learn_in_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    random = np.random.default_rng(0)
    rows = np.vstack([random.normal(c, 0.3, (400, 3)) for c in (0, 2, 5)])
    expected = DBSCAN(eps=0.3, min_samples=8).fit(rows)
    monkeypatch.setattr(clustering, "PAIRS_AT_ONCE", 1000)
    found = clustering.dbscan(rows, 0.3, 8)
    core = expected.core_sample_indices_
    np.testing.assert_array_equal(found.labels[core], expected.labels_[core])
    np.testing.assert_array_equal(found.labels == -1, expected.labels_ == -1)


def test_dbscan_chooses_a_distance_and_refuses_too_many_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    random = np.random.default_rng(0)
    for scale in (0.01, 1, 1000):
        rows = scale * np.vstack([random.normal(c, 0.3, (400, 3)) for c in (0, 3, 6)])
        found = clustering.dbscan(rows, 0, 5)
        big = np.bincount(found.labels[found.labels >= 0])
        assert (big > 300).sum() == 3
    monkeypatch.setattr(clustering, "MOST_PAIRS", 10_000)
    with pytest.raises(ValueError, match="smaller distance"):
        clustering.dbscan(rows, 1e6, 5)


@pytest.mark.parametrize("place", [0, 1000, 2000, 3000, 4000])
def test_an_outlier_does_not_join_groups_wherever_it_is_listed(place: int) -> None:
    values = np.insert(np.repeat([0.0, 1], 2000), place, 100)[:, None] / 100
    found = clustering.dbscan(values, 0, 10)
    assert np.unique(found.labels, return_counts=True)[1].tolist() == [1, 2000, 2000]


@pytest.mark.parametrize("seed", range(8))
def test_dbscan_with_many_identical_rows_matches_scikit_learn(seed: int) -> None:
    random = np.random.default_rng(seed)
    rows = random.integers(-8, 9, (600, 1 + seed % 3)) * 0.5
    rows[random.random(600) < 0.4] = 0
    rows[random.random(600) < 0.1] *= -1  # Makes some zeros negative.
    for reach, points in ((0.4, 5), (0.5, 12), (0.8, 30)):
        expected = DBSCAN(eps=reach, min_samples=points).fit(rows)
        if expected.labels_.max() < 0:
            continue
        found = clustering.dbscan(rows, reach, points)
        core = expected.core_sample_indices_
        np.testing.assert_array_equal(found.labels[core], expected.labels_[core])
        np.testing.assert_array_equal(found.labels, expected.labels_)


def same_clusters(rows: np.ndarray, reach: float, points: int, expected: np.ndarray) -> None:
    if expected.max() < 0:
        with pytest.raises(ValueError, match="no clusters"):
            clustering.dbscan(rows, reach, points)
    else:
        np.testing.assert_array_equal(clustering.dbscan(rows, reach, points).labels, expected)


@pytest.mark.parametrize(
    ("values", "reach"), [((1.8, 2.0), 0.2), ((0.9, 1.0), 0.1), ((0.6, 0.7), 0.1)]
)
@pytest.mark.parametrize(("copies", "points"), [(20, 10), (6, 10)])
def test_dbscan_joins_rows_at_exactly_the_distance(
    values: tuple[float, float], reach: float, copies: int, points: int
) -> None:
    rows = np.repeat(values, copies)[:, None]
    assert clustering.dbscan(rows, reach, points).n_clusters == 1
    same_clusters(rows, reach, points, DBSCAN(eps=reach, min_samples=points).fit(rows).labels_)


def test_dbscan_counts_a_border_row_at_exactly_the_distance() -> None:
    rows = np.repeat([0.9, 1.0], [20, 2])[:, None]
    assert (clustering.dbscan(rows, 0.1, 22).labels == 0).all()
    border = np.array([0.8] * 2 + [0.9] * 20 + [1.0] * 2)[:, None]
    found = clustering.dbscan(border, 0.1, 24)
    assert found.n_clusters == 1 and (found.labels == 0).all()


def direct(rows: np.ndarray, reach: float, points: int) -> np.ndarray:
    """scikit-learn's DBSCAN, given every distance, without what only rounding could have added."""
    reach += 1e-9 * reach + 4 * np.finfo(float).eps * abs(rows).max()
    apart = np.sqrt(((rows[:, None] - rows[None]) ** 2).sum(axis=-1))
    found = DBSCAN(eps=reach, min_samples=points, metric="precomputed").fit(apart)
    return np.asarray(found.labels_)


@pytest.mark.parametrize("columns", [1, 2, 3, 6, 18])
def test_dbscan_matches_scikit_learn_at_exact_limits(columns: int) -> None:
    random = np.random.default_rng(columns)
    joined = 0
    for _ in range(60):
        distinct = int(random.integers(2, 201 if columns < 4 else 60))
        step, weight = random.choice([0.1, 0.05, 1 / 3, 0.7]), random.choice([1, 1.8, 2])
        levels = distinct if columns == 1 else int(random.integers(2, 6))
        values = random.integers(0, levels + 1, (distinct, columns)) * step * weight
        rows = np.repeat(values, random.integers(1, 7, distinct), axis=0)
        rows = np.concatenate([rows, rows[:1].repeat(12, axis=0)])[random.permutation(len(rows))]
        points = int(random.integers(2, 12))
        # One step along one column. Its rounding is the same however it is added up.
        reach = float(step * weight)
        same_clusters(rows, reach, points, direct(rows, reach, points))
        joined += direct(rows, reach, points).max() >= 0
        # The distance between two of the rows, in any direction.
        a, b = rows[random.integers(len(rows), size=2)]
        if apart := float(np.sqrt(((a - b) ** 2).sum())):
            same_clusters(rows, apart, points, direct(rows, apart, points))
    assert columns > 3 or joined > 20


def test_the_dbscan_distance_does_not_depend_on_the_order_of_rows() -> None:
    values = np.concatenate([np.zeros(1800), np.ones(1800), np.arange(2, 402)])[:, None] / 401
    reach = clustering.suggest_reach(values, 10)
    for moved in (400, -400, 1700):
        assert clustering.suggest_reach(np.roll(values, moved, axis=0), 10) == reach
    labels = DBSCAN(eps=reach, min_samples=10).fit_predict(values)
    assert np.bincount(labels + 1).tolist() == [400, 1800, 1800]


@pytest.mark.parametrize("seed", range(3))
def test_the_dbscan_distance_does_not_depend_on_the_order_of_channels(seed: int) -> None:
    random = np.random.default_rng(seed)
    across = np.repeat(np.r_[0:200, 202:402], 10).astype(float)
    marker, rare = random.normal(40, 0.4, 4000), random.random(4000) < 0.075
    marker += np.where(across < 201, -1, 1) * random.uniform(10, 30, 4000) * rare
    values = np.column_stack([across, marker])
    reach = clustering.suggest_reach(values, 10)
    assert clustering.suggest_reach(values[:, ::-1], 10) == pytest.approx(reach)
    sizes = np.bincount(DBSCAN(eps=reach, min_samples=10).fit_predict(values) + 1)[1:]
    assert min(np.sort(sizes)[-2:]) > 1800


def test_a_sampled_dbscan_distance_is_close_and_does_not_depend_on_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    random = np.random.default_rng(1)
    values = np.concatenate([random.normal(at, 1, (3000, 3)) for at in (0, 8)])
    exact = clustering.suggest_reach(values, 10)
    monkeypatch.setattr(clustering, "SAMPLED", 2000)
    reach = clustering.suggest_reach(values, 10)
    assert reach == pytest.approx(exact, rel=0.1)
    moved = values[random.permutation(len(values))][:, [2, 0, 1]]
    assert clustering.suggest_reach(moved, 10) == pytest.approx(reach, rel=1e-9)
