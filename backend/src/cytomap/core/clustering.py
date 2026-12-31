"""Divide rows into clusters, and decide how many clusters there should be."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.linalg import solve_triangular
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances_argmin,
    pairwise_distances_argmin_min,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from cytomap.core.model import Model
from cytomap.core.progress import Progress, silent

SAMPLE_FOR_CRITERIA = 10_000
GAP_REFERENCES = 20
MOST_PAIRS = 2_000_000_000
"""DBSCAN gets slower with every pair of rows that are close together."""
PAIRS_AT_ONCE = 20_000_000


class Algorithm(StrEnum):
    SOM = "Self-organising map"
    KMEANS = "k-means"
    GAUSSIAN = "Gaussian mixture"
    DBSCAN = "DBSCAN"


class Criterion(StrEnum):
    DAVIES_BOULDIN = "Davies-Bouldin"
    CALINSKI_HARABASZ = "Calinski-Harabasz"
    GAP = "Gap statistic"
    MANUAL = "Choose myself"


@dataclass
class Fit:
    """``labels`` count from 0, with -1 for rows that belong to no cluster."""

    labels: np.ndarray
    n_clusters: int
    centres: np.ndarray | None = None
    mixture: dict[str, np.ndarray] | None = None

    def reordered(self, order: np.ndarray) -> "Fit":
        """``order[i]`` is the old number of the cluster that becomes number i."""
        new_number = np.full(self.n_clusters + 1, -1)
        new_number[order] = np.arange(len(order))
        return Fit(
            new_number[self.labels],
            self.n_clusters,
            None if self.centres is None else self.centres[order],
            None if self.mixture is None else {k: v[order] for k, v in self.mixture.items()},
        )


def fit(values: np.ndarray, algorithm: Algorithm, k: int, seed: int = 0, starts: int = 5) -> Fit:
    """k-means keeps the best of several ``starts``, since one can end somewhere much worse."""
    if len(values) < k:
        raise ValueError(f"There are only {len(values)} rows, too few for {k} clusters")
    match algorithm:
        case Algorithm.SOM:
            centres = _self_organising_map(values, k)
            return Fit(pairwise_distances_argmin(values, centres), k, centres=centres)
        case Algorithm.KMEANS:
            found = KMeans(k, n_init=starts, random_state=seed).fit(values)
            return Fit(found.labels_, k, centres=found.cluster_centers_)
        case Algorithm.GAUSSIAN:
            if len(values) < 2:
                raise ValueError("A Gaussian mixture needs at least 2 rows")
            # A little is added to each variance so that identical rows do not break it. It must be
            # small beside the real variance: a fixed 0.1 swamps compositions, which are 0 to 1.
            extra = max(1e-3 * float(values.var(axis=0).mean()), 1e-9)
            mixture = GaussianMixture(k, reg_covar=extra, random_state=seed).fit(values)
            parts = {
                "weights": mixture.weights_,
                "means": mixture.means_,
                "covariances": mixture.covariances_,
            }
            return Fit(_most_likely(parts, values), k, mixture=parts)
        case Algorithm.DBSCAN:
            raise ValueError("DBSCAN decides the number of clusters itself")


def empty_note(labels: np.ndarray, n_clusters: int, what: str = "regions") -> str | None:
    """Something to tell people if fewer clusters were used than they asked for.

    ``labels`` count from 0, with -1 for none.
    """
    used = len(np.unique(labels[labels >= 0]))
    if used >= n_clusters:
        return None
    return (
        f"Only {used} of {n_clusters} {what} have any rows, because the rows are too alike to "
        "divide further. Try fewer, or another method"
    )


SAMPLED = 10_000
"""How many rows to measure when choosing a distance for DBSCAN."""


def suggest_reach(values: np.ndarray, min_points: int) -> float:
    """A distance for DBSCAN: the bend in how far rows are from their ``min_points``th neighbour.

    Rows inside clusters come before the bend, and outliers after it. At most a tenth of the rows
    are taken to be outliers, because identical rows can put the bend too early.
    """
    few = values
    if len(values) > SAMPLED:
        # Choose at random, but the same ones whatever order the rows and columns are listed in.
        columns = values.T[np.lexsort(np.sort(values, axis=0)[::-1])]
        order = np.lexsort(columns)
        few = values[order[np.random.default_rng(0).choice(len(values), SAMPLED, replace=False)]]
    k = min(max(min_points, 2), len(values))
    search = NearestNeighbors(n_neighbors=k, algorithm="kd_tree", n_jobs=-1).fit(values)
    far = np.sort(search.kneighbors(few)[0][:, -1])
    # Measure the bend against a straight line, ignoring the furthest few outliers.
    top = far[: max(int(np.ceil(0.99 * len(far))), 1)]
    if top[-1] <= 0:
        # Almost every row has enough identical ones, which say nothing about how far apart groups
        # are, and nor do a few outliers. So join only identical rows: half the smallest distance
        # between different ones.
        different = np.unique(values, axis=0)
        if len(different) < 2:
            return 1.0
        search = NearestNeighbors(n_neighbors=2, algorithm="kd_tree", n_jobs=-1).fit(different)
        return float(search.kneighbors(different)[0][:, 1].min()) / 2
    line = np.linspace(top[0], top[-1], len(top))
    bend = float(top[int(np.argmax(line - top))])
    return max(bend, float(np.quantile(far, 0.9)), float(top[-1]) * 1e-6)


def dbscan(values: np.ndarray, reach: float, min_points: int, progress: Progress = silent) -> Fit:
    """``reach`` of 0 chooses one with ``suggest_reach``. Works in parts, so that rows with many
    neighbours do not fill the memory.

    Identical rows are compared once and counted as many. Markers that most cells lack give far too
    many pairs of zeros otherwise, however small the distance.
    """
    reach = reach if reach > 0 else suggest_reach(values, min_points)
    # Adding 0 makes -0 and 0 the same. Keep the order of the rows, which numbers the clusters.
    _, first, place, copies = np.unique(
        values + 0.0, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    order = np.argsort(first)
    found = _dbscan(values[first[order]], copies[order], reach, min_points, progress)
    number = np.empty(len(order), dtype=np.intp)
    number[order] = np.arange(len(order))
    return Fit(found.labels[number[place.ravel()]], found.n_clusters)


class _Near:
    """Finds the rows within ``reach`` of others, always deciding the same way.

    Left to choose, scikit-learn finds a few rows by a shortcut whose rounding can miss those at
    exactly ``reach``, and its trees decide such ties differently in different places. Rows that
    close to the limit are therefore measured directly from their coordinates, and count as within
    reach if only rounding could have put them outside: 0.4 is 0.1 from 0.3, but not in binary.
    """

    def __init__(self, values: np.ndarray, reach: float) -> None:
        rounding = 1e-9 * reach + 4 * np.finfo(float).eps * float(np.abs(values).max(initial=0))
        self.values, self.reach = values, reach + rounding
        self.tree = NearestNeighbors(algorithm="kd_tree", n_jobs=-1).fit(values)

    def pairs(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Places in ``rows``, and a row within reach of each. Every row is within its own reach."""
        values, reach = self.values, self.reach
        apart, found = self.tree.radius_neighbors(values[rows], reach * (1 + 1e-9))
        place = np.repeat(np.arange(len(rows)), [len(others) for others in found])
        other, distance = np.concatenate(found), np.concatenate(apart)
        close = np.flatnonzero(distance >= reach * (1 - 1e-9))
        gap = values[rows[place[close]]] - values[other[close]]
        distance[close] = np.sqrt((gap**2).sum(axis=1))
        within = distance <= reach
        return place[within], other[within]


def _dbscan(
    values: np.ndarray, copies: np.ndarray, reach: float, min_points: int, progress: Progress
) -> Fit:
    """``values`` are all different, and ``copies`` says how many rows each stands for."""
    n = len(values)
    random = np.random.default_rng(0)
    few = np.arange(n) if n <= 500 else random.choice(n, 500, replace=False)
    search = _Near(values, reach)
    near = len(search.pairs(few)[0]) / len(few)
    if near * n > MOST_PAIRS:
        raise ValueError(
            f"Each value has about {near:,.0f} others within {reach:.3g}, which is too many to "
            "compare. Choose a smaller distance, or fewer rows"
        )
    size = int(max(1, min(n, PAIRS_AT_ONCE / max(near, 1))))

    core = np.zeros(n, dtype=np.bool_)
    for start in range(0, n, size):
        progress(0.5 * start / n, "Finding crowded rows")
        rows = np.arange(start, min(start + size, n))
        place, other = search.pairs(rows)
        core[rows] = np.bincount(place, copies[other], len(rows)) >= min_points
    crowded = np.flatnonzero(core)
    if not len(crowded):
        raise ValueError("DBSCAN found no clusters. Try a larger distance or fewer points")

    # Join crowded rows that are close together, keeping only one link from each to its group.
    group = np.arange(n)
    for start in range(0, len(crowded), size):
        progress(0.5 + 0.4 * start / len(crowded), "Joining crowded rows")
        rows = crowded[start : start + size]
        place, other = search.pairs(rows)
        both = core[other]
        ends = (
            np.concatenate([rows[place[both]], np.arange(n)]),
            np.concatenate([other[both], group]),
        )
        links = coo_array((np.ones(len(ends[0]), np.int8), ends), shape=(n, n))
        part = connected_components(links, directed=False)[1]
        group = np.unique(part, return_index=True)[1][part]
    labels = np.full(n, n)
    labels[crowded] = np.unique(group[crowded], return_inverse=True)[1]

    # Other rows join the first cluster within reach, if any.
    others = np.flatnonzero(~core)
    joined = labels.copy()
    for start in range(0, len(others), size):
        rows = others[start : start + size]
        place, other = search.pairs(rows)
        nearest = np.full(len(rows), n)
        np.minimum.at(nearest, place, labels[other])
        joined[rows] = nearest
    joined[joined == n] = -1
    return Fit(joined, int(joined.max()) + 1)


def predict(model: Model, values: np.ndarray) -> np.ndarray:
    """Region numbers counting from 1, using a model trained earlier."""
    if model.centres is not None:
        return pairwise_distances_argmin(values, model.centres) + 1
    if model.mixture is not None:
        return _most_likely(model.mixture, values) + 1
    raise ValueError(
        f"{model.name} ({model.algorithm}) cannot be applied to other samples. "
        "Cluster all of the samples together instead"
    )


def choose_number(
    values: np.ndarray,
    algorithm: Algorithm,
    criterion: Criterion,
    largest: int = 24,
    seed: int = 0,
    progress: Progress = silent,
) -> tuple[int, np.ndarray, np.ndarray]:
    """The best number of clusters, with the numbers tried and how each scored."""
    random = np.random.default_rng(seed)
    if len(values) > SAMPLE_FOR_CRITERIA:
        values = values[np.sort(random.choice(len(values), SAMPLE_FOR_CRITERIA, replace=False))]
    distinct = len(np.unique(values, axis=0))
    numbers = np.arange(1, min(largest, distinct) + 1)
    if len(numbers) < 2:
        return 1, numbers, np.full(len(numbers), np.nan)

    def step(i: int) -> None:
        progress(i / len(numbers), f"Trying {numbers[i]} clusters")

    if criterion == Criterion.GAP:
        scores, error = _gap(values, algorithm, numbers, random, seed, step)
        best = int(np.nanargmax(scores))
        good = np.flatnonzero(scores >= scores[best] - error[best])
        return int(numbers[good[0]]), numbers, scores

    measure = (
        davies_bouldin_score if criterion == Criterion.DAVIES_BOULDIN else calinski_harabasz_score
    )
    scores = np.full(len(numbers), np.nan)
    for i, k in enumerate(numbers):
        step(i)
        if k == 1:
            continue
        labels = fit(values, algorithm, int(k), seed).labels
        if 1 < len(np.unique(labels)) < len(values):
            scores[i] = measure(values, labels)
    if np.isnan(scores).all():
        return 2, numbers, scores
    pick = np.nanargmin if criterion == Criterion.DAVIES_BOULDIN else np.nanargmax
    return int(numbers[pick(scores)]), numbers, scores


def _gap(
    values: np.ndarray,
    algorithm: Algorithm,
    numbers: np.ndarray,
    random: np.random.Generator,
    seed: int,
    step: Callable[[int], None],
) -> tuple[np.ndarray, np.ndarray]:
    """Compare how tight the clusters are with those found in evenly spread points."""
    centre = values.mean(axis=0)
    axes = np.linalg.svd(values - centre, full_matrices=False)[2]
    turned = (values - centre) @ axes.T
    low, high = turned.min(axis=0), turned.max(axis=0)
    references = [
        random.uniform(low, high, turned.shape) @ axes + centre for _ in range(GAP_REFERENCES)
    ]

    def spread(data: np.ndarray, k: int) -> float:
        labels = fit(data, algorithm, k, seed, starts=1).labels
        total = 0.0
        for label in np.unique(labels):
            members = data[labels == label]
            total += float(((members - members.mean(axis=0)) ** 2).sum())
        return float(np.log(max(total, 1e-300)))

    scores, error = np.zeros(len(numbers)), np.zeros(len(numbers))
    for i, k in enumerate(numbers):
        step(i)
        expected = np.array([spread(reference, int(k)) for reference in references])
        scores[i] = expected.mean() - spread(values, int(k))
        error[i] = expected.std() * np.sqrt(1 + 1 / GAP_REFERENCES)
    return scores, error


def _self_organising_map(values: np.ndarray, k: int, epochs: int = 200) -> np.ndarray:
    """A row of ``k`` units, trained on all rows at once so that it always gives the same answer.

    Units start along the direction in which the data vary most. At first each unit pulls its
    neighbours along with it; that influence then fades, leaving each at the middle of its own rows.
    """
    centre, spread = values.mean(axis=0), values.std(axis=0)
    if len(values) > 1:
        covariance = np.atleast_2d(np.cov(values, rowvar=False))
        direction = np.linalg.eigh(covariance)[1][:, -1]
        spread = direction * np.sqrt(max(float(direction @ covariance @ direction), 0))
    units: np.ndarray = centre + np.linspace(-1.5, 1.5, k)[:, None] * spread
    if k == 1:
        return centre[None]
    gap = np.abs(np.subtract.outer(np.arange(k), np.arange(k)))
    # Reaching over half of the units would pull them all to the same place.
    furthest = min(3, (k - 1) // 2)
    fading = epochs // 2
    previous = None
    for epoch in range(epochs):
        reach = furthest * (1 - epoch / fading)
        winners = pairwise_distances_argmin(values, units)
        if reach < 1 and previous is not None and np.array_equal(winners, previous):
            break
        previous = winners if reach < 1 else None
        counts = np.bincount(winners, minlength=k).astype(float)
        sums = np.column_stack(
            [np.bincount(winners, weights=column, minlength=k) for column in values.T]
        )
        near = (gap <= max(reach, 0)).astype(float)
        weight = near @ counts
        used = weight > 0
        units = units.copy()
        units[used] = (near @ sums)[used] / weight[used, None]
    return _use_every_unit(values, units)


def _use_every_unit(values: np.ndarray, units: np.ndarray, rounds: int = 20) -> np.ndarray:
    """Clear gaps in the data can leave units without rows, and people without the regions that they
    asked for. Move each of those to the row that is worst served, then settle the units again."""
    if len(np.unique(pairwise_distances_argmin(values, units))) == len(units):
        return units
    for _ in range(rounds):
        units = _fill(values, units)
        winners = pairwise_distances_argmin(values, units)
        for unit in np.unique(winners):
            units[unit] = values[winners == unit].mean(axis=0)
    return _fill(values, units)


def _fill(values: np.ndarray, units: np.ndarray) -> np.ndarray:
    units = units.copy()
    for _ in range(len(units)):
        winners, distance = pairwise_distances_argmin_min(values, units)
        empty = np.setdiff1d(np.arange(len(units)), winners)
        if not len(empty):
            break
        for unit in empty:
            furthest = int(distance.argmax())
            if distance[furthest] == 0:  # There are fewer different rows than units.
                return units
            units[unit] = values[furthest]
            distance = np.minimum(distance, np.linalg.norm(values - units[unit], axis=1))
    return units


def _most_likely(mixture: dict[str, np.ndarray], values: np.ndarray) -> np.ndarray:
    scores = []
    for weight, mean, covariance in zip(
        mixture["weights"], mixture["means"], mixture["covariances"], strict=True
    ):
        root = np.linalg.cholesky(covariance)
        scaled = solve_triangular(root, (values - mean).T, lower=True)
        log_size = np.log(np.diag(root)).sum()
        scores.append(np.log(max(weight, 1e-300)) - log_size - 0.5 * (scaled**2).sum(axis=0))
    return np.argmax(scores, axis=0)
