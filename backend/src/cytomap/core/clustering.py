"""Divide rows into clusters, and decide how many clusters there should be."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances_argmin,
    pairwise_distances_argmin_min,
)
from sklearn.mixture import GaussianMixture

from cytomap.core.model import Model
from cytomap.core.progress import Progress, silent

SAMPLE_FOR_CRITERIA = 10_000
GAP_REFERENCES = 20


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


def fit(values: np.ndarray, algorithm: Algorithm, k: int, seed: int = 0) -> Fit:
    if len(values) < k:
        raise ValueError(f"There are only {len(values)} rows, too few for {k} clusters")
    match algorithm:
        case Algorithm.SOM:
            centres = _self_organising_map(values, k)
            return Fit(pairwise_distances_argmin(values, centres), k, centres=centres)
        case Algorithm.KMEANS:
            found = KMeans(k, n_init=1, random_state=seed).fit(values)
            return Fit(found.labels_, k, centres=found.cluster_centers_)
        case Algorithm.GAUSSIAN:
            mixture = GaussianMixture(k, reg_covar=0.1, random_state=seed).fit(values)
            parts = {
                "weights": mixture.weights_,
                "means": mixture.means_,
                "covariances": mixture.covariances_,
            }
            return Fit(_most_likely(parts, values), k, mixture=parts)
        case Algorithm.DBSCAN:
            raise ValueError("DBSCAN decides the number of clusters itself")


def dbscan(values: np.ndarray, reach: float, min_points: int) -> Fit:
    labels = DBSCAN(eps=reach, min_samples=min_points, n_jobs=-1).fit_predict(values)
    if labels.max(initial=-1) < 0:
        raise ValueError("DBSCAN found no clusters. Try a larger distance or fewer points")
    return Fit(labels, int(labels.max()) + 1)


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
        labels = fit(data, algorithm, k, seed).labels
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
