"""Summarise many columns as two, so that similar rows are drawn close together."""

import numpy as np
from scipy.sparse import coo_array, csr_array, diags_array
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import MiniBatchKMeans
from sklearn.manifold import MDS, TSNE, LocallyLinearEmbedding
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd

LANDMARKS = 2000


def pca(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scores, loadings and share of variance, with the largest loading always positive."""
    centred = values - values.mean(axis=0)
    left, scale, axes = np.linalg.svd(centred, full_matrices=False)
    sign = np.sign(axes[np.arange(len(axes)), np.abs(axes).argmax(axis=1)])
    sign[sign == 0] = 1
    total = (scale**2).sum() or 1
    return left * scale * sign, (axes * sign[:, None]).T, scale**2 / total


def tsne(
    values: np.ndarray, perplexity: float, exaggeration: float, metric: str, exact: bool, seed: int
) -> np.ndarray:
    return TSNE(
        perplexity=_fewer_than(perplexity, len(values)),
        early_exaggeration=exaggeration,
        metric=metric,
        method="exact" if exact else "barnes_hut",
        init="pca" if metric == "euclidean" else "random",
        random_state=seed,
        n_jobs=-1,
    ).fit_transform(values)


def umap(
    values: np.ndarray, neighbours: int, min_distance: float, metric: str, seed: int
) -> np.ndarray:
    # Slow to import, so wait until it is needed.
    from umap import UMAP

    found = UMAP(
        n_neighbors=int(_fewer_than(neighbours, len(values))),
        min_dist=min_distance,
        metric=metric,
        random_state=seed,
        n_jobs=1,
        compatibility_layout=True,  # Keeps results the same when UMAP changes its default.
    )
    return np.asarray(found.fit_transform(values))


def lle(values: np.ndarray, neighbours: int, hessian: bool, seed: int) -> np.ndarray:
    # The Hessian method needs more than d(d+3)/2 neighbours for d dimensions.
    k = max(neighbours, 6) if hessian else neighbours
    return LocallyLinearEmbedding(
        n_neighbors=int(_fewer_than(k, len(values))),
        n_components=2,
        method="hessian" if hessian else "standard",
        random_state=seed,
        eigen_solver="dense" if len(values) < 500 else "arpack",
        n_jobs=-1,
    ).fit_transform(values)


def phate(
    values: np.ndarray, neighbours: int, decay: float, steps: int | None, seed: int
) -> np.ndarray:
    """Potential of heat diffusion, written from Moon et al., Nature Biotechnology 2019.

    Rows pass "heat" to their neighbours for a number of steps, and rows that end up spreading heat
    in the same way are drawn close together.
    """
    n = len(values)
    k = int(_fewer_than(neighbours, n))
    search = NearestNeighbors(n_jobs=-1).fit(values)
    # Far neighbours have almost no weight, so a limited number is enough.
    distance, column = search.kneighbors(values, min(n, max(5 * k, 30)))
    width = np.maximum(distance[:, k], 1e-12)[:, None]
    weight = np.exp(-((distance / width) ** decay))
    weight[weight < 1e-4] = 0
    row = np.repeat(np.arange(n), distance.shape[1])
    kernel = csr_array(coo_array((weight.ravel(), (row, column.ravel())), shape=(n, n)))
    kernel = csr_array((kernel + kernel.T) / 2)
    walk = csr_array(diags_array(1 / np.asarray(kernel.sum(axis=1)).ravel()) @ kernel)

    to_landmarks = None
    if n > LANDMARKS:
        left, scale, _ = randomized_svd(walk, n_components=min(100, n - 1), random_state=seed)
        group = MiniBatchKMeans(LANDMARKS, random_state=seed, n_init=1).fit_predict(left * scale)
        group = np.unique(group, return_inverse=True)[1]
        share = csr_array(
            coo_array((np.ones(n), (np.arange(n), group)), shape=(n, group.max() + 1))
        )
        grouped = np.asarray((kernel @ share).todense())
        to_landmarks = grouped / grouped.sum(axis=1, keepdims=True)
        back = grouped.T / grouped.T.sum(axis=1, keepdims=True)
        operator = back @ to_landmarks
    else:
        operator = np.asarray(walk.todense())

    time = steps or _diffusion_time(operator)
    spread = np.linalg.matrix_power(operator, time)
    potential = -np.log(spread + 1e-7)
    apart = squareform(pdist(potential))
    placed = np.asarray(
        MDS(
            n_components=2,
            metric="precomputed",
            n_init=1,
            init="classical_mds",
            max_iter=300,
            random_state=seed,
        ).fit_transform(apart)
    )
    return placed if to_landmarks is None else to_landmarks @ placed


def tscan(values: np.ndarray, states: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Principal components of log values, and a state for each row, as TSCAN prepares them."""
    logged = np.log2(values - np.minimum(values.min(axis=0), 0) + 1)
    spread = logged.std(axis=0, ddof=1)
    scores, _, _ = pca((logged - logged.mean(axis=0)) / np.where(spread == 0, 1, spread))
    used = _elbow(scores.std(axis=0, ddof=1)[:20])
    mixture = GaussianMixture(states, covariance_type="diag", max_iter=1000, random_state=seed)
    return scores[:, :2], mixture.fit_predict(scores[:, :used])


def _elbow(deviation: np.ndarray) -> int:
    """How many components come before the drop in variation levels off."""
    x = np.arange(1, len(deviation) + 1)
    errors = {}
    for bend in range(2, min(10, len(x)) + 1):
        terms = np.column_stack([np.ones(len(x)), x, np.maximum(0, x - bend)])
        guess = terms @ np.linalg.lstsq(terms, deviation, rcond=None)[0]
        errors[bend] = float(((deviation - guess) ** 2).sum())
    return min(errors, key=errors.__getitem__) if errors else len(x)


def _diffusion_time(operator: np.ndarray, longest: int = 100) -> int:
    """Stop once further steps mostly remove real differences rather than noise."""
    values = np.abs(np.linalg.eigvals(operator))
    entropy = []
    power = values.copy()
    for _ in range(longest):
        share = power / power.sum()
        entropy.append(-float((share * np.log(share + 1e-16)).sum()))
        power = power * values
    # The bend is the point furthest from a straight line between the two ends.
    curve = np.array(entropy)
    line = np.linspace(curve[0], curve[-1], longest)
    return int(np.argmax(np.abs(line - curve))) + 1


def _fewer_than(wanted: float, n: int) -> float:
    if n < 4:
        raise ValueError("There are too few rows to compare")
    return min(wanted, n - 1)
