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
    if hessian:
        return _hessian(values, neighbours, seed)
    return LocallyLinearEmbedding(
        n_neighbors=int(_fewer_than(neighbours, len(values))),
        n_components=2,
        random_state=seed,
        eigen_solver="dense" if len(values) < 500 else "arpack",
        n_jobs=-1,
    ).fit_transform(values)


def _hessian(values: np.ndarray, neighbours: int, seed: int) -> np.ndarray:
    """Hessian eigenmaps, which cannot use identical rows or rows with too few neighbours.

    A little noise separates identical rows, as in MATLAB. The exact calculation is steadier than
    the quick one but needs a square table of rows, so large data are placed around some of them.
    """
    n = len(values)
    if n < 7:
        raise ValueError("Hessian locally linear embedding needs at least 7 rows")
    random = np.random.default_rng(seed)
    noisy = values + random.normal(0, 0.01, values.shape) * values.std(axis=0)
    marks = np.arange(n)
    if n > LANDMARKS:
        marks = np.sort(random.choice(n, LANDMARKS, replace=False))
    k = int(_fewer_than(max(neighbours, 6, min(60, len(marks) // 10)), len(marks)))
    try:
        placed = LocallyLinearEmbedding(
            n_neighbors=k,
            n_components=2,
            method="hessian",
            random_state=seed,
            eigen_solver="dense",
            n_jobs=-1,
        ).fit_transform(noisy[marks])
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        placed = np.full((len(marks), 2), np.nan)
    if not np.isfinite(placed).all():
        raise ValueError(
            "These rows are too alike for the Hessian method. Try more neighbours, more channels "
            "or cell types, or another method"
        )
    if len(marks) == n:
        return placed
    # Rebuild each other row from its nearest landmarks, then use the same mixture of positions.
    result = np.empty((n, 2))
    result[marks] = placed
    others = np.setdiff1d(np.arange(n), marks)
    near = NearestNeighbors(n_neighbors=min(15, len(marks)), n_jobs=-1).fit(noisy[marks])
    column = near.kneighbors(noisy[others], return_distance=False)
    apart = noisy[marks][column] - noisy[others][:, None]
    gram = apart @ apart.transpose(0, 2, 1)
    size = np.trace(gram, axis1=1, axis2=2)[:, None, None]
    gram += (1e-3 * size + 1e-12) * np.eye(column.shape[1])
    share = np.linalg.solve(gram, np.ones((*column.shape, 1)))[..., 0]
    share /= share.sum(axis=1, keepdims=True)
    result[others] = (share[..., None] * placed[column]).sum(axis=1)
    return result


def phate(
    values: np.ndarray,
    neighbours: int,
    decay: float,
    steps: int | None,
    seed: int,
    square_root: bool = False,
) -> np.ndarray:
    """Potential of heat diffusion, written from Moon et al., Nature Biotechnology 2019.

    Rows pass "heat" to their neighbours for a number of steps, and rows that end up spreading heat
    in the same way are drawn close together. ``square_root`` compares the square root of the heat,
    not its logarithm, which gives distant rows less influence (MATLAB's gamma of 0).
    """
    n = len(values)
    # With few rows, everything would otherwise be a neighbour of everything else.
    k = int(_fewer_than(min(neighbours, max(2, (n - 1) // 3)), n))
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
    potential = 2 * np.sqrt(np.maximum(spread, 0)) if square_root else -np.log(spread + 1e-7)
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


def tscan(
    values: np.ndarray, states: int, seed: int, covariance: str = "diag", scale: float = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Principal components of log values, and a state for each row, as TSCAN prepares them.

    Columns with a range below ``scale`` are first multiplied by it, as in MATLAB. ``covariance`` is
    one of scikit-learn's kinds: "tied" makes every state the same shape.
    """
    values = values * np.where(np.ptp(values, axis=0) < scale, scale, 1)
    logged = np.log2(values - np.minimum(values.min(axis=0), 0) + 1)
    spread = logged.std(axis=0, ddof=1)
    scores, _, _ = pca((logged - logged.mean(axis=0)) / np.where(spread == 0, 1, spread))
    used = _elbow(scores.std(axis=0, ddof=1)[:20])
    mixture = GaussianMixture(states, covariance_type=covariance, max_iter=1000, random_state=seed)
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
    bend = int(np.argmax(np.abs(line - curve))) + 1
    # Stop before the heat has spread evenly, after which only rounding errors would be left.
    below = values[values < 1 - 1e-9].max(initial=0)
    even = np.log(0.01) / np.log(below) if below > 0 else 1
    return int(max(1, min(bend, even)))


def _fewer_than(wanted: float, n: int) -> float:
    if n < 4:
        raise ValueError("There are too few rows to compare")
    return min(wanted, n - 1)
