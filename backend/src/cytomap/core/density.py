"""How crowded the points of a plot are."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

GRID = 256


def density_2d(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smoothed density on a grid, with its horizontal and vertical positions.

    Each point is shared between the four nearest grid positions, then blurred.
    """
    n = len(x)
    width = 0.014 * (1 if n >= 5000 else 1.7 * (max(n, 1) / 5000) ** (-1 / 6))
    grid = np.zeros((GRID, GRID))
    ends, places = [], []
    for values in (x, y):
        low, high = values.min(), values.max()
        high = high if high > low else low + 1
        ends.append(np.linspace(low, high, GRID))
        places.append((values - low) / (high - low) * (GRID - 1))
    left = [np.minimum(p.astype(int), GRID - 2) for p in places]
    part = [p - whole for p, whole in zip(places, left, strict=True)]
    for i in (0, 1):
        for j in (0, 1):
            weight = np.abs(1 - i - part[0]) * np.abs(1 - j - part[1])
            np.add.at(grid, (left[1] + j, left[0] + i), weight)
    sd = width * (GRID - 1)
    reach = int(min(4 * sd, GRID - 1))
    curve = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sd) ** 2)
    curve /= curve.sum()
    smooth = fftconvolve(grid, np.outer(curve, curve), mode="same")
    return np.maximum(smooth, 0) / max(n, 1), ends[0], ends[1]


def density_rank(points: np.ndarray) -> np.ndarray:
    """0 to 100 for each point: the share of all points that are in less crowded places."""
    known = np.isfinite(points).all(axis=1)
    result = np.full(len(points), np.nan)
    used = points[known]
    if not len(used):
        return result
    # A few far away points must not squash all of the others into one square.
    low, high = np.quantile(used, [0.001, 0.999], axis=0)
    room = 0.5 * (high - low)
    middle = ((used >= low - room) & (used <= high + room)).all(axis=1)
    if not middle.any():
        middle[:] = True
    crowd = np.zeros(len(used))
    crowd[middle] = _crowd(used[middle])
    order = np.sort(crowd)
    result[known] = 100 * np.searchsorted(order, crowd, side="right") / len(crowd)
    return result


def _crowd(used: np.ndarray) -> np.ndarray:
    if used.shape[1] == 2:
        grid, across, up = density_2d(used[:, 0], used[:, 1])
        i = np.searchsorted((across[1:] + across[:-1]) / 2, used[:, 0])
        j = np.searchsorted((up[1:] + up[:-1]) / 2, used[:, 1])
        return np.asarray(grid[j, i])
    bins = 100
    low, high = used.min(axis=0), used.max(axis=0)
    reach = np.where(high > low, high - low, 1)
    place = np.minimum(((used - low) / reach * bins).astype(int), bins - 1)
    flat = np.ravel_multi_index(tuple(place.T), (bins,) * 3)
    grid = np.bincount(flat, minlength=bins**3).reshape((bins,) * 3).astype(float)
    return np.asarray(gaussian_filter(grid, 0.8).ravel()[flat])
