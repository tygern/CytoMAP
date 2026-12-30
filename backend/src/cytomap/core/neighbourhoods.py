"""Count the cells, and add up their marker intensities, around points in the tissue."""

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from os import process_cpu_count
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.signal import fftconvolve
from scipy.sparse import csr_array
from scipy.spatial import ConvexHull, QhullError, cKDTree

from cytomap.core.progress import Progress
from cytomap.core.sample import AXES, GatePath, Neighbourhoods, Sample
from cytomap.core.surfaces import alpha_shape, inside, usual_reach

Compatibility = Literal["Corrected", "MATLAB fast", "MATLAB slow"]
Floats = NDArray[np.float64]

BATCH = 2000
MOST_ROWS = 5_000_000
THREADS = min(8, process_cpu_count() or 1)


def thickness_of(sample: Sample) -> float:
    low, high = _extent(sample)
    return float(high[2] - low[2])


def raster_scan(
    sample: Sample,
    radius: float,
    progress: Progress,
    mode: Compatibility = "Corrected",
    spheres: bool | None = None,
) -> Neighbourhoods:
    """Neighbourhoods on a regular grid, half a radius apart.

    They are ``spheres``, or else columns through the whole thickness. By default, spheres are used
    if the tissue is at least as thick as the radius.
    """
    _check_radius(radius)
    low, high = _extent(sample)
    if mode != "Corrected":
        low, high = _round(low), _round(high)
    thickness = high[2] - low[2]
    spheres = bool(thickness >= radius) if spheres is None else spheres and thickness > 0
    step = radius / 2
    levels = (high - low) / step + 1
    if not spheres:
        levels[2] = 1
    if (rows := float(np.prod(np.floor(levels)))) > MOST_ROWS:
        raise ValueError(
            f"A radius of {radius:g} would make {rows:,.0f} neighbourhoods in {sample.name}. "
            "Use a larger radius, in the same units as the cell positions"
        )
    x, y = (np.arange(low[i], high[i] + step * 1e-9, step) for i in (0, 1))
    if spheres:
        z = np.arange(low[2], high[2] + step * 1e-9, step)
    else:
        z = np.array([low[2] + thickness / 2])
    grid = np.meshgrid(x, y, z, indexing="ij")
    centres = np.column_stack([axis.ravel() for axis in grid])
    return _scan(sample, centres, radius, thickness, progress, mode, spheres)


def cell_centred(
    sample: Sample,
    gates: list[GatePath],
    radius: float,
    progress: Progress,
    mode: Compatibility = "Corrected",
    spheres: bool | None = None,
) -> Neighbourhoods:
    """One neighbourhood around every cell in any of ``gates``, or every cell if there are none."""
    _check_radius(radius)
    chosen = np.ones(len(sample), dtype=np.bool_)
    if gates:
        chosen = np.any([sample.gates[gate] for gate in gates], axis=0)
    chosen = chosen & np.isfinite(sample.positions()).all(axis=1)
    if not chosen.any():
        raise ValueError(f"{sample.name} has no cells of the chosen types")
    thickness = thickness_of(sample)
    spheres = bool(thickness >= radius) if spheres is None else spheres and thickness > 0
    # MATLAB had only one way to do this, which was like its slow raster scan.
    mode = "Corrected" if mode == "Corrected" else "MATLAB slow"
    centres = sample.positions()[chosen]
    return _scan(sample, centres, radius, thickness, progress, mode, spheres)


def effective_size(sample: Sample, hoods: Neighbourhoods, progress: Progress) -> Floats:
    """Area or volume of the part of each neighbourhood that is inside the tissue."""
    if hoods.effective_size is None and hoods.mode == "MATLAB fast":
        hoods.effective_size = np.full(len(hoods), hoods.size)
    if hoods.effective_size is None:
        work = _hull_sizes if hoods.averaged else _sizes_in_tissue
        hoods.effective_size = work(sample, hoods, progress)
    return hoods.effective_size


def _sizes_in_tissue(sample: Sample, hoods: Neighbourhoods, progress: Progress) -> Floats:
    """Draw the tissue as a picture, then add up the pixels in each neighbourhood."""
    cells = sample.positions()
    cells = cells[np.isfinite(cells).all(axis=1)]
    radius, centres = hoods.radius, hoods.positions()
    whole = np.full(len(centres), hoods.size)
    try:
        outline = alpha_shape(cells[:, :2], max(usual_reach(cells[:, :2]), radius / 2))
    except ValueError:  # Too few cells to have an outline.
        return whole
    low = np.minimum(cells[:, :2].min(axis=0), centres[:, :2].min(axis=0)) - radius
    high = np.maximum(cells[:, :2].max(axis=0), centres[:, :2].max(axis=0)) + radius
    pixel = max(radius / 16, float(np.sqrt((high - low).prod() / 6e6)))
    across, up = (np.arange(low[i], high[i] + pixel, pixel) for i in (0, 1))
    grid = np.column_stack([axis.ravel() for axis in np.meshgrid(across, up, indexing="ij")])
    progress(0, f"Finding the edge of the tissue in {sample.name}")
    tissue = inside(outline, grid).reshape(len(across), len(up)).astype(np.float64)
    reach = np.arange(-np.ceil(radius / pixel), np.ceil(radius / pixel) + 1) * pixel
    away = np.hypot.outer(reach, reach)
    column = np.rint((centres[:, :2] - low) / pixel).astype(np.intp)

    bottom, top = cells[:, 2].min(), cells[:, 2].max()
    if hoods.dimensions == 2:
        levels, depths = np.array([0.0]), np.zeros(len(centres))
    else:
        depths = centres[:, 2]
        levels = _depth_levels(depths, bottom, top, radius)
    above = np.clip(np.searchsorted(levels, depths), 0, len(levels) - 1)
    below = np.maximum(above - 1, 0)
    gap = levels[above] - levels[below]
    share = np.where(gap > 0, (levels[above] - depths) / np.where(gap > 0, gap, 1), 0)
    share = np.clip(share, 0, 1)
    sizes, most = np.zeros(len(centres)), np.zeros(len(centres))
    for i, depth in enumerate(levels):
        progress(i / len(levels), f"Measuring neighbourhoods inside {sample.name}")
        if hoods.dimensions == 2:
            height = (away < radius).astype(np.float64)
        else:
            half = np.sqrt(np.maximum(radius**2 - away**2, 0))
            height = np.minimum(depth + half, top) - np.maximum(depth - half, bottom)
            height = np.where(half > 0, np.maximum(height, 0), 0)
        # Compare with a whole neighbourhood drawn the same way, so that pixels do not matter.
        full = (
            height.sum()
            if hoods.dimensions == 2
            else 2 * np.sqrt(np.maximum(radius**2 - away**2, 0)).sum()
        )
        covered = fftconvolve(tissue, height, mode="same") / full
        weight = np.where(above == i, 1 - share, 0) + np.where(below == i, share, 0)
        rows = weight > 0
        sizes[rows] += weight[rows] * covered[column[rows, 0], column[rows, 1]]
        # Even without an edge nearby, no more than this is between the faces of the section.
        most[rows] += weight[rows] * min(height.sum() / full, 1)
    # A stray cell just outside the outline still has some tissue around it.
    return np.clip(sizes, 0.05 * most, most) * hoods.size


def _depth_levels(depths: Floats, bottom: float, top: float, radius: float) -> Floats:
    """Depths to measure at, between which sizes change smoothly.

    Only spheres near the faces of the section are cut off by them, so those need closer levels.
    """
    found = np.unique(depths)
    if len(found) <= 24:
        return found
    levels = [found[[0, -1]]]
    for low, high in ((bottom, bottom + radius), (top - radius, top)):
        low, high = max(low, found[0]), min(high, found[-1])
        if high > low:
            levels.append(np.linspace(low, high, 17))
    return np.unique(np.concatenate(levels))


def _hull_sizes(sample: Sample, hoods: Neighbourhoods, progress: Progress) -> Floats:
    """The hull of the cells in each neighbourhood, as MATLAB used. Too small if they are few."""
    cells, centres = sample.positions(), hoods.positions()
    cells = cells[np.isfinite(cells).all(axis=1)]
    tree = cKDTree(cells[:, : hoods.dimensions])
    points = cells[:, :2] if hoods.flat else cells
    scale = (1000 / sample.microns) ** points.shape[1]

    def measure(rows: NDArray[np.intp]) -> Floats:
        found = tree.query_ball_point(centres[rows][:, : hoods.dimensions], _inside(hoods.radius))
        return np.array([_hull(points[members], hoods.size * scale) for members in found]) / scale

    batches = np.array_split(np.arange(len(centres)), max(1, len(centres) // 500))
    return np.concatenate(
        _in_threads(measure, batches, progress, "Measuring neighbourhoods inside the tissue")
    )


def fill_missing(
    sample: Sample,
    hoods: Neighbourhoods,
    gates: Iterable[GatePath],
    channels: Iterable[str],
    progress: Progress,
) -> None:
    """Add cell types and channels that were created after the neighbourhoods were made."""
    new_gates = [g for g in gates if g not in hoods.gates and g in sample.gates]
    new_channels = [c for c in channels if c not in hoods.channels and c in sample.channels]
    if not new_gates and not new_channels:
        return
    # Blank values add nothing, but averages must know how many cells had one.
    has_value = {name: np.isfinite(sample.channels[name]) for name in new_channels}
    gaps = [c for c in new_channels if not has_value[c].all()]
    columns = [np.where(has_value[name], sample.channels[name], 0) for name in new_channels]
    columns += [sample.gates[path].astype(np.float64) for path in new_gates]
    columns += [has_value[name].astype(np.float64) for name in gaps]
    sums = _totals(sample, hoods.positions(), hoods.radius, hoods.dimensions, columns, progress)
    per_channel, per_gate, known = np.hsplit(
        sums, [len(new_channels), len(new_channels) + len(new_gates)]
    )
    if hoods.averaged:  # MATLAB divided by every cell, even those without a value.
        per_channel = per_channel / np.maximum(hoods.counts, 1)[:, None]
    for name, values in zip(new_channels, per_channel.T, strict=True):
        hoods.channels[name] = values.copy()
    for path, values in zip(new_gates, per_gate.T, strict=True):
        hoods.gates[path] = values.astype(np.int64)
    for name, values in zip(gaps, known.T, strict=True):
        hoods.measured[name] = values.astype(np.int64)


def labels_for_cells(sample: Sample, table: Neighbourhoods, labels: np.ndarray) -> np.ndarray:
    """Give each cell the region of the nearest neighbourhood that it is inside.

    Neighbourhoods that go through the whole thickness are at every depth.
    """
    known, distance, nearest = _nearest_neighbourhood(sample, table)
    result = np.zeros(len(sample), dtype=np.int32)
    result[known] = np.where(np.isfinite(distance), np.append(labels, 0)[nearest], 0)
    return result


def cells_beyond(sample: Sample, table: Neighbourhoods) -> int:
    """How many cells are outside every neighbourhood."""
    return int(np.isinf(_nearest_neighbourhood(sample, table)[1]).sum())


def _nearest_neighbourhood(
    sample: Sample, table: Neighbourhoods
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions = sample.positions()[:, : table.dimensions]
    known = np.isfinite(positions).all(axis=1)
    tree = cKDTree(table.positions()[:, : table.dimensions])
    limit = table.radius if table.radius > 0 else np.inf
    distance, nearest = tree.query(positions[known], distance_upper_bound=limit, workers=-1)
    return known, distance, nearest


def _scan(
    sample: Sample,
    centres: Floats,
    radius: float,
    thickness: float,
    progress: Progress,
    mode: Compatibility,
    spheres: bool,
) -> Neighbourhoods:
    dimensions: Literal[2, 3] = 3 if spheres else 2
    unit = sample.microns / 1000  # millimetres
    if thickness == 0:
        size = np.pi * radius**2 * unit**2
    elif dimensions == 2:
        size = np.pi * radius**2 * thickness * unit**3
    else:
        size = 4 / 3 * np.pi * radius**3 * unit**3
    everything = [np.ones(len(sample))]
    counts = _totals(sample, centres, radius, dimensions, everything, progress)[:, 0]
    hoods = Neighbourhoods(
        channels={axis: centres[:, i].copy() for i, axis in enumerate(AXES)},
        counts=counts.astype(np.int64),
        size=float(size),
        flat=bool(thickness == 0),
        radius=radius,
        dimensions=dimensions,
        mode=mode,
        averaged=mode == "MATLAB slow",
        effective_size=np.full(len(centres), size) if mode == "MATLAB fast" else None,
    )
    fill_missing(sample, hoods, sample.gates, sample.channels, progress)
    return hoods


def _totals(
    sample: Sample,
    centres: Floats,
    radius: float,
    dimensions: int,
    columns: list[Floats],
    progress: Progress,
) -> Floats:
    """Add up each column over the cells around each centre."""
    cells = sample.positions()[:, :dimensions]
    located = np.isfinite(cells).all(axis=1)
    tree, values = cKDTree(cells[located]), np.column_stack(columns)[located]

    def total(rows: NDArray[np.intp]) -> Floats:
        around = cKDTree(centres[rows, :dimensions])
        pairs = around.sparse_distance_matrix(tree, _inside(radius), output_type="ndarray")
        inside = csr_array(
            (np.ones(len(pairs)), (pairs["i"], pairs["j"])), shape=(len(rows), len(values))
        )
        return np.asarray(inside @ values)

    # Neighbouring centres share a batch, which keeps each search small.
    batches = [np.array(b) for b in batched(np.lexsort(centres[:, 1::-1].T), BATCH, strict=False)]
    sums = np.empty((len(centres), values.shape[1]))
    name = f"Finding neighbourhoods in {sample.name}"
    for rows, part in zip(batches, _in_threads(total, batches, progress, name), strict=True):
        sums[rows] = part
    return sums


def _hull(points: Floats, whole: float) -> float:
    if len(points) < 3:
        return whole
    try:
        return float(ConvexHull(points).volume)
    except (QhullError, ValueError):
        # Too few points, or all of them in a line or plane, enclose nothing.
        return 0.0


def _in_threads[T, R](
    work: Callable[[T], R], batches: list[T], progress: Progress, message: str
) -> list[R]:
    results: list[R] = []
    with ThreadPoolExecutor(THREADS) as pool:
        try:
            for result in pool.map(work, batches):
                results.append(result)
                progress(len(results) / len(batches), message)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    return results


def _check_radius(radius: float) -> None:
    if not radius > 0:
        raise ValueError("The radius must be more than 0")


def _extent(sample: Sample) -> tuple[Floats, Floats]:
    if not len(sample):
        raise ValueError(f"{sample.name} has no cells")
    positions = sample.positions()
    return np.nanmin(positions, axis=0), np.nanmax(positions, axis=0)


def _inside(radius: float) -> float:
    """Cells exactly on the edge are outside, and the search would include them."""
    return float(np.nextafter(radius, 0))


def _round(values: Floats) -> Floats:
    """Round halves away from zero, as MATLAB does."""
    return np.copysign(np.floor(np.abs(values) + 0.5), values)
