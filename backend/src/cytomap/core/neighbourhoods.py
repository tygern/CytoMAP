"""Count the cells, and add up their marker intensities, around points in the tissue."""

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from os import process_cpu_count
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.spatial import ConvexHull, QhullError, cKDTree

from cytomap.core.progress import Progress
from cytomap.core.sample import AXES, GatePath, Neighbourhoods, Sample

Compatibility = Literal["Corrected", "MATLAB fast", "MATLAB slow"]
Floats = NDArray[np.float64]

BATCH = 2000
THREADS = min(8, process_cpu_count() or 1)


def raster_scan(
    sample: Sample, radius: float, progress: Progress, mode: Compatibility = "Corrected"
) -> Neighbourhoods:
    """Neighbourhoods on a regular grid, half a radius apart."""
    _check_radius(radius)
    low, high = (_round(edge) for edge in _extent(sample))
    thickness = high[2] - low[2]
    step = radius / 2
    x, y = (np.arange(low[i], high[i] + step * 1e-9, step) for i in (0, 1))
    if thickness >= radius:
        z = np.arange(low[2], high[2] + step * 1e-9, step)
    else:
        z = np.array([low[2] + thickness / 2])
    grid = np.meshgrid(x, y, z, indexing="ij")
    centres = np.column_stack([axis.ravel() for axis in grid])
    return _scan(sample, centres, radius, thickness, progress, mode)


def cell_centred(
    sample: Sample,
    gates: list[GatePath],
    radius: float,
    progress: Progress,
    mode: Compatibility = "Corrected",
) -> Neighbourhoods:
    """One neighbourhood around every cell in any of ``gates``, or every cell if there are none."""
    _check_radius(radius)
    chosen = np.ones(len(sample), dtype=np.bool_)
    if gates:
        chosen = np.any([sample.gates[gate] for gate in gates], axis=0)
    if not chosen.any():
        raise ValueError(f"{sample.name} has no cells of the chosen types")
    low, high = _extent(sample)
    return _scan(sample, sample.positions()[chosen], radius, high[2] - low[2], progress, mode)


def effective_size(sample: Sample, hoods: Neighbourhoods, progress: Progress) -> Floats:
    """Area or volume of the convex hull of each neighbourhood's cells.

    This is the part of the neighbourhood inside the tissue, so it corrects for tissue edges.
    """
    if hoods.effective_size is not None:
        return hoods.effective_size
    cells, centres = sample.positions(), hoods.positions()
    tree = cKDTree(cells[:, : hoods.dimensions])
    points = cells[:, :2] if hoods.flat else cells
    scale = 1000 ** points.shape[1]

    def measure(rows: NDArray[np.intp]) -> Floats:
        found = tree.query_ball_point(centres[rows][:, : hoods.dimensions], _inside(hoods.radius))
        return np.array([_hull(points[members], hoods.size * scale) for members in found]) / scale

    batches = np.array_split(np.arange(len(centres)), max(1, len(centres) // 500))
    hoods.effective_size = np.concatenate(
        _in_threads(measure, batches, progress, "Measuring neighbourhoods inside the tissue")
    )
    return hoods.effective_size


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
    gaps = [] if hoods.averaged else [c for c in new_channels if np.isnan(sample.channels[c]).any()]
    columns = [np.nan_to_num(sample.channels[name]) for name in new_channels]
    columns += [sample.gates[path].astype(np.float64) for path in new_gates]
    columns += [(~np.isnan(sample.channels[name])).astype(np.float64) for name in gaps]
    sums = _totals(sample, hoods.positions(), hoods.radius, hoods.dimensions, columns, progress)
    per_channel, per_gate, known = np.hsplit(
        sums, [len(new_channels), len(new_channels) + len(new_gates)]
    )
    if hoods.averaged:
        per_channel = per_channel / np.maximum(hoods.counts, 1)[:, None]
    for name, values in zip(new_channels, per_channel.T, strict=True):
        hoods.channels[name] = values.copy()
    for path, values in zip(new_gates, per_gate.T, strict=True):
        hoods.gates[path] = values.astype(np.int64)
    for name, values in zip(gaps, known.T, strict=True):
        hoods.measured[name] = values.astype(np.int64)


def _scan(
    sample: Sample,
    centres: Floats,
    radius: float,
    thickness: float,
    progress: Progress,
    mode: Compatibility,
) -> Neighbourhoods:
    # Neighbourhoods in thin tissue are columns through its whole thickness.
    dimensions: Literal[2, 3] = 3 if thickness >= radius else 2
    if thickness == 0:
        size = np.pi * radius**2 / 1000**2
    elif dimensions == 2:
        size = np.pi * radius**2 * thickness / 1000**3
    else:
        size = 4 / 3 * np.pi * radius**3 / 1000**3
    everything = [np.ones(len(sample))]
    counts = _totals(sample, centres, radius, dimensions, everything, progress)[:, 0]
    hoods = Neighbourhoods(
        channels={axis: centres[:, i].copy() for i, axis in enumerate(AXES)},
        counts=counts.astype(np.int64),
        size=float(size),
        flat=bool(thickness == 0),
        radius=radius,
        dimensions=dimensions,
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
