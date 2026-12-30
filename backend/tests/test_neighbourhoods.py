"""Compare with a slow, obvious calculation."""

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from cytomap.core.neighbourhoods import cell_centred, effective_size, raster_scan
from cytomap.core.prepare import IntensityNormalisation, Normalisation, prepare
from cytomap.core.progress import Cancelled, silent
from cytomap.core.sample import Sample

T, B = ("T",), ("B",)


def tissue(thickness: float, n: int = 400, seed: int = 1) -> Sample:
    rng = np.random.default_rng(seed)
    marker = rng.lognormal(size=n)
    marker[3] = np.nan
    return Sample(
        name="s",
        channels={
            "X": rng.uniform(-100, 100, n),
            "Y": rng.uniform(0, 150, n),
            "Z": rng.uniform(0, thickness, n),
            "CD3": marker,
        },
        gates={T: rng.random(n) < 0.3, B: rng.random(n) < 0.1},
    )


@pytest.mark.parametrize(("thickness", "dimensions"), [(0, 2), (10, 2), (90, 3)])
@pytest.mark.parametrize("scan", ["raster", "cell"])
def test_matches_brute_force(thickness: float, dimensions: int, scan: str) -> None:
    sample, radius = tissue(thickness), 30.0
    if scan == "raster":
        hoods = raster_scan(sample, radius, silent)
    else:
        hoods = cell_centred(sample, [T], radius, silent)
        assert len(hoods) == sample.gates[T].sum()
    assert hoods.dimensions == dimensions and hoods.flat == (thickness == 0)
    cells, centres = sample.positions()[:, :dimensions], hoods.positions()[:, :dimensions]
    inside = ((centres[:, None] - cells[None]) ** 2).sum(axis=2) < radius**2
    np.testing.assert_array_equal(hoods.counts, inside.sum(axis=1))
    np.testing.assert_array_equal(hoods.gates[B], (inside & sample.gates[B]).sum(axis=1))
    np.testing.assert_allclose(
        hoods.channels["CD3"], inside @ np.nan_to_num(sample.channels["CD3"]), atol=1e-9
    )

    sizes = effective_size(sample, hoods, silent)
    points = sample.positions()[:, : 2 if hoods.flat else 3]
    unit = 1000 ** points.shape[1]
    for row in np.flatnonzero(hoods.counts > 5)[:20]:
        assert sizes[row] == pytest.approx(ConvexHull(points[inside[row]]).volume / unit)
    assert (sizes[hoods.counts < 3] == hoods.size).all()
    assert (sizes <= hoods.size * 1.0001).all()


def test_raster_grid_and_sizes() -> None:
    flat = raster_scan(tissue(0), 50, silent)
    assert np.unique(np.diff(np.unique(flat.channels["X"]))).tolist() == [25]
    assert flat.size == pytest.approx(np.pi * 0.05**2)
    assert raster_scan(tissue(90), 30, silent).size == pytest.approx(4 / 3 * np.pi * 0.03**3)


def test_new_gates_are_counted_when_needed() -> None:
    sample = tissue(0)
    hoods = sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    sample.gates[("New",)] = sample.gates[T].copy()
    prepare([sample], "raster", {("New",): 1}, {})
    np.testing.assert_array_equal(hoods.gates[("New",)], hoods.gates[T])


def test_matlab_modes() -> None:
    sample = tissue(0)
    new, slow = (raster_scan(sample, 30, silent, m) for m in ("Corrected", "MATLAB slow"))
    np.testing.assert_allclose(
        slow.channels["CD3"], new.channels["CD3"] / np.maximum(new.counts, 1)
    )
    fast = raster_scan(sample, 30, silent, "MATLAB fast")
    assert (effective_size(sample, fast, silent) == fast.size).all()


def test_can_be_stopped() -> None:
    def stop(fraction: float, message: str = "") -> None:
        raise Cancelled

    with pytest.raises(Cancelled):
        raster_scan(tissue(0), 30, stop)


def test_prepare_normalises() -> None:
    sample = tissue(0)
    hoods = sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    used = hoods.gates[B] > 0

    def column(counts: Normalisation) -> np.ndarray:
        return prepare([sample], "raster", {B: 2}, {}, counts=counts).values[:, 0] / 2

    raw = hoods.gates[B][used]
    np.testing.assert_allclose(column(Normalisation.RAW), raw)
    np.testing.assert_allclose(column(Normalisation.COMPOSITION), raw / hoods.counts[used])
    np.testing.assert_allclose(column(Normalisation.DENSITY), raw / hoods.size)
    np.testing.assert_allclose(column(Normalisation.MAXIMUM), raw / raw.max())
    np.testing.assert_allclose(column(Normalisation.FOLD_CHANGE), raw / raw.mean())
    np.testing.assert_allclose(
        column(Normalisation.STANDARDISED), (raw - raw.mean()) / raw.std(ddof=1)
    )
    # A single cell counts as present, which MATLAB got wrong.
    assert (column(Normalisation.BINARY) == 1).all() and (raw == 1).any()

    average = prepare(
        [sample], "raster", {}, {"CD3": 1}, intensities=IntensityNormalisation.AVERAGE
    )
    kept = hoods.channels["CD3"] > 0
    np.testing.assert_allclose(average.values[:, 0], (hoods.channels["CD3"] / hoods.counts)[kept])


def test_prepare_across_samples() -> None:
    one, two = tissue(0, seed=1), tissue(0, seed=2)
    two.channels["CD3"] = two.channels["CD3"] * 100
    how = {"intensities": IntensityNormalisation.MAXIMUM}
    apart = prepare([one, two], "cells", {T: 1}, {"CD3": 1}, **how)
    together = prepare([one, two], "cells", {T: 1}, {"CD3": 1}, per_sample=False, **how)
    first = apart.sample_of_row == 0
    assert np.nanmax(apart.values[first, 1]) == 1
    assert np.nanmax(together.values[first, 1]) < 0.5
    back = apart.scatter(1, np.ones(len(apart.values), np.int32), len(two))
    np.testing.assert_array_equal(back == 1, two.gates[T])
