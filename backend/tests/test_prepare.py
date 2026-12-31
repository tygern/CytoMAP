"""Counts and values are put on scales that can be compared, without inventing any."""

import numpy as np
import pytest
from helpers import mixed_tissue, nearby, overlapping_tissue, slab

from cytomap.core.neighbourhoods import raster_scan
from cytomap.core.prepare import IntensityNormalisation, Normalisation, prepare
from cytomap.core.progress import silent


def test_prepare_normalises() -> None:
    sample = slab(0)
    hoods = sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    used = hoods.gates[("B",)] > 0

    def column(counts: Normalisation) -> np.ndarray:
        return prepare([sample], "raster", {("B",): 2}, {}, counts=counts).values[:, 0] / 2

    raw = hoods.gates[("B",)][used]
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
    np.testing.assert_allclose(average.values[:, 0], hoods.average("CD3")[kept])


def test_prepare_across_samples() -> None:
    one, two = slab(0, seed=1), slab(0, seed=2)
    two.channels["CD3"] = two.channels["CD3"] * 100
    how = {"intensities": IntensityNormalisation.MAXIMUM}
    apart = prepare([one, two], "cells", {("T",): 1}, {"CD3": 1}, **how)
    together = prepare([one, two], "cells", {("T",): 1}, {"CD3": 1}, per_sample=False, **how)
    first = apart.sample_of_row == 0
    assert np.nanmax(apart.values[first, 1]) == 1
    assert np.nanmax(together.values[first, 1]) < 0.5
    back = apart.scatter(1, np.ones(len(apart.values), np.int32), len(two))
    np.testing.assert_array_equal(back == 1, two.gates[("T",)])


AVERAGE = IntensityNormalisation.AVERAGE


def test_averages_leave_out_blank_values() -> None:
    sample = mixed_tissue()
    sample.channels["Size"][::3] = np.nan
    sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    table = sample.neighbourhoods["raster"]
    found = prepare([sample], "raster", {}, {"Size": 1}, intensities=AVERAGE, drop_empty=False)
    near = nearby(sample, table.positions(), 30)
    size = sample.channels["Size"]
    for row in range(0, len(table), 7):
        own = size[near[row]]
        own = own[np.isfinite(own)]
        expected = own.mean() if len(own) else np.nan
        np.testing.assert_allclose(found.values[row, 0], expected, rtol=1e-9)


def test_constant_columns_stay_zero_when_standardised() -> None:
    sample = mixed_tissue()
    sample.channels["Same"] = np.full(len(sample), 0.1)
    sample.channels["Tiny"] = 1e-12 * np.arange(len(sample))
    found = prepare([sample], "cells", {}, {"Same": 1, "Tiny": 1})
    assert (found.values[:, 0] == 0).all()
    np.testing.assert_allclose(found.values[:, 1].std(ddof=1), 1)


def test_density_is_scaled_within_each_sample_when_asked() -> None:
    few, many = mixed_tissue(1, 300), mixed_tissue(2, 3000)
    for sample in (few, many):
        sample.neighbourhoods["raster"] = raster_scan(sample, 40, silent)
    how = Normalisation.COMPOSITION_AND_DENSITY
    alone = prepare([few], "raster", {("T",): 1, ("B",): 1}, {}, counts=how)
    both = prepare([few, many], "raster", {("T",): 1, ("B",): 1}, {}, counts=how)
    np.testing.assert_allclose(both.values[both.sample_of_row == 0], alone.values)
    shared = prepare(
        [few, many], "raster", {("T",): 1, ("B",): 1}, {}, counts=how, per_sample=False
    )
    assert shared.values[shared.sample_of_row == 0, 2].max() < 0.2


def test_repeated_last_names_are_written_in_full() -> None:
    sample = mixed_tissue()
    for top in (("T",), ("B",)):
        sample.gates[(*top, "Active")] = sample.gates[top] & (sample.channels["Size"] > 1.5)
    found = prepare([sample], "cells", {("T", "Active"): 1, ("B", "Active"): 1, ("T",): 1}, {})
    assert found.names == ["T/Active", "B/Active", "T"]
    assert found.find("B/Active") == 1


def test_nothing_measured_is_blank_and_not_negative() -> None:
    sample = overlapping_tissue()
    sample.channels["CD3"] = np.where(sample.channels["X"] < 50, np.nan, 5.0)
    sample.neighbourhoods["raster"] = raster_scan(sample, 5, silent)
    binary = IntensityNormalisation.BINARY
    data = prepare([sample], "raster", {}, {"CD3": 1}, intensities=binary, drop_empty=False)
    known = sample.neighbourhoods["raster"].known("CD3")
    np.testing.assert_array_equal(np.isnan(data.values[:, 0]), known == 0)
    assert (data.values[known > 0] == 1).all()


@pytest.mark.parametrize(
    "how", [IntensityNormalisation.MAXIMUM, IntensityNormalisation.FOLD_CHANGE]
)
def test_dividing_by_nothing_is_refused_by_name(how: IntensityNormalisation) -> None:
    sample = overlapping_tissue()
    sample.channels["Depth"] = sample.channels["X"] - sample.channels["X"].max()
    with pytest.raises(ValueError, match="S: .* means nothing for Depth"):
        prepare([sample], "cells", {}, {"Depth": 1}, intensities=how)
    sample.gates[("None",)] = np.zeros(len(sample), dtype=bool)
    counts = Normalisation(str(how))
    sample.neighbourhoods["raster"] = raster_scan(sample, 10, silent)
    data = prepare([sample], "raster", {("None",): 1, ("T",): 1}, {}, counts=counts)
    assert (data.values[:, 0] == 0).all()
