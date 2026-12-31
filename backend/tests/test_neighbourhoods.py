"""Neighbourhoods hold the cells within reach, and know the space that they cover."""

import numpy as np
import pytest
from helpers import App, counted, one_marker, overlapping_tissue, slab, three_cells, tissue
from scipy.spatial import ConvexHull

from cytomap.core.editing import remove_channel, set_channel, set_microns
from cytomap.core.neighbourhoods import cell_centred, effective_size, labels_for_cells, raster_scan
from cytomap.core.prepare import prepare
from cytomap.core.progress import Cancelled, silent
from cytomap.core.sample import Neighbourhoods, Sample


@pytest.mark.parametrize(("thickness", "dimensions"), [(0, 2), (10, 2), (90, 3)])
@pytest.mark.parametrize("scan", ["raster", "cell"])
def test_matches_brute_force(thickness: float, dimensions: int, scan: str) -> None:
    sample, radius = slab(thickness), 30.0
    if scan == "raster":
        hoods = raster_scan(sample, radius, silent)
    else:
        hoods = cell_centred(sample, [("T",)], radius, silent)
        assert len(hoods) == sample.gates[("T",)].sum()
    assert hoods.dimensions == dimensions and hoods.flat == (thickness == 0)
    cells, centres = sample.positions()[:, :dimensions], hoods.positions()[:, :dimensions]
    inside = ((centres[:, None] - cells[None]) ** 2).sum(axis=2) < radius**2
    np.testing.assert_array_equal(hoods.counts, inside.sum(axis=1))
    np.testing.assert_array_equal(hoods.gates[("B",)], (inside & sample.gates[("B",)]).sum(axis=1))
    np.testing.assert_allclose(
        hoods.channels["CD3"], inside @ np.nan_to_num(sample.channels["CD3"]), atol=1e-9
    )

    # The MATLAB calculation used the hull of the cells found.
    scan_again = {"raster": lambda m: raster_scan(sample, radius, silent, m)}
    scan_again["cell"] = lambda m: cell_centred(sample, [("T",)], radius, silent, m)
    old = scan_again[scan]("MATLAB slow")
    if scan == "cell":
        sizes = effective_size(sample, old, silent)
        points = sample.positions()[:, : 2 if hoods.flat else 3]
        unit = 1000 ** points.shape[1]
        for row in np.flatnonzero(hoods.counts > 5)[:20]:
            assert sizes[row] == pytest.approx(ConvexHull(points[inside[row]]).volume / unit)
        assert (sizes[hoods.counts < 3] == hoods.size).all()
    sizes = effective_size(sample, hoods, silent)
    assert (sizes > 0).all()
    assert (sizes <= hoods.size * 1.0001).all()


def test_raster_grid_and_sizes() -> None:
    flat = raster_scan(slab(0), 50, silent)
    assert np.unique(np.diff(np.unique(flat.channels["X"]))).tolist() == [25]
    assert flat.size == pytest.approx(np.pi * 0.05**2)
    assert raster_scan(slab(90), 30, silent).size == pytest.approx(4 / 3 * np.pi * 0.03**3)


def test_new_gates_are_counted_when_needed() -> None:
    sample = slab(0)
    hoods = sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    sample.gates[("New",)] = sample.gates[("T",)].copy()
    prepare([sample], "raster", {("New",): 1}, {})
    np.testing.assert_array_equal(hoods.gates[("New",)], hoods.gates[("T",)])


def test_matlab_modes() -> None:
    sample = slab(0)
    new, slow = (raster_scan(sample, 30, silent, m) for m in ("MATLAB fast", "MATLAB slow"))
    np.testing.assert_allclose(
        slow.channels["CD3"], new.channels["CD3"] / np.maximum(new.counts, 1)
    )
    fast = raster_scan(sample, 30, silent, "MATLAB fast")
    assert (effective_size(sample, fast, silent) == fast.size).all()


def test_can_be_stopped() -> None:
    def stop(fraction: float, message: str = "") -> None:
        raise Cancelled

    with pytest.raises(Cancelled):
        raster_scan(slab(0), 30, stop)


def test_cells_without_a_position_are_left_out() -> None:
    sample = slab(0)
    sample.channels["X"][5] = np.nan
    sample.gates[("T",)][5] = True
    hoods = cell_centred(sample, [("T",)], 30, silent)
    assert len(hoods) == sample.gates[("T",)].sum() - 1
    assert np.isfinite(effective_size(sample, hoods, silent)).all()


def test_positions_in_millimetres_reach_every_cell() -> None:
    sample = slab(0)
    for axis in "XY":
        sample.channels[axis] = sample.channels[axis] / 1000
    hoods = raster_scan(sample, 0.03, silent)
    assert np.ptp(hoods.channels["X"]) > np.ptp(sample.channels["X"]) - 0.016


def test_shape_can_be_chosen_for_all_samples_alike() -> None:
    thin, thick = slab(29), slab(31)
    assert [raster_scan(s, 30, silent).dimensions for s in (thin, thick)] == [2, 3]
    assert [raster_scan(s, 30, silent, spheres=False).dimensions for s in (thin, thick)] == [2, 2]


# Totals and averages


def test_blank_values_do_not_lower_averages() -> None:
    s = one_marker(4)
    s.channels |= {"X": np.zeros(4), "Y": np.zeros(4), "CD3": np.array([10, np.nan, 20, np.nan])}
    hoods = raster_scan(s, 5, silent)
    assert hoods.average("CD3").tolist() == [15]


def test_averages_and_totals_use_only_cells_with_a_value() -> None:
    hoods = counted(three_cells())
    np.testing.assert_array_equal(hoods.average("CD3"), [4, np.nan])
    np.testing.assert_array_equal(hoods.total("CD3"), [12, np.nan])
    hoods = counted(three_cells(), averaged=True)
    # An average of 12 that counted one blank as 0 is a total of 48 over the other three.
    np.testing.assert_array_equal(hoods.average("CD3"), [16, np.nan])
    np.testing.assert_array_equal(hoods.total("CD3"), [48, np.nan])


def test_a_cell_channel_cannot_erase_a_neighbourhood_result() -> None:
    sample = three_cells()
    hoods = counted(sample)
    hoods.set_own("Score", np.array([5, np.inf]))
    np.testing.assert_array_equal(hoods.average("Score"), [5, np.nan])
    with pytest.raises(ValueError, match="already uses the name Score"):
        set_channel(sample, "Score", np.zeros(3))
    remove_channel(sample, "Score")
    assert "Score" in hoods.channels


def test_averages_of_matlab_scans_leave_out_blanks() -> None:
    x = np.array([0.0, 1, 2, 50])
    value = np.array([2.0, np.nan, 6, np.nan])
    sample = Sample(name="S", channels={"X": x, "Y": np.zeros(4), "Z": np.zeros(4), "N": value})
    hoods = cell_centred(sample, [], 5, silent, "MATLAB slow")
    np.testing.assert_allclose(hoods.average("N"), [4, 4, 4, np.nan])
    np.testing.assert_allclose(hoods.total("N"), [8, 8, 8, np.nan])
    np.testing.assert_allclose(hoods.column("N"), [8 / 3, 8 / 3, 8 / 3, 0])


def test_infinite_values_are_not_measurements() -> None:
    sample = overlapping_tissue()
    sample.channels["CD3"][:300] = np.inf
    hoods = raster_scan(sample, 20, silent)
    assert isinstance(hoods, Neighbourhoods)
    assert np.nanmax(hoods.average("CD3")) <= 10


# Shape and size


def test_sizes_follow_the_unit_of_the_positions() -> None:
    sample = three_cells()
    hoods = counted(sample)
    set_microns(sample, 1000)
    assert hoods.size == 2e6


def test_regions_reach_only_cells_inside_the_neighbourhoods_at_any_depth() -> None:
    sample = Sample(
        name="S",
        channels={
            "X": np.array([0.0, 9, 11, 40, 50]),
            "Y": np.zeros(5),
            "Z": np.array([0.0, 100, 0, 0, 100]),
        },
        gates={("C",): np.array([True, False, False, True, False])},
    )
    hoods = cell_centred(sample, [("C",)], 10, silent, spheres=False)
    labels = labels_for_cells(sample, hoods, np.array([1, 2], np.int32))
    np.testing.assert_array_equal(labels, [1, 1, 0, 2, 0])


def test_spheres_near_the_faces_are_cut_off_exactly() -> None:
    random = np.random.default_rng(1)
    n = 40_000
    sample = Sample(
        name="S",
        channels={
            "X": random.uniform(0, 100, n),
            "Y": random.uniform(0, 100, n),
            "Z": random.uniform(0, 200, n),
        },
    )
    p = sample.positions()
    sample.gates[("Mid",)] = (np.abs(p[:, :2] - 50) < 30).all(axis=1) & (random.random(n) < 0.1)
    hoods = cell_centred(sample, [("Mid",)], 10, silent, spheres=True)
    z, r = hoods.channels["Z"], 10
    beyond = np.clip(r - z, 0, r), np.clip(r - 200 + z, 0, r)
    cap = [np.pi * h**2 * (3 * r - h) / 3 for h in beyond]
    exact = hoods.size - (cap[0] + cap[1]) / 1e9
    np.testing.assert_allclose(effective_size(sample, hoods, silent), exact, rtol=0.02)


def test_a_very_thin_section_has_no_more_than_its_own_volume() -> None:
    x, y, z = (a.ravel() for a in np.meshgrid(np.arange(21.0), np.arange(21.0), [0, 0.1]))
    sample = Sample(name="S", channels={"X": x, "Y": y, "Z": z})
    hoods = cell_centred(sample, [], 10, silent, spheres=True)
    slab = np.pi * 100 * 0.1 / 1e9
    assert effective_size(sample, hoods, silent).max() <= slab * 1.02


def test_samples_get_the_same_shape_of_neighbourhood() -> None:
    app = App(tissue("A", depth=29.5), tissue("BB", depth=31))
    result = app.ok("neighbourhoods.neighbourhoods", radius=30)
    shapes = {s.neighbourhoods["raster"].dimensions for s in app.project.samples.values()}
    assert shapes == {2} and "columns" in result["notes"][0]
