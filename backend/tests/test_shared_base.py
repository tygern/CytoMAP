"""Changing cell types and channels must update everything worked out from them."""

import numpy as np
import pytest

from cytomap.core.editing import (
    inside_shape,
    remove_channel,
    rename_channel,
    set_channel,
    set_gate,
    set_microns,
    set_neighbourhoods,
)
from cytomap.core.neighbourhoods import fill_missing, raster_scan
from cytomap.core.progress import silent
from cytomap.core.sample import GateShape, Neighbourhoods, Sample, Surface
from cytomap.project import Project


def sample(n: int = 200) -> Sample:
    random = np.random.default_rng(0)
    made = Sample(
        name="S",
        channels={
            "X": random.uniform(0, 100, n),
            "Y": random.uniform(0, 100, n),
            "Z": np.zeros(n),
            "CD3": random.uniform(1, 1000, n),
        },
    )
    made.gates[("T",)] = made.channels["X"] < 50
    return made


def test_replacing_a_cell_type_counts_it_again_and_shrinks_what_is_inside() -> None:
    s = sample()
    drawn = GateShape(("CD3", "Y"), [(0, 0), (500, 0), (500, 100), (0, 100)])
    set_gate(s, ("T", "Low"), inside_shape(s, drawn) & s.gates[("T",)], drawn)
    set_gate(s, ("T", "Given"), s.gates[("T",)].copy())
    s.neighbourhoods["raster"] = hoods = raster_scan(s, 20, silent)
    smaller = s.channels["X"] < 25
    set_gate(s, ("T",), smaller)
    for path in s.gates:
        assert path not in hoods.gates
        assert not (s.gates[path] & ~smaller).any()
    fill_missing(s, hoods, s.gates, [], silent)
    fresh = raster_scan(s, 20, silent)
    for path in s.gates:
        assert np.array_equal(hoods.gates[path], fresh.gates[path])


def test_renaming_a_channel_keeps_its_gates_working() -> None:
    s = sample()
    shape = GateShape(("CD3", "Y"), [(0, 0), (500, 0), (500, 100), (0, 100)])
    set_gate(s, ("Low",), inside_shape(s, shape), shape)
    rename_channel(s, "CD3", "CD3e")
    assert np.array_equal(inside_shape(s, s.shapes[("Low",)]), s.gates[("Low",)])


def test_replacing_a_channel_keeps_cells_but_drops_the_outline() -> None:
    s = sample()
    shape = GateShape(("CD3", "Y"), [(0, 0), (500, 0), (500, 100), (0, 100)])
    set_gate(s, ("Low",), inside_shape(s, shape), shape)
    before = s.gates[("Low",)].copy()
    assert set_channel(s, "CD3", s.channels["CD3"] / 10) == ["Low"]
    assert np.array_equal(before, s.gates[("Low",)]) and not s.shapes


def test_gate_edges_are_straight_on_a_log_axis() -> None:
    s = sample(3)
    s.channels |= {"X": np.array([5.0, 5, 5]), "CD3": np.array([30.0, 40, 0])}
    # On a log axis the middle of the sloping edge from 10 to 100 is at 31.6.
    shape = GateShape(("X", "CD3"), [(0, 1), (10, 1), (10, 100), (0, 10)], (False, True))
    assert inside_shape(s, shape).tolist() == [True, False, False]


def test_blank_values_do_not_lower_averages() -> None:
    s = sample(4)
    s.channels |= {"X": np.zeros(4), "Y": np.zeros(4), "CD3": np.array([10, np.nan, 20, np.nan])}
    hoods = raster_scan(s, 5, silent)
    assert hoods.average("CD3").tolist() == [15]


def test_failed_work_changes_nothing() -> None:
    project = Project([sample()])
    s = project.samples[0]
    before = dict(s.gates), dict(s.channels)
    with pytest.raises(ValueError, match="3 values"), project.all_or_nothing():
        set_gate(s, ("T",), np.zeros(len(s), bool))
        del project.samples[0]
        s.channels["Bad"] = np.zeros(3)
        project.samples[0] = s
    assert (s.gates, s.channels) == before and project.samples[0] is s


def hoods_of(sample: Sample, averaged: bool = False) -> Neighbourhoods:
    hoods = Neighbourhoods(
        channels={a: np.zeros(2) for a in "XYZ"} | {"CD3": np.array([12.0, 0])},
        counts=np.array([4, 2]),
        measured={"CD3": np.array([3, 0])},
        averaged=averaged,
        flat=True,
        size=2.0,
    )
    sample.neighbourhoods["raster"] = hoods
    return hoods


def plain() -> Sample:
    return Sample(name="S", channels={a: np.arange(3.0) for a in ("X", "Y", "Z", "CD3")})


def test_averages_and_totals_use_only_cells_with_a_value() -> None:
    hoods = hoods_of(plain())
    np.testing.assert_array_equal(hoods.average("CD3"), [4, np.nan])
    np.testing.assert_array_equal(hoods.total("CD3"), [12, np.nan])
    hoods = hoods_of(plain(), averaged=True)
    # An average of 12 that counted one blank as 0 is a total of 48 over the other three.
    np.testing.assert_array_equal(hoods.average("CD3"), [16, np.nan])
    np.testing.assert_array_equal(hoods.total("CD3"), [48, np.nan])


def test_a_cell_channel_cannot_erase_a_neighbourhood_result() -> None:
    sample = plain()
    hoods = hoods_of(sample)
    hoods.set_own("Score", np.array([5, np.inf]))
    np.testing.assert_array_equal(hoods.average("Score"), [5, np.nan])
    with pytest.raises(ValueError, match="already uses the name Score"):
        set_channel(sample, "Score", np.zeros(3))
    remove_channel(sample, "Score")
    assert "Score" in hoods.channels


def test_undefined_values_become_blank() -> None:
    sample = plain()
    set_channel(sample, "Ratio", np.array([1, np.inf, -np.inf]))
    np.testing.assert_array_equal(sample.channels["Ratio"], [1, np.nan, np.nan])


def test_replacing_a_scan_clears_the_regions_cells_got_from_it() -> None:
    sample = plain()
    hoods_of(sample).labels["R"] = np.array([1, 2], np.int32)
    sample.labels |= {"R": np.ones(3, np.int32), "Other": np.ones(3, np.int32)}
    assert set_neighbourhoods(sample, "raster", None)
    assert list(sample.labels) == ["Other"] and not sample.neighbourhoods


def test_surfaces_follow_their_channel() -> None:
    sample = plain()
    faces = np.array([[0, 1], [1, 2], [2, 0]], np.int32)
    sample.surfaces["W"] = Surface(np.eye(3)[:, :2], faces, 1, 1, 1, axes=("CD3", "Y"))
    rename_channel(sample, "CD3", "Marker")
    assert sample.surfaces["W"].axes == ("Marker", "Y")
    set_channel(sample, "Marker", np.zeros(3))
    assert sample.surfaces["W"].axes == ("Marker (earlier)", "Y")


def test_sizes_follow_the_unit_of_the_positions() -> None:
    sample = plain()
    hoods = hoods_of(sample)
    set_microns(sample, 1000)
    assert hoods.size == 2e6
