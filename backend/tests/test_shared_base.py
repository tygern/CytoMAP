"""Changing cell types and channels must update everything worked out from them."""

import numpy as np
import pytest

from cytomap.core.editing import inside_shape, rename_channel, set_channel, set_gate
from cytomap.core.neighbourhoods import fill_missing, raster_scan
from cytomap.core.progress import silent
from cytomap.core.sample import GateShape, Sample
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
