"""Drawing cell types, and what happens when they or their channels are replaced."""

import numpy as np
import pytest
from helpers import App, client_for, four_cells, one_marker, run_on, small, tissue

from cytomap.analyses import manage
from cytomap.core.editing import inside_shape, set_channel, set_gate
from cytomap.core.gating import cells_in_polygon
from cytomap.core.neighbourhoods import fill_missing, raster_scan
from cytomap.core.progress import silent
from cytomap.core.sample import GateShape
from cytomap.project import Project

SQUARE = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)


def test_boundary_counts_as_inside() -> None:
    x = np.array([5, 0, 10, 10.001, -1])
    y = np.array([5, 5, 10, 5, 5])
    assert cells_in_polygon(x, y, SQUARE).tolist() == [True, True, True, False, False]


def test_missing_positions_are_outside() -> None:
    assert not cells_in_polygon(np.array([np.nan]), np.array([5.0]), SQUARE).any()


@pytest.mark.parametrize("vertices", [SQUARE[:2], SQUARE[[0, 2, 1, 3]], np.full((3, 2), np.nan)])
def test_rejects_unusable_polygons(vertices: np.ndarray) -> None:
    with pytest.raises(ValueError):
        cells_in_polygon(np.zeros(1), np.zeros(1), vertices)


def test_gate_edges_are_straight_on_a_log_axis() -> None:
    s = one_marker(3)
    s.channels |= {"X": np.array([5.0, 5, 5]), "CD3": np.array([30.0, 40, 0])}
    # On a log axis the middle of the sloping edge from 10 to 100 is at 31.6.
    shape = GateShape(("X", "CD3"), [(0, 1), (10, 1), (10, 100), (0, 10)], (False, True))
    assert inside_shape(s, shape).tolist() == [True, False, False]


def test_a_gate_on_neighbourhoods_keeps_to_the_cell_types_shown() -> None:
    app = App(tissue(share=0.02))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    corners = [[-50, -50], [450, -50], [450, 450], [-50, 450]]
    gate = {"x": {"name": "X"}, "y": {"name": "Y"}, "vertices": corners, "data": "raster"}
    gate |= {"parents": [["T"]]}
    count = app.client.post("/api/samples/0/gate-preview", json=gate).json()
    made = app.client.post("/api/gates", json=gate | {"samples": [0], "name": "Drawn"})
    assert made.status_code == 200, made.text
    hoods = app.project.samples[0].neighbourhoods["raster"]
    np.testing.assert_array_equal(hoods.labels["Drawn"] == 1, hoods.gates[("T",)] > 0)
    assert 0 < count["inside"] == hoods.labels["Drawn"].sum() < len(hoods)


def test_replacing_a_cell_type_counts_it_again_and_shrinks_what_is_inside() -> None:
    s = one_marker()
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


def test_replacing_a_channel_keeps_cells_but_drops_the_outline() -> None:
    s = one_marker()
    shape = GateShape(("CD3", "Y"), [(0, 0), (500, 0), (500, 100), (0, 100)])
    set_gate(s, ("Low",), inside_shape(s, shape), shape)
    before = s.gates[("Low",)].copy()
    assert set_channel(s, "CD3", s.channels["CD3"] / 10) == ["Low"]
    assert np.array_equal(before, s.gates[("Low",)]) and not s.shapes


def test_replacing_a_channel_reports_lost_outlines() -> None:
    sample = small()
    sample.shapes[("T",)] = GateShape(("X", "CD3"), [(0, 0), (1, 0), (1, 1)])
    result, _ = run_on(
        manage.equation,
        lambda s: manage.EquationOptions(samples=s, name="CD3", equation="1", replace=True),
        sample,
    )
    assert "T kept the same cells" in result.notes[0] and not sample.shapes


def test_deleting_a_channel_reports_gates_drawn_on_it() -> None:
    sample = four_cells()
    sample.channels["CD3"] = np.ones(4)
    sample.gates[("T",)] = np.ones(4) > 0
    sample.shapes[("T",)] = GateShape(("X", "CD3"), [(0, 0), (9, 0), (9, 9)])
    client = client_for(Project([sample]))
    found = client.post("/api/channels", json={"samples": [0], "name": "CD3"}).json()
    assert "T kept the same cells" in found["warnings"][0]
    assert sample.gates[("T",)].all()
