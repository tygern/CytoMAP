"""Making samples from others, merging them, and changing their columns."""

from typing import Any

import numpy as np
import pytest
from helpers import (
    App,
    T,
    cells,
    counted,
    overlapping_tissue,
    region,
    run_on,
    small,
    three_cells,
    tissue,
    two_places,
)

from cytomap.analyses import manage
from cytomap.core.editing import inside_shape, merge, set_channel, set_neighbourhoods, subset
from cytomap.core.neighbourhoods import raster_scan
from cytomap.core.progress import silent
from cytomap.core.sample import GateShape, Sample


def test_a_new_sample_says_which_regions_it_left_out() -> None:
    app = App(two_places(gates={"T": [1] * 8}))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    region(app, "R")
    notes = app.ok("manage.new_sample", name="New", cell_types=[T])["notes"]
    assert "Left out regions of neighbourhoods: R" in " ".join(notes)


def test_discarded_neighbourhoods_take_their_regions_with_them() -> None:
    sample = overlapping_tissue()
    sample.neighbourhoods["raster"] = raster_scan(sample, 10, silent)
    sample.neighbourhoods["raster"].labels["R"] = np.ones(1, np.int32)
    ones = np.ones(len(sample), np.int32)
    sample.labels |= {"R": ones, "Cells": ones}
    assert list(subset(sample, sample.gates[("T",)], "Part").labels) == ["Cells"]


def test_merging_overlapping_samples() -> None:
    first = small(CD3=[1, 10, np.nan, 1], X=[0, 10, 20, 0], Y=[0, 0, 5, 0])
    second = small("S2", CD3=[1, 10, np.nan, 1], X=[7, 10, 20, 0], Y=[0, 0, 5, 0])
    second.gates = {("T",): np.array([False, False, True, False])}
    second.channels["Extra"] = np.zeros(4)
    # The first sample has two cells at 0, 0 and the second has one. The rest are 10, 20 and 7.
    merged, notes = merge([first, second], "M")
    assert sorted(merged.channels["X"].tolist()) == [0, 0, 7, 10, 20]
    at = {x: i for i, x in enumerate(merged.channels["X"].tolist()) if x}
    assert [bool(merged.gates[("T",)][at[x]]) for x in (7, 10, 20)] == [False, True, True]
    text = " ".join(notes)
    assert "3 cells were in more than one sample" in text
    assert "Left out channels that some samples do not have: Extra" in text
    assert "CD3 is not in S2" in text


def test_merging_keeps_cells_that_disagree_in_a_channel_that_one_lacks() -> None:
    def at(name: str, x: float, **more: float) -> Sample:
        channels = {"X": x, "Y": 0.0, "Z": 0.0} | more
        return Sample(name=name, channels={k: np.array([v]) for k, v in channels.items()})

    samples = [at("A", 0, M=1), at("B", 0, M=2), at("C", 10)]
    merged, notes = merge(samples, "All")
    assert len(merged) == 3 and any("different cells" in note for note in notes)
    merged, _ = merge([at("A", 0, M=1), at("B", 0, M=1), at("C", 0)], "All")
    assert len(merged) == 1


def test_merging_does_not_choose_between_conflicting_regions() -> None:
    whole = overlapping_tissue(name="Whole")
    part = subset(whole, whole.gates[("T",)], "Part")
    whole.labels["R"] = np.ones(len(whole), np.int32)
    part.labels["R"] = np.where(part.channels["Y"] < 50, 1, 2).astype(np.int32)
    for order in ([whole, part], [part, whole]):
        merged, notes = merge(order, "M")
        clash = (merged.channels["X"] < 40) & (merged.channels["Y"] >= 50)
        np.testing.assert_array_equal(merged.labels["R"], np.where(clash, 0, 1))
        assert any("different regions of R" in note for note in notes)


def test_rotate_and_move() -> None:
    sample = small()
    sample.neighbourhoods["raster"] = raster_scan(sample, 10, silent)
    corners = [(-1.0, -1.0), (12.0, -1.0), (12.0, 2.0), (-1.0, 2.0)]
    sample.shapes[("T",)] = GateShape(("X", "Y"), corners)
    sample.shapes[("CD3",)] = GateShape(("X", "CD3"), corners)
    result, _ = run_on(
        manage.move, lambda s: manage.MoveOptions(samples=s, angle=90, x=100), sample
    )
    # Anticlockwise about 15, 2.5: what was to the left is now below.
    np.testing.assert_allclose(sample.channels["X"], [117.5, 117.5, 112.5, 112.5])
    np.testing.assert_allclose(sample.channels["Y"], [-12.5, -2.5, 7.5, 17.5])
    inside = inside_shape(sample, sample.shapes[("T",)])
    np.testing.assert_array_equal(inside, sample.gates[("T",)])
    assert ("CD3",) not in sample.shapes and not sample.neighbourhoods
    text = " ".join(result.notes)
    assert "CD3 kept the same cells" in text and "neighbourhoods of S were cleared" in text
    with pytest.raises(ValueError, match="Enter an angle"):
        run_on(manage.move, lambda s: manage.MoveOptions(samples=s), sample)


def test_undefined_values_become_blank() -> None:
    sample = three_cells()
    set_channel(sample, "Ratio", np.array([1, np.inf, -np.inf]))
    np.testing.assert_array_equal(sample.channels["Ratio"], [1, np.nan, np.nan])


# What goes with the neighbourhoods


def test_remade_cell_types_are_counted_again() -> None:
    app = App(tissue())
    s = app.project.samples[0]
    app.ok("neighbourhoods.neighbourhoods", radius=40)
    low = {"channel": "X", "groups": [{"name": "Zone", "values": "0 to 100"}]}
    app.ok("neighbourhoods.cell_types_from_values", **low)
    zone = {"cell_types": [{"path": ["Zone"]}], "number": "Choose myself", "n_clusters": 2}
    app.ok("neighbourhoods.cluster", name="One", **zone)
    high = {"channel": "X", "groups": [{"name": "Zone", "values": "250 to 400"}]}
    refused = app.run("neighbourhoods.cell_types_from_values", **high)
    assert refused["status"] == "failed" and "already has" in refused["message"]
    assert s.channels["X"][s.gates[("Zone",)]].max() <= 100
    app.ok("neighbourhoods.cell_types_from_values", **high, replace=True)
    app.ok("neighbourhoods.cluster", name="Two", **zone)
    np.testing.assert_array_equal(
        s.neighbourhoods["raster"].gates[("Zone",)], raster_scan(s, 40, silent).gates[("Zone",)]
    )


def test_replacing_a_scan_clears_the_regions_cells_got_from_it() -> None:
    sample = three_cells()
    counted(sample).labels["R"] = np.array([1, 2], np.int32)
    sample.labels |= {"R": np.ones(3, np.int32), "Other": np.ones(3, np.int32)}
    assert set_neighbourhoods(sample, "raster", None)
    assert list(sample.labels) == ["Other"] and not sample.neighbourhoods


def test_a_new_scan_clears_regions_of_the_old_one() -> None:
    app = App(cells(X=[0, 1, 2]))
    app.ok("neighbourhoods.neighbourhoods", radius=10)
    gate = {
        "samples": [0], "data": "raster", "name": "All", "x": {"name": "X"}, "y": {"name": "Y"},
        "vertices": [[-500, -500], [500, -500], [500, 500], [-500, 500]],
    }  # fmt: skip
    found = app.client.post("/api/gates", json=gate).json()
    assert found["samples"][0]["labels"] == ["All"]
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    assert app.client.get("/api/project").json()["samples"][0]["labels"] == []


@pytest.mark.parametrize(
    ("analysis", "options"),
    [("remove_unclassified", {}), ("move", {"x": 5})],
)
def test_regions_go_with_their_neighbourhoods(analysis: str, options: dict[str, Any]) -> None:
    app = App(two_places(gates={"T": [1, 1, 1, 0, 1, 1, 1, 1]}))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    region(app, "R")
    sample = app.project.samples[0]
    assert "R" in sample.labels
    notes = app.ok(f"manage.{analysis}", **options)["notes"]
    assert "R" not in sample.labels and not sample.neighbourhoods
    assert "regions R went with the neighbourhoods" in " ".join(notes)
