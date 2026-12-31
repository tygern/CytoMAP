"""How far cells are from others, from drawings and from regions."""

import numpy as np
from helpers import App, T, overlapping_tissue, run_titled, tissue

from cytomap.core import distances
from cytomap.core.model import Model
from cytomap.core.sample import Drawing
from cytomap.project import Project

random = np.random.default_rng(1)


def test_distances() -> None:
    points = random.uniform(0, 100, (300, 3))
    member = random.random(300) < 0.2
    apart = np.linalg.norm(points[:, None] - points[None, member], axis=2)
    apart[apart == 0] = np.nan
    np.testing.assert_allclose(distances.to_other_members(points, member), np.nanmin(apart, axis=1))
    np.testing.assert_array_equal(
        distances.count_within(points, member, 20), (apart <= 20).sum(axis=1)
    )
    assert np.isnan(distances.to_other_members(points, member & False)).all()


def test_cells_in_the_same_place_are_zero_apart() -> None:
    points = np.array([[0.0, 0, 0], [0, 0, 0], [3, 0, 0]])
    found = distances.to_other_members(points, np.array([True, True, True]))
    np.testing.assert_array_equal(found, [0, 0, 3])


def test_distance_to_regions_of_columns_ignores_depth() -> None:
    sample = overlapping_tissue(depth=20)
    project = Project([sample])
    run_titled(
        project, "Make neighbourhoods", radius=10, shape="Columns through the whole thickness"
    )
    hoods = sample.neighbourhoods["raster"]
    hoods.labels["R"] = np.ones(len(hoods), np.int32)
    project.models["R"] = Model("R", "Drawn", "raster", {}, 1, names=["All"])
    run_titled(project, "Measure distances", regions_from="R")
    # The grid is 5 apart, so nowhere is further than half a diagonal from it.
    assert sample.channels["Distance to All (R)"].max() < 7.1


def test_regions_with_the_same_name_keep_their_own_distances() -> None:
    sample = overlapping_tissue()
    sample.labels["A"] = sample.gates[("T",)].astype(np.int32)
    sample.labels["B"] = sample.gates[("B",)].astype(np.int32)
    project = Project([sample])
    for name in "AB":
        project.models[name] = Model(name, "k-means", "cells", {}, 1)
    run_titled(project, "Combine two or more sets of regions", models=["A", "B"])
    names = project.models["Combined regions"].names
    assert sorted(names) == ["A Region 1", "A Region 1 + B Region 1", "B Region 1"]
    run_titled(
        project,
        "Name, colour and combine regions",
        model="Combined regions",
        name="Same",
        groups=[{"name": "One", "regions": str(i), "colour": "#000000"} for i in (1, 2, 3)],
    )
    run_titled(project, "Measure distances", regions_from="Same")
    assert {f"Distance to One ({i}) (Same)" for i in (1, 2, 3)} <= set(sample.channels)


def test_typed_spots_at_zero_depth_are_measured_in_3d() -> None:
    sample = overlapping_tissue(depth=50)
    project = Project([sample])
    project.drawings = {
        "Flat": Drawing("spots", [[[0, 0]]]),
        "Deep": Drawing("spots", [[[0, 0, 0]]]),
    }
    run_titled(project, "Measure distances", drawings=["Flat", "Deep"])
    p = sample.positions()
    deep = sample.channels["Distance to Deep (spots)"]
    np.testing.assert_allclose(deep, np.linalg.norm(p, axis=1))
    flat = sample.channels["Distance to Flat (spots)"]
    np.testing.assert_allclose(flat, np.linalg.norm(p[:, :2], axis=1))


def test_other_distances_are_kept_when_regions_are_missing() -> None:
    app = App(tissue("A"), tissue("BB"))
    app.ok("neighbourhoods.neighbourhoods", samples=[0], radius=40)
    how = {"number": "Choose myself", "n_clusters": 2, "cell_types": [T]}
    app.ok("neighbourhoods.cluster", samples=[0], name="R", **how)
    result = app.ok("spatial.distances", cell_types=[T], regions_from="R")
    assert "Distance to T" in app.project.samples[1].channels
    assert "BB has not been divided" in result["notes"][0]
