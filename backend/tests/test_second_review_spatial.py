"""Faults in neighbourhoods, saved regions and distances found by the second review."""

from typing import Any

import numpy as np
import pytest

from cytomap.analyses.base import REGISTRY, Context
from cytomap.analyses.spatial import add_cells, distinct
from cytomap.core import distances, surfaces
from cytomap.core.editing import merge, set_channel, subset
from cytomap.core.model import Model
from cytomap.core.neighbourhoods import cell_centred, effective_size, labels_for_cells, raster_scan
from cytomap.core.prepare import IntensityNormalisation, Normalisation, prepare
from cytomap.core.progress import silent
from cytomap.core.sample import Drawing, GateShape, Neighbourhoods, Sample
from cytomap.project import Project


def tissue(n: int = 600, seed: int = 0, depth: float = 0, name: str = "S") -> Sample:
    random = np.random.default_rng(seed)
    sample = Sample(
        name=name,
        channels={
            "X": random.uniform(0, 100, n),
            "Y": random.uniform(0, 100, n),
            "Z": random.uniform(0, depth, n) if depth else np.zeros(n),
            "CD3": random.uniform(0, 10 * (seed + 1), n),
        },
    )
    sample.gates[("T",)] = sample.channels["X"] < 40
    sample.gates[("B",)] = sample.channels["Y"] < 30 + 20 * seed
    return sample


def run(project: Project, title: str, /, **options: Any) -> Any:
    chosen = next(a for a in REGISTRY.values() if a.title == title)
    context = Context(project.samples, project.models, silent, project.drawings)
    if "samples" in chosen.options.model_fields:
        options = {"samples": list(project.samples)} | options
    made = chosen.options.model_validate(options)
    return chosen.run(context, made)


TYPES = [{"path": ["T"]}, {"path": ["B"]}]


@pytest.mark.parametrize("how", ["Fraction of maximum", "Standardised", "Composition and density"])
def test_saved_regions_do_not_depend_on_the_other_samples(how: str) -> None:
    project = Project([tissue(seed=i, name=str(i)) for i in range(4)])
    run(project, "Make neighbourhoods", radius=12)
    options = {"cell_types": TYPES, "counts": how, "normalise_per": "Dataset"}
    fixed = {"algorithm": "k-means", "number": "Choose myself", "n_clusters": 4}
    run(project, "Find regions or clusters", samples=[0, 1], **options, **fixed)
    trained = project.samples[0].neighbourhoods["raster"].labels["Regions"]
    use = "Use earlier regions on other samples"
    run(project, use, model="Regions", samples=[2, 3])
    together = project.samples[2].neighbourhoods["raster"].labels["Regions"]
    run(project, use, model="Regions", samples=[2])
    alone = project.samples[2].neighbourhoods["raster"].labels["Regions"]
    np.testing.assert_array_equal(together, alone)
    run(project, use, model="Regions", samples=[0])
    again = project.samples[0].neighbourhoods["raster"].labels["Regions"]
    np.testing.assert_array_equal(trained, again)

    project.models["Regions"].scaling = None
    with pytest.raises(ValueError, match="made by an earlier version"):
        run(project, use, model="Regions", samples=[2])


def test_cells_that_measure_zero_are_still_grouped() -> None:
    sample = tissue()
    sample.channels["CD3"] = np.where(np.arange(len(sample)) % 2, 0.0, 5.0)
    project = Project([sample])
    fixed = {"algorithm": "k-means", "number": "Choose myself", "n_clusters": 2}
    channels = [{"name": "CD3"}]
    run(project, "Find regions or clusters", data="cells", channels=channels, **fixed)
    assert (sample.labels["Regions"] > 0).all()


def test_nothing_measured_is_blank_and_not_negative() -> None:
    sample = tissue()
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
    sample = tissue()
    sample.channels["Depth"] = sample.channels["X"] - sample.channels["X"].max()
    with pytest.raises(ValueError, match="S: .* means nothing for Depth"):
        prepare([sample], "cells", {}, {"Depth": 1}, intensities=how)
    sample.gates[("None",)] = np.zeros(len(sample), dtype=bool)
    counts = Normalisation(str(how))
    sample.neighbourhoods["raster"] = raster_scan(sample, 10, silent)
    data = prepare([sample], "raster", {("None",): 1, ("T",): 1}, {}, counts=counts)
    assert (data.values[:, 0] == 0).all()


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


def test_distance_to_regions_of_columns_ignores_depth() -> None:
    sample = tissue(depth=20)
    project = Project([sample])
    run(project, "Make neighbourhoods", radius=10, shape="Columns through the whole thickness")
    hoods = sample.neighbourhoods["raster"]
    hoods.labels["R"] = np.ones(len(hoods), np.int32)
    project.models["R"] = Model("R", "Drawn", "raster", {}, 1, names=["All"])
    run(project, "Measure distances", regions_from="R")
    # The grid is 5 apart, so nowhere is further than half a diagonal from it.
    assert sample.channels["Distance to All (R)"].max() < 7.1


def test_regions_with_the_same_name_keep_their_own_distances() -> None:
    sample = tissue()
    sample.labels["A"] = sample.gates[("T",)].astype(np.int32)
    sample.labels["B"] = sample.gates[("B",)].astype(np.int32)
    project = Project([sample])
    for name in "AB":
        project.models[name] = Model(name, "k-means", "cells", {}, 1)
    run(project, "Combine two or more sets of regions", models=["A", "B"])
    names = project.models["Combined regions"].names
    assert sorted(names) == ["A Region 1", "A Region 1 + B Region 1", "B Region 1"]
    run(
        project,
        "Name, colour and combine regions",
        model="Combined regions",
        name="Same",
        groups=[{"name": "One", "regions": str(i), "colour": "#000000"} for i in (1, 2, 3)],
    )
    run(project, "Measure distances", regions_from="Same")
    assert {f"Distance to One ({i}) (Same)" for i in (1, 2, 3)} <= set(sample.channels)


def test_added_cells_join_drawn_types_and_not_others() -> None:
    sample = tissue()
    box = GateShape(("X", "Y"), [(-1, -1), (50, -1), (50, 101), (-1, 101)])
    low = GateShape(("X", "Y"), [(-1, -1), (101, -1), (101, 50), (-1, 50)])
    x, y = sample.channels["X"], sample.channels["Y"]
    sample.gates |= {("Box",): x < 50, ("Box", "Low"): (x < 50) & (y < 50)}
    sample.shapes = {("Box",): box, ("Box", "Low"): low}
    spots = {"X": np.array([10.0, 10, 80]), "Y": np.array([10.0, 80, 10]), "Z": np.zeros(3)}
    add_cells(sample, spots, ("New",))
    assert sample.gates[("Box",)][-3:].tolist() == [True, True, False]
    assert sample.gates[("Box", "Low")][-3:].tolist() == [True, False, False]
    assert not sample.gates[("T",)][-3:].any()


def test_merging_does_not_choose_between_conflicting_regions() -> None:
    whole = tissue(name="Whole")
    part = subset(whole, whole.gates[("T",)], "Part")
    whole.labels["R"] = np.ones(len(whole), np.int32)
    part.labels["R"] = np.where(part.channels["Y"] < 50, 1, 2).astype(np.int32)
    for order in ([whole, part], [part, whole]):
        merged, notes = merge(order, "M")
        clash = (merged.channels["X"] < 40) & (merged.channels["Y"] >= 50)
        np.testing.assert_array_equal(merged.labels["R"], np.where(clash, 0, 1))
        assert any("different regions of R" in note for note in notes)


def test_cells_in_the_same_place_are_zero_apart() -> None:
    points = np.array([[0.0, 0, 0], [0, 0, 0], [3, 0, 0]])
    found = distances.to_other_members(points, np.array([True, True, True]))
    np.testing.assert_array_equal(found, [0, 0, 3])


def test_typed_spots_at_zero_depth_are_measured_in_3d() -> None:
    sample = tissue(depth=50)
    project = Project([sample])
    project.drawings = {
        "Flat": Drawing("spots", [[[0, 0]]]),
        "Deep": Drawing("spots", [[[0, 0, 0]]]),
    }
    run(project, "Measure distances", drawings=["Flat", "Deep"])
    p = sample.positions()
    deep = sample.channels["Distance to Deep (spots)"]
    np.testing.assert_allclose(deep, np.linalg.norm(p, axis=1))
    flat = sample.channels["Distance to Flat (spots)"]
    np.testing.assert_allclose(flat, np.linalg.norm(p[:, :2], axis=1))


def test_a_cube_of_even_points_has_no_faces_inside() -> None:
    grid = np.stack(np.meshgrid(*[np.arange(0.0, 15, 5)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cube = surfaces.alpha_shape(grid, 100, axes=("X", "Y", "Z"))
    assert cube.size == pytest.approx(1000)
    assert cube.edge == pytest.approx(600)
    middle = surfaces.signed_distance(cube, np.array([[5.0, 5, 5]]))
    assert middle[0] == pytest.approx(5)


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


def test_one_rare_cell_is_not_attracted_to_itself() -> None:
    sample = tissue(2000)
    sample.gates = {("Rare",): np.arange(2000) < 40, ("Rest",): np.arange(2000) >= 40}
    result = run(
        Project([sample]),
        "Nearest neighbours",
        cell_types=[{"path": ["Rare"]}, {"path": ["Rest"]}],
        include_itself=True,
        scale="Fold change - 1",
    )
    fold = next(t for t in result.tables if t.title.endswith("fold"))
    assert abs(fold.rows[0][1]) < 0.25


def ripley(sample: Sample, **options: Any) -> Any:
    given = {"start": 5, "stop": 20, "steps": 3, "cell_types": [{"path": ["T"]}]} | options
    return run(Project([sample]), "Ripley's clustering", **given)


def test_random_selections_come_from_the_same_rectangle() -> None:
    sample = tissue(1000)
    # Everything is this type inside its rectangle, so every selection there is the same.
    result = ripley(sample, window="Rectangle around each cell type")
    for row in result.tables[0].rows:
        assert row[6] == pytest.approx(row[5]) and row[7] == pytest.approx(row[5])


def test_each_type_has_its_own_band_and_averages_are_compared_with_averages() -> None:
    samples = [tissue(1000, name="A"), tissue(1000, seed=1, name="B")]
    kinds = [{"path": ["T"]}, {"path": ["B"]}]
    given = {"start": 5, "stop": 20, "steps": 3, "cell_types": kinds}
    result = run(Project(samples), "Ripley's clustering", **given)
    bands = [t for t in result.figures[0]["data"] if "at random" in t.get("name", "")]
    assert [t["name"] for t in bands] == ["B, chosen at random", "T, chosen at random"]
    rows = [r for r in result.tables[0].rows if r[2] == "T" and r[3] == 5]
    highest = np.mean([r[7] for r in rows])
    assert np.asarray(bands[1]["y"])[0] <= highest


def test_no_band_is_drawn_from_fewer_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cytomap.analyses.spatial.MOST_RANDOM", 50)
    result = ripley(tissue())
    assert any("no random band for T in S" in note for note in result.notes)
    assert all(not np.isfinite(row[6]) for row in result.tables[0].rows)


def test_selecting_every_cell_gives_the_same_curve() -> None:
    sample = tissue()
    sample.gates[("T",)][:] = True
    for row in ripley(sample).tables[0].rows:
        assert row[5] == row[6] == row[7]


def test_empty_space_is_not_a_region() -> None:
    x = np.array([0.0, 1, 19, 20])
    sample = Sample(name="S", channels={"X": x, "Y": np.zeros(4), "Z": np.zeros(4)})
    project = Project([sample])
    run(project, "Make neighbourhoods", radius=2)
    fixed = {"algorithm": "k-means", "number": "Choose myself", "n_clusters": 2}
    channels = [{"name": "Cells per neighbourhood"}]
    run(project, "Find regions or clusters", channels=channels, **fixed)
    hoods = sample.neighbourhoods["raster"]
    np.testing.assert_array_equal(hoods.labels["Regions"] > 0, hoods.counts > 0)


def test_densities_of_areas_and_volumes_are_not_mixed() -> None:
    project = Project([tissue(name="Flat"), tissue(depth=50, name="Deep")])
    run(project, "Make neighbourhoods", radius=10)
    with pytest.raises(ValueError, match="Flat has no depth"):
        run(project, "Find regions or clusters", cell_types=TYPES, counts="Density")
    run(project, "Find regions or clusters", cell_types=TYPES, counts="Composition")


def test_older_regions_that_need_no_scale_can_still_be_used() -> None:
    project = Project([tissue(seed=i, name=str(i)) for i in range(2)])
    run(project, "Make neighbourhoods", radius=12)
    options = {"cell_types": TYPES, "counts": "Composition", "normalise_per": "Dataset"}
    run(project, "Find regions or clusters", samples=[0], **options)
    project.models["Regions"].scaling = None
    run(project, "Use earlier regions on other samples", model="Regions", samples=[1])
    assert "Regions" in project.samples[1].labels


def test_a_grid_of_cubes_is_one_piece() -> None:
    grid = np.stack(np.meshgrid(*[np.arange(0.0, 8, 2)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cube = surfaces.alpha_shape(grid, 8, 50, 50, axes=("X", "Y", "Z"))
    assert (cube.size, cube.edge) == (pytest.approx(216), pytest.approx(216))


def test_every_side_of_an_outline_counts_as_inside() -> None:
    square = surfaces.alpha_shape(np.array([[0.0, 0], [10, 0], [10, 10], [0, 10]]), 100)
    middles = np.array([[5.0, 0], [10, 5], [5, 10], [0, 5], [11, 5]])
    assert surfaces.inside(square, middles).tolist() == [True] * 4 + [False]


def test_a_very_thin_section_has_no_more_than_its_own_volume() -> None:
    x, y, z = (a.ravel() for a in np.meshgrid(np.arange(21.0), np.arange(21.0), [0, 0.1]))
    sample = Sample(name="S", channels={"X": x, "Y": y, "Z": z})
    hoods = cell_centred(sample, [], 10, silent, spheres=True)
    slab = np.pi * 100 * 0.1 / 1e9
    assert effective_size(sample, hoods, silent).max() <= slab * 1.02


def test_numbered_names_never_clash() -> None:
    assert distinct(["Core", "Core", "Core (1)"]) == ["Core (2)", "Core (3)", "Core (1)"]


def test_averages_of_matlab_scans_leave_out_blanks() -> None:
    x = np.array([0.0, 1, 2, 50])
    value = np.array([2.0, np.nan, 6, np.nan])
    sample = Sample(name="S", channels={"X": x, "Y": np.zeros(4), "Z": np.zeros(4), "N": value})
    hoods = cell_centred(sample, [], 5, silent, "MATLAB slow")
    np.testing.assert_allclose(hoods.average("N"), [4, 4, 4, np.nan])
    np.testing.assert_allclose(hoods.total("N"), [8, 8, 8, np.nan])
    np.testing.assert_allclose(hoods.column("N"), [8 / 3, 8 / 3, 8 / 3, 0])


def test_discarded_neighbourhoods_take_their_regions_with_them() -> None:
    sample = tissue()
    sample.neighbourhoods["raster"] = raster_scan(sample, 10, silent)
    sample.neighbourhoods["raster"].labels["R"] = np.ones(1, np.int32)
    ones = np.ones(len(sample), np.int32)
    sample.labels |= {"R": ones, "Cells": ones}
    assert list(subset(sample, sample.gates[("T",)], "Part").labels) == ["Cells"]


def test_merging_keeps_cells_that_disagree_in_a_channel_that_one_lacks() -> None:
    def at(name: str, x: float, **more: float) -> Sample:
        channels = {"X": x, "Y": 0.0, "Z": 0.0} | more
        return Sample(name=name, channels={k: np.array([v]) for k, v in channels.items()})

    samples = [at("A", 0, M=1), at("B", 0, M=2), at("C", 10)]
    merged, notes = merge(samples, "All")
    assert len(merged) == 3 and any("different cells" in note for note in notes)
    merged, _ = merge([at("A", 0, M=1), at("B", 0, M=1), at("C", 0)], "All")
    assert len(merged) == 1


def test_an_earlier_axis_never_takes_a_name_in_use() -> None:
    sample = tissue()
    sample.channels["CD3 (earlier)"] = sample.channels["Y"]
    faces = np.array([[0, 1], [1, 2], [2, 0]], np.int32)
    axes = ("CD3", "CD3 (earlier)")
    sample.surfaces["W"] = surfaces.Surface(np.eye(3)[:, :2], faces, 1, 1, 1, axes=axes)
    set_channel(sample, "CD3", sample.channels["CD3"] * 2)
    assert sample.surfaces["W"].axes == ("CD3 (earlier 2)", "CD3 (earlier)")


def test_infinite_values_are_not_measurements() -> None:
    sample = tissue()
    sample.channels["CD3"][:300] = np.inf
    hoods = raster_scan(sample, 20, silent)
    assert isinstance(hoods, Neighbourhoods)
    assert np.nanmax(hoods.average("CD3")) <= 10
