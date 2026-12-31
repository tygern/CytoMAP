"""Finding regions, numbering them, and using them on other samples."""

from typing import Any

import numpy as np
import pytest
from helpers import App, B, T, cells, model, overlapping_tissue, points, run_titled, tissue

from cytomap.analyses.common import chosen_regions, numbers_in, region_groups
from cytomap.analyses.spatial import distinct
from cytomap.core.sample import Sample
from cytomap.project import Project


def test_cells_that_measure_zero_are_still_grouped() -> None:
    sample = overlapping_tissue()
    sample.channels["CD3"] = np.where(np.arange(len(sample)) % 2, 0.0, 5.0)
    project = Project([sample])
    fixed = {"algorithm": "k-means", "number": "Choose myself", "n_clusters": 2}
    channels = [{"name": "CD3"}]
    run_titled(project, "Find regions or clusters", data="cells", channels=channels, **fixed)
    assert (sample.labels["Regions"] > 0).all()


def test_empty_space_is_not_a_region() -> None:
    x = np.array([0.0, 1, 19, 20])
    sample = Sample(name="S", channels={"X": x, "Y": np.zeros(4), "Z": np.zeros(4)})
    project = Project([sample])
    run_titled(project, "Make neighbourhoods", radius=2)
    fixed = {"algorithm": "k-means", "number": "Choose myself", "n_clusters": 2}
    channels = [{"name": "Cells per neighbourhood"}]
    run_titled(project, "Find regions or clusters", channels=channels, **fixed)
    hoods = sample.neighbourhoods["raster"]
    np.testing.assert_array_equal(hoods.labels["Regions"] > 0, hoods.counts > 0)


def test_densities_of_areas_and_volumes_are_not_mixed() -> None:
    project = Project([overlapping_tissue(name="Flat"), overlapping_tissue(depth=50, name="Deep")])
    run_titled(project, "Make neighbourhoods", radius=10)
    with pytest.raises(ValueError, match="Flat has no depth"):
        run_titled(project, "Find regions or clusters", cell_types=[T, B], counts="Density")
    run_titled(project, "Find regions or clusters", cell_types=[T, B], counts="Composition")


def test_blank_windows_of_matlab_scans_can_be_clustered() -> None:
    cells = {"X": np.array([0.0, 1, 2, 50]), "Y": np.zeros(4), "Z": np.zeros(4)}
    app = App(Sample(name="S", channels=cells | {"M": np.array([2, np.nan, 6, np.nan])}))
    app.ok(
        "neighbourhoods.neighbourhoods",
        radius=5,
        method="Centred on cells",
        calculation="MATLAB slow",
    )
    app.ok(
        "neighbourhoods.cluster",
        data="cell",
        channels=[{"name": "M"}],
        algorithm="k-means",
        number="Choose myself",
        n_clusters=1,
    )


def test_a_saved_region_matches_the_averages_that_it_was_drawn_on() -> None:
    app = App(cells(X=[0, 1, 200, 201, 202], M=[1, 3, 8, 10, np.nan]))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    x, average = points(app, "X", "M", data="raster")
    gate = {
        "samples": [0], "data": "raster", "name": "Low", "x": {"name": "X"}, "y": {"name": "M"},
        "vertices": [[-500, 0], [500, 0], [500, 5], [-500, 5]],
    }  # fmt: skip
    preview = app.client.post(
        "/api/samples/0/gate-preview", json={k: gate[k] for k in ("data", "x", "y", "vertices")}
    ).json()
    assert app.client.post("/api/gates", json=gate).status_code == 200
    labels = app.project.samples[0].neighbourhoods["raster"].labels["Low"]
    expected = np.array([v is not None and 0 <= v <= 5 for v in average])
    np.testing.assert_array_equal(labels > 0, expected)
    assert preview["inside"] == expected.sum() > 0
    assert app.project.samples[0].labels["Low"].tolist() == [1, 1, 0, 0, 0]


# Names and numbers


def test_region_names_cannot_hide_a_channel() -> None:
    app = App(tissue())
    app.ok("neighbourhoods.neighbourhoods", radius=40)
    job = app.run("neighbourhoods.cluster", name="CD3", cell_types=[T])
    assert job["status"] == "failed" and "channel called CD3" in job["message"]


def test_regions_can_be_numbered_by_an_equation() -> None:
    app = App(tissue())
    app.ok("neighbourhoods.neighbourhoods", radius=40)
    how = {"number": "Choose myself", "n_clusters": 3, "cell_types": [T, B]}
    how |= {"order_by": "An equation", "order_equation": "0 - [T] / ([B] + 1)"}
    app.ok("neighbourhoods.cluster", name="R", **how)
    hoods = app.project.samples[0].neighbourhoods["raster"]
    score = hoods.gates[("T",)] / (hoods.gates[("B",)] + 1)
    means = [score[hoods.labels["R"] == i].mean() for i in (1, 2, 3)]
    assert means == sorted(means, reverse=True)


def test_regions_are_numbered_by_known_values_only() -> None:
    m = np.repeat([1.0, 10], 5)
    d = np.array([0.5, 0.5, 0.5, 1, 1, 0, 0, 0, 1, 1])
    cells = {"X": np.arange(10.0), "Y": np.zeros(10), "Z": np.zeros(10), "M": m, "D": d}
    app = App(Sample(name="S", channels=cells))
    app.ok(
        "neighbourhoods.cluster",
        samples=[0],
        data="cells",
        channels=[{"name": "M"}, {"name": "D"}],
        intensities="Sum",
        algorithm="k-means",
        number="Choose myself",
        n_clusters=2,
        order_by="An equation",
        order_equation="[M]/[D]>1",
    )
    # 3 of 5 above in the first group, and both of the 2 that are known in the second.
    np.testing.assert_array_equal(app.project.samples[0].labels["Regions"], m // 10 + 1)


def test_region_numbers_are_checked() -> None:
    three = model(3)
    assert numbers_in("1, 3-5") == [1, 3, 4, 5]
    assert chosen_regions("", three) == [1, 2, 3]
    for text, reason in (("3-2", "smaller"), ("1-99999999", "too many"), ("a", "Write")):
        with pytest.raises(ValueError, match=reason):
            numbers_in(text)
    for text in ("4", "0"):
        with pytest.raises(ValueError, match="no region"):
            chosen_regions(text, three)
    assert region_groups("0 | 2", three) == [("Outside every region", [0]), ("Region 2", [2])]


def test_numbered_names_never_clash() -> None:
    assert distinct(["Core", "Core", "Core (1)"]) == ["Core (2)", "Core (3)", "Core (1)"]


# Using them again


@pytest.mark.parametrize("how", ["Fraction of maximum", "Standardised", "Composition and density"])
def test_saved_regions_do_not_depend_on_the_other_samples(how: str) -> None:
    project = Project([overlapping_tissue(seed=i, name=str(i)) for i in range(4)])
    run_titled(project, "Make neighbourhoods", radius=12)
    options = {"cell_types": [T, B], "counts": how, "normalise_per": "Dataset"}
    fixed = {"algorithm": "k-means", "number": "Choose myself", "n_clusters": 4}
    run_titled(project, "Find regions or clusters", samples=[0, 1], **options, **fixed)
    trained = project.samples[0].neighbourhoods["raster"].labels["Regions"]
    use = "Use earlier regions on other samples"
    run_titled(project, use, model="Regions", samples=[2, 3])
    together = project.samples[2].neighbourhoods["raster"].labels["Regions"]
    run_titled(project, use, model="Regions", samples=[2])
    alone = project.samples[2].neighbourhoods["raster"].labels["Regions"]
    np.testing.assert_array_equal(together, alone)
    run_titled(project, use, model="Regions", samples=[0])
    again = project.samples[0].neighbourhoods["raster"].labels["Regions"]
    np.testing.assert_array_equal(trained, again)


def test_regions_from_areas_are_not_used_on_volumes() -> None:
    thin, thick = tissue("Thin"), tissue("Thick", depth=20)
    app = App(thin, thick)
    app.ok("neighbourhoods.neighbourhoods", radius=50)
    settings: dict[str, Any] = {"cell_types": [T], "number": "Choose myself", "n_clusters": 2}
    settings |= {"algorithm": "k-means", "samples": [0]}
    app.ok("neighbourhoods.cluster", name="D", counts="Density", **settings)
    job = app.run("neighbourhoods.apply_model", model="D", samples=[1])
    assert "areas" in job["message"]
    app.ok("neighbourhoods.cluster", name="C", counts="Composition", **settings)
    app.ok("neighbourhoods.apply_model", model="C", samples=[1])
    app.project.models["C"].outdated = "it is old"
    assert "it is old" in app.run("neighbourhoods.apply_model", model="C", samples=[1])["message"]


def test_changed_regions_are_not_mistaken_for_the_earlier_ones() -> None:
    app = App(tissue())
    app.ok("neighbourhoods.neighbourhoods", radius=50)
    app.ok(
        "neighbourhoods.cluster",
        cell_types=[T],
        algorithm="k-means",
        number="Choose myself",
        n_clusters=2,
    )
    group = {"name": "Low", "regions": "1", "colour": "#000000"}
    options = {"model": "Regions", "groups": [group]}
    job = app.run(
        "neighbourhoods.cell_types_from_clusters", names=["B", "A"], samples=None, **options
    )
    assert "have changed" in job["message"]
    seen = app.project.models["Regions"].names
    app.ok("neighbourhoods.cell_types_from_clusters", names=seen, samples=None, **options)


def test_replaced_regions_leave_nothing_behind_in_other_samples() -> None:
    app = App(tissue("A"), tissue("BB"))
    app.ok("neighbourhoods.neighbourhoods", radius=40)
    how = {"number": "Choose myself", "cell_types": [T], "data": "raster"}
    app.ok("neighbourhoods.cluster", samples=[0], name="Small", n_clusters=2, **how)
    app.ok("neighbourhoods.cluster", samples=[1], name="Named", n_clusters=6, **how)
    group = [{"name": "All", "regions": "1, 2", "colour": "#ff0000"}]
    options = {"model": "Small", "name": "Named", "groups": group, "replace": True}
    app.ok("neighbourhoods.annotate", samples=None, **options)
    assert "Named" not in app.project.samples[1].neighbourhoods["raster"].labels
