"""Regions must say so when what they came from has changed, however that happened."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_out_of_date import App
from test_second_review_files import (
    cells,
    divide,
    forget_units,
    old_file,
    open_file,
    region,
    repack,
    save,
    shown,
    two_places,
)

from cytomap.core.editing import merge, subset
from cytomap.core.sample import Sample
from cytomap.io import workspace

ALL = {"path": ["All"]}
DENSE = {"data": "cell", "cell_types": [ALL], "counts": "Density"}
ON_M = {"data": "cells", "channels": [{"name": "M"}]}


def ends() -> App:
    """Two cells at one end and six at the other, so that density tells the ends apart."""
    x = [0, 1, 50, 51, 52, 53, 54, 55]
    app = App(cells(X=x, M=range(1, 9), gates={"All": [1] * 8}))
    scan(app)
    divide(app, "D", **DENSE)
    return app


def scan(app: App, radius: float = 10, **more: Any) -> dict[str, Any]:
    more = {"method": "Centred on cells", "radius": radius} | more
    return app.ok("neighbourhoods.neighbourhoods", **more)


def within(app: App, name: str = "Sub", parent: str = "D") -> None:
    divide(app, name, **ON_M, within_model=parent, within_regions="2")


def reopened(app: App, folder: Path) -> App:
    save(app, folder, "again", overwrite=True)
    other = App()
    assert open_file(other, folder / "again.cytomap").status_code == 200
    return other


def refused(app: App, name: str) -> bool:
    return app.run("neighbourhoods.apply_model", model=name)["status"] == "failed"


def exported(app: App, folder: Path, **more: Any) -> str:
    options = {"channels": [{"name": "X"}], "cell_types": [], "folder": str(folder)}
    return " ".join(app.ok("manage.export", **options | more)["notes"])


# Changes after regions were found


def test_a_renamed_and_rescanned_sample_is_still_the_one(tmp_path: Path) -> None:
    app = ends()
    app.client.patch("/api/samples/0", json={"name": "Tumour"})
    scan(app)
    app = reopened(app, tmp_path)
    assert not shown(app, "D")["outdated"]
    [number] = app.project.samples
    notes = app.client.patch(f"/api/samples/{number}", json={"microns": 2}).json()["warnings"]
    assert "D is out of date" in " ".join(notes) and "Tumour was calibrated" in " ".join(notes)
    app = reopened(app, tmp_path)
    assert refused(app, "D")


def test_another_sample_with_the_same_name_is_not_the_one(tmp_path: Path) -> None:
    app = ends()
    save(app, tmp_path, "a")
    other = App(two_places())
    other.client.post("/api/models/import", json={"path": str(tmp_path / "a.cytomap")})
    other.client.patch("/api/samples/0", json={"microns": 2})
    assert not shown(other, "D")["outdated"]


def test_regions_within_say_when_their_parent_is_scanned_away(tmp_path: Path) -> None:
    app = ends()
    within(app)
    within(app, "Deeper", "Sub")
    notes = " ".join(scan(app, 20)["notes"])
    assert "Sub is out of date" in notes and "Deeper is out of date" in notes
    assert not shown(app, "D")["outdated"]
    app.ok("neighbourhoods.apply_model", model="D")
    app = reopened(app, tmp_path)
    assert refused(app, "Sub") and refused(app, "Deeper")
    assert "Sub is out of date" in exported(app, tmp_path, model="Sub")
    assert "Sub is out of date" in exported(app, tmp_path, model="Sub", regions="1")
    assert "Sub is out of date" in exported(app, tmp_path, channels=[{"name": "Sub"}])


def test_applying_a_parent_again_is_noticed() -> None:
    app = App(two_places(M=range(8)))
    divide(app, "R", **ON_M)
    within(app, parent="R")
    assert not app.ok("neighbourhoods.apply_model", model="R")["notes"]
    assert not shown(app, "Sub")["outdated"]
    sample = app.project.samples[0]
    app.ok("manage.equation", name="M", equation="7 - [M]", replace=True)
    notes = app.ok("neighbourhoods.apply_model", model="R")["notes"]
    assert "R, which it came from, has changed in S" in " ".join(notes)
    assert (sample.labels["Sub"] > 0).any() and refused(app, "Sub")


def test_combined_regions_follow_those_that_they_came_from() -> None:
    app = ends()
    region(app, "Box", data="cell", vertices=[[-9, -9], [99, -9], [99, 9], [-9, 9]])
    app.ok("neighbourhoods.combine", samples=None, models=["D", "Box"], name="Both")
    within(app)
    region(app, "Part", data="cell", region={"model": "Both", "regions": [1]})
    notes = app.client.patch("/api/samples/0", json={"microns": 2}).json()["warnings"]
    for name in ("D", "Both", "Sub", "Part"):
        assert shown(app, name)["outdated"] and f"{name} is out of date" in " ".join(notes)
    assert not shown(app, "Box")["outdated"]
    # Finding the first again does not put the others right.
    divide(app, "D", **DENSE, replace=True)
    assert not shown(app, "D")["outdated"] and shown(app, "Both")["outdated"]


def test_drawing_a_parent_again_is_noticed() -> None:
    app = ends()
    region(app, "Box", data="cell")
    region(app, "Part", data="cell", region={"model": "Box", "regions": [1]})
    region(app, "Box", data="cell", replace=True)
    assert not shown(app, "Part")["outdated"]
    wide = [[-9, -9], [99, -9], [99, 9], [-9, 9]]
    region(app, "Box", data="cell", replace=True, vertices=wide)
    assert "has changed" in shown(app, "Part")["outdated"]


def test_a_new_name_or_colour_changes_nothing() -> None:
    app = App(two_places(M=range(8)))
    divide(app, "R", **ON_M)
    within(app, parent="R")
    groups = [{"name": n, "regions": str(i), "colour": "#ff0000"} for i, n in enumerate("AB", 1)]
    app.ok(
        "neighbourhoods.annotate", samples=None, model="R", groups=groups, replace=True, name="R"
    )
    app.client.post("/api/channels", json={"samples": [0], "name": "M", "new_name": "CD4"})
    assert not shown(app, "Sub")["outdated"]
    app.ok(
        "neighbourhoods.annotate",
        samples=None,
        model="R",
        groups=groups[::-1],
        replace=True,
        name="R",
    )
    assert "has changed" in shown(app, "Sub")["outdated"]


def test_leaving_out_and_merging_cells_keeps_regions_current() -> None:
    app = App(two_places(M=range(8), gates={"T": [1, 1, 1, 0, 1, 1, 1, 1]}))
    second = two_places(M=range(8), gates={"T": [1] * 8})
    second.name = "B"
    second.channels["X"] = second.channels["X"] + 2000
    app.project.add([second])
    divide(app, "R", **ON_M)
    within(app, parent="R")
    app.ok("manage.remove_unclassified", samples=[0])
    app.ok("manage.merge_samples", name="Merged")
    assert not shown(app, "Sub")["outdated"]
    merged = app.project.samples[2]
    assert set(merged.labels) == {"R", "Sub"} and len(merged) == 15


def test_regions_of_cells_go_with_the_neighbourhoods_they_are_within() -> None:
    app = ends()
    within(app)
    sample = app.project.samples[0]
    assert not subset(sample, np.arange(4), "Few").labels
    assert not merge([sample, sample], "Twice")[0].labels
    app.ok("manage.new_sample", name="New", cell_types=[ALL])
    assert not shown(app, "Sub")["outdated"]


def test_a_workspace_added_twice_has_separate_samples(tmp_path: Path) -> None:
    app = ends()
    save(app, tmp_path, "a")
    path = {"path": str(tmp_path / "a.cytomap")}
    assert app.client.post("/api/project/add", json=path).status_code == 200
    a, b = app.project.samples.values()
    assert a.id != b.id
    app.client.patch("/api/samples/1", json={"microns": 2})
    assert not shown(app, "D")["outdated"] and shown(app, "D (2)")["outdated"]


# Older files


def test_whole_sizes_of_fast_scans_are_kept(tmp_path: Path) -> None:
    x, y = (axis.ravel() for axis in np.meshgrid(np.arange(21.0), np.arange(21.0)))
    app = App(cells(X=x, Y=y, gates={"All": x >= 0}))
    raster = {"method": "Raster scan (evenly spaced)", "calculation": "MATLAB fast"}
    scan(app, 6, **raster)
    assert app.project.samples[0].neighbourhoods["raster"].mode == "MATLAB fast"
    inside = {"cell_types": [ALL], "counts": "Density inside the tissue", "data": "raster"}
    divide(app, "Fast", **inside)
    before = app.project.samples[0].neighbourhoods["raster"]

    def older(manifest: dict[str, Any]) -> None:
        forget_units(manifest)
        del manifest["samples"][0]["neighbourhoods"]["raster"]["mode"]

    open_file(app, old_file(app, tmp_path, older), discard=True)
    app = reopened(app, tmp_path)
    [sample] = app.project.samples.values()
    table = sample.neighbourhoods["raster"]
    assert table.mode == "MATLAB fast" and table.effective_size is not None
    np.testing.assert_allclose(table.effective_size, table.size)
    assert "units and sizes" in shown(app, "Fast")["outdated"] and refused(app, "Fast")
    divide(app, "Again", **inside)
    [sample] = app.project.samples.values()
    table = sample.neighbourhoods["raster"]
    np.testing.assert_array_equal(table.labels["Again"], before.labels["Fast"])


@pytest.mark.parametrize("rules", [None, 2])
def test_old_averages_of_blanks_are_flagged(tmp_path: Path, rules: int | None) -> None:
    app = App(cells(X=[0, 1, 2, 20, 21, 22], M=[10, np.nan, np.nan, 4, 4, 4], N=range(6)))
    scan(app, 6, calculation="MATLAB slow")
    how = {"data": "cell", "intensities": "Average per cell"}
    divide(app, "Blank", **how, channels=[{"name": "M"}])
    divide(app, "Full", **how, channels=[{"name": "N"}])
    region(app, "Low", data="cell", y={"name": "M"})
    region(app, "Fine", data="cell", y={"name": "N"})

    def older(manifest: dict[str, Any]) -> None:
        forget_units(manifest)
        if rules:
            manifest["rules"] = rules

    open_file(app, old_file(app, tmp_path, older), discard=True)
    for name, wrong in {"Blank": True, "Full": False, "Low": True, "Fine": False}.items():
        assert ("without a value as 0" in shown(app, name)["outdated"]) is wrong
    assert refused(app, "Blank") and not refused(app, "Full")


def test_unpublished_builds_are_checked_too(tmp_path: Path) -> None:
    app = App(two_places(M=[0, 0, 0, 0, 5, 6, 7, 8], P=range(8)))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    divide(app, "K", **ON_M)
    region(app, "Bright", y={"name": "M"})
    table = app.project.samples[0].neighbourhoods["raster"]
    table.set_own("Q", table.channels["X"])
    divide(app, "Split", data="raster", channels=[{"name": "Q"}])
    app.project.models["Split"].options["channels"][0]["name"] = "Q (neighbourhoods)"
    sample = app.project.samples[0]
    sample.labels["K"] = np.where(sample.channels["M"] == 0, 0, 1).astype(np.int32)

    def older(manifest: dict[str, Any]) -> None:
        forget_units(manifest)
        manifest["rules"] = 2

    path = tmp_path / "old.cytomap"
    save(app, tmp_path, "new")
    repack(tmp_path / "new.cytomap", path, older)
    warnings = " ".join(open_file(app, path, discard=True).json()["warnings"])
    app = reopened(app, tmp_path)
    for name, why in {"K": "measure 0", "Bright": "total", "Split": "has no Q"}.items():
        assert f"{name} is out of date" in warnings and why in shown(app, name)["outdated"]


def test_an_old_child_outside_its_parent_is_flagged(tmp_path: Path) -> None:
    app = App(two_places(M=range(8)))
    divide(app, "R", **ON_M)
    within(app, "Right", "R")
    within(app, "Wrong", "R")
    sample = app.project.samples[0]
    sample.labels["Wrong"] = np.ones(8, dtype=np.int32)
    open_file(app, old_file(app, tmp_path, forget_units), discard=True)
    assert "has changed" in shown(app, "Wrong")["outdated"]
    assert not shown(app, "Right")["outdated"]
    # From now on, it is known what this one came from.
    divide(app, "R", data="cells", channels=[{"name": "X"}, {"name": "Y"}], n_clusters=3,
           replace=True)  # fmt: skip
    assert "has changed" in shown(app, "Right")["outdated"]


def test_old_flags_are_mentioned_until_made_again(tmp_path: Path) -> None:
    app = App(cells(X=[0, 1, 2], N=[2, 4, 1], D=[0, 2, 2], High=[1, 1, 0]))
    path = old_file(app, tmp_path, forget_units)
    app = App()
    assert "High came from an earlier" in " ".join(open_file(app, path).json()["warnings"])
    app = reopened(app, tmp_path)
    [sample] = app.project.samples.values()
    assert sample.warnings and sample.unchecked == {"High"}
    [shown_again] = app.client.get("/api/project").json()["samples"]
    assert "High came from an earlier" in " ".join(shown_again["warnings"])
    other = App()
    added = other.client.post("/api/project/add", json={"path": str(tmp_path / "again.cytomap")})
    assert "High came from an earlier" in " ".join(added.json()["warnings"])
    assert "High came from" in exported(app, tmp_path, channels=[{"name": "High"}])
    assert not exported(app, tmp_path, channels=[{"name": "N"}])
    app.client.post(
        "/api/channels", json={"samples": list(app.project.samples), "name": "High",
                               "new_name": "Up"},
    )  # fmt: skip
    assert sample.unchecked == {"Up"}
    app.ok("manage.equation", name="Up", equation="[N]/[D] > 1", replace=True)
    assert not sample.warnings and np.isnan(sample.channels["Up"][0])
    assert not exported(app, tmp_path, channels=[{"name": "Up"}])


def test_an_extension_that_changes_regions_itself_is_noticed() -> None:
    app = App(two_places(M=range(8)))
    divide(app, "R", **ON_M)
    within(app, parent="R")
    draft = app.project.draft()
    draft.samples[0].labels["R"] = draft.samples[0].labels["R"][::-1].copy()
    app.project.commit(draft, True)
    assert "has changed" in shown(app, "Sub")["outdated"]


# Adding a cell type


def add(folder: Path, sample: Sample, text: str) -> tuple[Sample, list[str]]:
    (folder / "t.csv").write_text(text)
    app = App(sample)
    notes = app.ok("manage.add_type", file=str(folder / "t.csv"), name="New")["notes"]
    return app.project.samples[0], notes


def test_two_rows_and_two_cells_are_no_guess(tmp_path: Path) -> None:
    both = cells(X=[5, 5, 9], M=[2, 7, 1])
    sample, notes = add(tmp_path, both, "X,Y,Z,M\n5,0,0,\n5,0,0,\n")
    assert sample.gates[("New",)].tolist() == [True, True, False]
    assert notes == ["Marked 2 existing cells and added 0 new ones"]


def test_rows_that_differ_elsewhere_are_all_counted(tmp_path: Path) -> None:
    rows = "X,Y,Z,M,N\n5,0,0,,21\n5,0,0,,35\n"
    sample, notes = add(tmp_path, cells(X=[5, 5, 9], M=[2, 7, 1]), rows)
    assert sample.gates[("New",)].tolist() == [True, True, False] and len(notes) == 1

    sample, notes = add(tmp_path, cells(X=[5, 9], M=[1, 1]), rows.replace(",,", ",1,"))
    assert "Marked 1 existing cells and added 1 new ones" in notes[0]
    assert sample.gates[("New",)].tolist() == [True, False, True]


def test_one_row_and_two_cells_is_a_guess(tmp_path: Path) -> None:
    sample, notes = add(tmp_path, cells(X=[5, 5], M=[2, 7]), "X,Y,Z,M\n5,0,0,\n")
    assert sample.gates[("New",)].sum() == 1 and "a guess" in notes[1]


def test_every_kind_of_provenance_is_saved(tmp_path: Path) -> None:
    app = ends()
    within(app)
    [before] = app.project.samples.values()
    save(app, tmp_path, "a")
    contents = workspace.load(tmp_path / "a.cytomap")
    [after] = contents.samples
    assert after.id == before.id and after.origins == before.origins
    assert after.neighbourhoods["cell"].origins == before.neighbourhoods["cell"].origins
    for name, model in app.project.models.items():
        loaded = contents.models[name]
        assert loaded.trained_on == model.trained_on == {before.id: 1.0}
        assert loaded.came_from == model.came_from and loaded.signature == model.signature
