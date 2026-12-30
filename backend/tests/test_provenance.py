"""Regions must say so when what they came from has changed, however that happened."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_out_of_date import App
from test_second_review_files import (
    T,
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

from cytomap.analyses.manage import match_rows
from cytomap.core.editing import merge, subset
from cytomap.core.sample import Input, Sample
from cytomap.io import csv_import, workspace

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
    assert (sample.labels["Sub"] > 0).any() and refused(app, "R") and refused(app, "Sub")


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
    left = [[-9, -9], [9, -9], [9, 9], [-9, 9]]
    region(app, "Box", data="cell", replace=True, vertices=left)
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
    for name, why in {"K": "measure 0", "Bright": "total", "Split": "left out"}.items():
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
        assert loaded.measures == model.measures and loaded.mode == model.mode


# Everything that regions used


def box(left: float, right: float) -> list[list[float]]:
    return [[left, -9], [right, -9], [right, 9], [left, 9]]


def reversed_in_place(app: App, name: str) -> None:
    groups = [{"name": f"was {n}", "regions": n, "colour": "#ff0000"} for n in "21"]
    options = {"model": name, "name": name, "replace": True, "groups": groups}
    app.ok("neighbourhoods.annotate", samples=None, **options)


def equation(app: App, name: str, text: str, **more: Any) -> None:
    app.ok("manage.equation", name=name, equation=text, replace=True, **more)


def gate(app: App, name: str, left: float, right: float) -> None:
    body = {"name": name, "samples": list(app.project.samples), "vertices": box(left, right)}
    axes = {"x": {"name": "X"}, "y": {"name": "Y"}, "replace": True}
    response = app.client.post("/api/gates", json=body | axes)
    assert response.status_code == 200, response.text


def current(app: App) -> set[str]:
    return {model.name for model in app.project.models.values() if not model.outdated}


def test_every_input_that_changes_outdates_regions(tmp_path: Path) -> None:
    changes: dict[str, Any] = {
        "channel": lambda app: equation(app, "M", "9 - [M]"),
        "type": lambda app: gate(app, "T", 49, 56),
        "removed": lambda app: app.client.post(
            "/api/gates/remove", json={"samples": [0], "path": ["T"]}
        ),
        "extension": lambda app: app.project.samples[0].channels.update(M=np.ones(8)),
    }
    for what, change in changes.items():
        app = App(cells(X=[0, 1, 50, 51, 52, 53, 54, 55], M=range(1, 9)))
        gate(app, "T", -1, 1.5)
        scan(app)
        divide(app, "R", **ON_M, cell_types=[{"path": ["T"]}])
        divide(app, "Focus", data="cell", channels=[{"name": "M"}], cell_types=[{"path": ["T"]}])
        within(app, "Sub", "Focus")
        equation(app, "New", "[M] + 1")
        equation(app, "M", "[M] + 0")
        gate(app, "T", -2, 1.7)
        assert current(reopened(app, tmp_path)) == {"R", "Focus", "Sub"}, what
        change(app)
        app.client.patch("/api/samples/0", json={"group": 2})
        app = reopened(app, tmp_path)
        assert not current(app) and refused(app, "Sub"), what


def test_a_result_made_for_neighbourhoods_is_followed(tmp_path: Path) -> None:
    app = ends()
    own = {"data": "cell"}
    equation(app, "P", "[X] * 2", **own)
    divide(app, "R", data="cell", channels=[{"name": "P"}])
    body = {"samples": [0], "data": "cell", "name": "P", "new_name": "Q"}
    assert not app.client.post("/api/channels", json=body).json()["warnings"]
    assert app.project.models["R"].options["channels"][0]["name"] == "Q"
    app = reopened(app, tmp_path)
    assert "R" in current(app) and not refused(app, "R")
    equation(app, "Q", "9 - [X]", **own)
    assert "R" not in current(app)


def test_regions_used_as_an_axis_or_a_channel_are_parents(tmp_path: Path) -> None:
    app = ends()
    x = {"kind": "label", "name": "D"}
    region(app, "High", data="cell", x=x, vertices=[[1.5, -9], [2.5, -9], [2.5, 9], [1.5, 9]])
    divide(app, "Mix", data="cell", channels=[{"name": "D"}, {"name": "M"}])
    save(app, tmp_path, "a")
    path = {"path": str(tmp_path / "a.cytomap")}
    assert app.client.post("/api/project/add", json=path).status_code == 200
    models = app.project.models
    assert models["High (2)"].options["axes"] == ["D (2)", "Y"]
    assert [c["name"] for c in models["Mix (2)"].options["channels"]] == ["D (2)", "M"]
    assert len(current(app)) == 6
    app = reopened(app, tmp_path)
    reversed_in_place(app, "D (2)")
    assert current(app) == {"D", "High", "Mix", "D (2)"}
    app.client.delete("/api/models/D")
    assert current(app) == {"D (2)"}


def test_regions_cannot_take_the_place_of_what_they_came_from() -> None:
    app = ends()
    before = app.client.get("/api/project").json()["models"]
    body = {"name": "D", "samples": [0], "data": "cell", "vertices": box(-9, 99), "replace": True}
    x, y, label = {"name": "X"}, {"name": "Y"}, {"kind": "label", "name": "D"}
    for uses in ({"x": label, "y": y}, {"x": x, "y": y, "region": {"model": "D", "regions": [2]}}):
        response = app.client.post("/api/gates", json=body | uses)
        assert response.status_code == 422 and "a different name" in response.json()["detail"]
    own = {"data": "cell", "channels": [{"name": "D"}], "name": "D", "replace": True}
    assert app.run("neighbourhoods.cluster", **own)["status"] == "failed"
    assert app.client.get("/api/project").json()["models"] == before


@pytest.mark.parametrize("regroup", [False, True])
@pytest.mark.parametrize("remove", [False, True])
@pytest.mark.parametrize("change", ["scale", "type"])
def test_what_combined_regions_came_from_is_never_lost(
    tmp_path: Path, regroup: bool, remove: bool, change: str
) -> None:
    app = App(cells(X=[0, 1, 50, 51, 52, 53, 54, 55], M=range(1, 9)))
    gate(app, "All", -9, 99)
    scan(app)
    divide(app, "D", **DENSE)
    region(app, "Box", data="cell", vertices=box(-9, 99))
    app.ok("neighbourhoods.combine", samples=None, models=["D", "Box"], name="Both")
    if regroup:
        reversed_in_place(app, "Both")
    within(app, parent="Both")
    if remove:
        app.client.delete("/api/models/D")
    app = reopened(app, tmp_path)
    assert {"Box", "Both", "Sub"} <= current(app)
    [number] = app.project.samples
    if change == "scale":
        app.client.patch(f"/api/samples/{number}", json={"microns": 2})
    else:
        gate(app, "All", -9, 40)
    assert current(reopened(app, tmp_path)) == {"Box"}


def test_changing_which_rows_there_are_changes_nothing_else(tmp_path: Path) -> None:
    app = App(cells(X=range(8), M=[1, 2, 3, 4, 20, 21, 22, 23], gates={"Most": [0] + [1] * 7}))
    divide(app, "R", **ON_M)
    within(app, "Sub", "R")
    app.ok("manage.new_sample", cell_types=[{"path": ["Most"]}], name="Part")
    app.ok("manage.merge_samples", samples=[0, 1], name="Joined")
    app.ok("manage.remove_unclassified", samples=[0])
    (tmp_path / "t.csv").write_text("X,Y,Z,M\n90,0,0,5\n")
    app.ok("manage.add_type", samples=[0], file=str(tmp_path / "t.csv"), name="New")
    app.ok("neighbourhoods.apply_model", model="R", samples=[1, 2])
    groups = [{"name": n, "regions": n, "colour": "#ff0000"} for n in "12"]
    app.ok("neighbourhoods.annotate", samples=None, model="R", groups=groups, name="R",
           replace=True)  # fmt: skip
    app = reopened(app, tmp_path)
    assert current(app) == {"R", "Sub"} and not refused(app, "Sub")
    equation(app, "M", "30 - [M]", samples=[list(app.project.samples)[1]])
    assert not current(app)


def test_what_did_not_match_still_does_not_after_rows_change() -> None:
    sample = cells(X=range(6), M=range(6), gates={"T": [1, 1, 1, 1, 1, 0]})
    app = App(sample)
    divide(app, "R", **ON_M)
    sample.channels["M"] = sample.channels["M"][::-1].copy()
    used = Input("cells", "channel", ("M",))
    small = subset(sample, sample.gates[("T",)] > 0, "Small")
    for made in (small, merge([sample, sample], "Twice")[0]):
        assert made.origins["R"][used] == sample.origins["R"][used]


def test_cells_that_lose_a_region_lose_those_within_it() -> None:
    a = cells("A", X=[0, 1, 2], M=[5, 1, 5])
    b = cells("B", X=[0, 3, 4], M=[5, 50, 50])
    app = App(a, b)
    divide(app, "R", **ON_M)
    for name, parent in {"Sub": "R", "Deep": "Sub", "Deepest": "Deep"}.items():
        divide(app, name, **ON_M, within_model=parent, n_clusters=1)
    merged, _ = merge([a, b], "Joined")
    for labels in merged.labels.values():
        assert labels.tolist()[0] == 0 and (labels[1:] > 0).all()


def test_the_same_name_for_another_measurement_is_refused(tmp_path: Path) -> None:
    x, y = (v.ravel() for v in np.meshgrid(np.arange(12.0), np.arange(12.0)))

    def app() -> App:
        return App(cells(X=x, Y=y, M=x + 1 + y**2, N=10 * x + y + 1))

    def imported(source: App) -> App:
        """Only the regions, not the sample that they were found from."""
        save(source, tmp_path, "a", overwrite=True)
        other = app()
        path = {"path": str(tmp_path / "a.cytomap")}
        assert other.client.post("/api/models/import", json=path).status_code == 200
        return other

    one = app()
    raster = {"method": "Raster scan (evenly spaced)"}
    scan(one, 3, **raster)
    equation(one, "P", "[M] - [N]", data="raster")
    divide(one, "Own", data="raster", channels=[{"name": "P"}], intensities="Sum")
    other = imported(one)
    equation(other, "P", "[M] - [N]")
    scan(other, 3, **raster)
    message = other.run("neighbourhoods.apply_model", model="Own")["message"]
    assert "for the neighbourhoods themselves" in message and "the total of P" in message

    peak = {"data": "raster", "channels": [{"name": "M"}]}
    divide(one, "Peak", **peak, intensities="Fraction of maximum")
    divide(one, "Mean", **peak, intensities="Average per cell")
    other = imported(one)
    scan(other, 3, **raster, calculation="MATLAB slow")
    assert refused(other, "Peak") and not refused(other, "Mean")
    scan(other, 3, **raster, calculation="MATLAB fast")
    assert not refused(other, "Peak")

    one = app()
    gate(one, "All", -9, 99)
    scan(one, 3, **raster, calculation="MATLAB fast")
    dense = {"data": "raster", "cell_types": [ALL]}
    divide(one, "Inside", **dense, counts="Density inside the tissue")
    divide(one, "Whole", **dense, counts="Density")
    other = imported(one)
    gate(other, "All", -9, 99)
    scan(other, 3, **raster)
    message = other.run("neighbourhoods.apply_model", model="Inside")["message"]
    assert "MATLAB fast" in message and "Corrected" in message
    assert not refused(other, "Whole")


def test_settings_that_had_no_effect_are_not_kept() -> None:
    app = App(two_places(M=range(8)))
    divide(app, "Dense", **ON_M, algorithm="DBSCAN", min_points=2)
    divide(app, "Means", **ON_M, algorithm="k-means")
    settings = shown(app, "Dense")["settings"]
    assert settings["min_points"] == 2 and settings["reach"] == 0
    assert not {"number", "n_clusters", "counts", "order_name"} & settings.keys()
    settings = shown(app, "Means")["settings"]
    assert settings["n_clusters"] == 2 and not {"reach", "min_points"} & settings.keys()
    assert not refused(app, "Means")


@pytest.mark.parametrize("rules", [None, 2, 3])
def test_older_files_start_from_what_they_hold(tmp_path: Path, rules: int | None) -> None:
    app = App(two_places(M=range(1, 9)))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    divide(app, "R", **ON_M)
    within(app, parent="R")
    region(app, "Left")
    region(app, "Part", x={"kind": "label", "name": "Left"}, vertices=box(0.5, 1.5))
    app.ok("neighbourhoods.combine", samples=None, models=["Left", "Part"], name="Both")

    def older(manifest: dict[str, Any]) -> None:
        manifest["rules"] = rules or 1
        [sample] = manifest["samples"]
        for table in (sample, *sample["neighbourhoods"].values()):
            del table["inputs"]
        for model in manifest["models"]:
            del model["measures"], model["mode"]
            if model["name"] == "Both":
                model["options"]["made_from"] = "Both"

    save(app, tmp_path, "new")
    repack(tmp_path / "new.cytomap", tmp_path / "old.cytomap", older)
    app = App()
    assert open_file(app, tmp_path / "old.cytomap").status_code == 200
    app = reopened(reopened(app, tmp_path), tmp_path)
    assert current(app) == {"R", "Sub", "Left", "Part"}
    assert "did not keep" in shown(app, "Both")["outdated"]
    region(app, "Left", samples=list(app.project.samples), replace=True, vertices=box(900, 2000))
    assert current(app) == {"R", "Sub", "Left"}
    equation(app, "M", "9 - [M]")
    assert current(app) == {"Left"}


# What a model was found from stays with it


def rename(app: App, sample: int, old: str, new: str) -> list[str]:
    body = {"samples": [sample], "path": [old], "name": new}
    response = app.client.post("/api/gates/rename", json=body)
    assert response.status_code == 200, response.text
    return list(response.json()["warnings"])


def models_only(app: App, folder: Path, *samples: Sample) -> App:
    save(app, folder, "models", overwrite=True)
    other = App(*samples)
    path = {"path": str(folder / "models.cytomap")}
    assert other.client.post("/api/models/import", json=path).status_code == 200
    return other


@pytest.mark.parametrize("cleared", [False, True])
def test_making_neighbourhoods_again_hides_nothing(tmp_path: Path, cleared: bool) -> None:
    app = App(*(cells(n, X=np.arange(8) * 10, M=[1] * 4 + [9] * 4) for n in "AB"))
    scan(app)
    divide(app, "R", data="cell", channels=[{"name": "M"}])
    if cleared:
        file = tmp_path / "t.csv"
        file.write_text("X,Y,Z,M\n200,0,0,5\n")
        app.ok("manage.add_type", samples=[0], file=str(file), name="New")
    else:
        scan(app, samples=[0])
    app = reopened(app, tmp_path)
    assert current(app) == {"R"}
    [a, b] = app.project.samples
    app.client.post("/api/channels", json={"samples": [a, b], "name": "M", "new_name": "CD4"})
    assert current(app) == {"R"} and not refused_on(app, "R", b)
    equation(app, "CD4", "100 * [CD4]", samples=[a])
    assert not current(reopened(app, tmp_path)) and refused_on(app, "R", b)


def refused_on(app: App, name: str, *samples: int) -> bool:
    done = app.run("neighbourhoods.apply_model", model=name, samples=list(samples))
    return bool(done["status"] == "failed")


def test_adding_cells_does_not_hide_a_change_to_a_parent(tmp_path: Path) -> None:
    app = ends()
    within(app)
    divide(app, "Alone", **ON_M)
    (tmp_path / "t.csv").write_text("X,Y,Z,M\n200,0,0,10\n")
    app.ok("manage.add_type", file=str(tmp_path / "t.csv"), name="New")
    app = reopened(app, tmp_path)
    assert current(app) == {"D", "Alone"}
    scan(app)
    assert not refused(app, "D")
    reversed_in_place(app, "D")
    assert "Sub is out of date" in exported(app, tmp_path, model="Sub")


def test_neighbourhoods_remember_what_chose_their_centres(tmp_path: Path) -> None:
    app = App(cells(X=[0, 1, 50, 51, 52, 53, 54, 55], M=range(1, 9)))
    gate(app, "Anchor", -1, 1.5)
    centres = [{"path": ["Anchor"]}]
    own = {"data": "cell", "channels": [{"name": "M"}], "n_clusters": 1}
    scan(app, centres=centres)
    divide(app, "R", **own)
    gate(app, "Anchor", -2, 1.7)
    rename(app, 0, "Anchor", "Start")
    app = reopened(app, tmp_path)
    [sample] = app.project.samples.values()
    assert current(app) == {"R"} and not sample.warnings
    gate(app, "Start", 49, 60)
    app = reopened(app, tmp_path)
    [sample] = app.project.samples.values()
    assert "Start, which chose their centres, has changed" in sample.warnings[0]
    assert not current(app)
    failed = app.run("neighbourhoods.cluster", name="New", **own)
    assert failed["status"] == "failed" and "Make them again" in failed["message"]
    scan(app, centres=[{"path": ["Start"]}])
    divide(app, "R", **own, replace=True)
    assert current(app) == {"R"}
    [sample] = app.project.samples.values()
    assert not sample.warnings
    assert sample.labels["R"].tolist() == [0, 0, 1, 1, 1, 1, 1, 1]


def test_a_parent_found_from_something_else_is_another_parent(tmp_path: Path) -> None:
    def made(name: str) -> Sample:
        low, high = [0] * 4 + [1] * 4, [1] * 4 + [0] * 4
        return cells(name, X=range(8), M=range(1, 9), CD3=low, CD68=high)

    source = App(made("A"))
    on_cd3 = {"data": "cells", "channels": [{"name": "CD3"}]}
    divide(source, "R", **on_cd3)
    within(source, "Sub", "R")
    within(source, "Deep", "Sub")
    app = models_only(source, tmp_path, made("B"))
    app.client.post("/api/channels", json={"samples": [0], "name": "CD3", "new_name": "CD3e"})
    assert current(app) == {"R", "Sub", "Deep"}
    divide(app, "R", data="cells", channels=[{"name": "CD3e"}], replace=True)
    assert current(app) == {"R", "Sub", "Deep"}
    app = reopened(app, tmp_path)
    divide(app, "R", data="cells", channels=[{"name": "CD68"}], replace=True)
    assert current(app) == {"R"} and refused(app, "Sub")


def test_separate_reductions_are_different_measurements(tmp_path: Path) -> None:
    a = cells("A", X=range(16), CD3=[1, 9] * 8, CD68=[4, 4, 6, 6] * 4)
    b = cells("B", X=range(16), CD3=[4, 6] * 8, CD68=[1, 1, 9, 9] * 4)
    app = App(a, b)
    channels = [{"name": "CD3"}, {"name": "CD68"}]
    options = {"data": "cells", "channels": channels, "method": "Principal components"}
    options["intensities"] = "Sum"
    on_it = {"data": "cells", "channels": [{"name": "Principal components 1"}]}
    on_it["intensities"] = "Sum"
    for number in (0, 1):
        app.ok("embeddings.reduce", samples=[number], **options)
    divide(app, "R", samples=[0], **on_it)
    app = reopened(app, tmp_path)
    [a, b] = app.project.samples
    done = app.run("neighbourhoods.apply_model", model="R", samples=[b])
    assert done["status"] == "failed" and "all of the samples together" in done["message"]
    done = app.run("neighbourhoods.cluster", samples=[a, b], name="Both", **on_it)
    assert done["status"] == "failed" and "separate runs" in done["message"]
    # What is worked out from it is no more alike.
    equation(app, "Twice", "2 * [Principal components 1]")
    divide(app, "T", samples=[a], data="cells", channels=[{"name": "Twice"}], intensities="Sum")
    assert refused_on(app, "T", b)
    # The same again is the same, and so is a copy of the cells with another name for it.
    app.ok("embeddings.reduce", samples=[a], **options)
    assert not refused_on(app, "R", a)
    app.ok("embeddings.reduce", **options)
    divide(app, "R", samples=[a], **on_it, replace=True)
    copied = subset(app.project.samples[b], np.arange(16) > 3, "Part")
    app.project.add([copied])
    every = list(app.project.samples)
    body = {"samples": every, "name": "Principal components 1", "new_name": "PC"}
    app.client.post("/api/channels", json=body)
    app = reopened(app, tmp_path)
    assert not refused(app, "R")
    equation(app, "PC", "[X]", samples=[list(app.project.samples)[1]])
    assert refused_on(app, "R", list(app.project.samples)[1])


def test_a_new_name_given_to_one_sample_at_a_time_is_followed(tmp_path: Path) -> None:
    x, m = [0, 1, 2, 3, 50, 51, 52, 53], [1] * 4 + [7] * 4
    app = App(*(cells(n, X=x, M=m, gates={"T": [1] * 4 + [0] * 4}) for n in "AB"))
    chosen = {"cell_types": [{"path": ["T"]}]}
    divide(app, "R", **ON_M, **chosen, n_clusters=1)
    divide(app, "Sub", **ON_M, within_model="R", n_clusters=1)
    assert "R still uses the cell type called T" in " ".join(rename(app, 0, "T", "CD3"))
    # Something else with the old name is not what the model used.
    body = {"name": "T", "samples": [0], "vertices": box(49, 60)}
    axes = {"x": {"name": "X"}, "y": {"name": "Y"}}
    assert app.client.post("/api/gates", json=body | axes).status_code == 200
    app = reopened(app, tmp_path)
    [a, b] = app.project.samples
    done = app.run("neighbourhoods.apply_model", model="R", samples=[a])
    assert done["status"] == "failed" and "now called CD3 in A" in done["message"]
    assert not refused_on(app, "R", b) and not rename(app, b, "T", "CD3")
    assert app.project.models["R"].options["cell_types"][0]["path"] == ["CD3"]
    app = reopened(app, tmp_path)
    assert current(app) == {"R", "Sub"} and not refused(app, "R")
    for sample in app.project.samples.values():
        assert sample.labels["R"].tolist() == [1] * 4 + [0] * 4

    [a, b] = app.project.samples
    for number in (a, b):
        body = {"samples": [number], "name": "M", "new_name": "CD4"}
        assert app.client.post("/api/channels", json=body).status_code == 200
    assert app.project.models["R"].options["channels"][0]["name"] == "CD4"
    assert not refused(app, "R")


def test_only_values_of_the_cells_that_were_used_matter(tmp_path: Path) -> None:
    gates = {"T": [1] * 4 + [0] * 4}
    app = App(cells(X=range(8), M=[1, 1, 7, 7, 4, 4, 6, 6], gates=gates))
    chosen = {"cell_types": [{"path": ["T"]}]}
    divide(app, "R", **ON_M, **chosen, normalise_per="Dataset")
    equation(app, "M", "[M] * [T]")
    app = reopened(app, tmp_path)
    assert current(app) == {"R"} and not refused(app, "R")
    # These would still be used to normalise the rest, so they matter.
    divide(app, "Sub", **ON_M, **chosen, within_model="R", within_regions="1")
    equation(app, "M", "[M] + [M] * ([M] > 5)")
    assert not current(app)


@pytest.mark.parametrize("algorithm", ["k-means", "Gaussian mixture"])
def test_a_new_order_keeps_what_was_found(tmp_path: Path, algorithm: str) -> None:
    values = {"X": range(8), "M": [1, 1.1, 1.2, 1.3, 7, 7.1, 7.2, 7.4]}
    app = App(cells("A", **values), cells("B", **values))
    divide(app, "R", samples=[0], algorithm=algorithm, normalise_per="Dataset", **ON_M)
    reversed_in_place(app, "R")
    app = reopened(app, tmp_path)
    assert not refused(app, "R") and app.project.models["R"].names == ["was 2", "was 1"]
    for sample in app.project.samples.values():
        assert sample.labels["R"].tolist() == [2] * 4 + [1] * 4
    groups = [{"name": "All", "regions": "1-2", "colour": "#ff0000"}]
    done = app.ok("neighbourhoods.annotate", samples=None, model="R", groups=groups, name="One")
    assert "One cannot be used on more samples" in " ".join(done["notes"])
    assert shown(app, "R")["reusable"] and not shown(app, "One")["reusable"]


def test_models_say_which_samples_they_were_found_from(tmp_path: Path) -> None:
    app, other = (App(cells("Cells", X=range(4), M=m)) for m in ([1, 2, 9, 8], [5, 6, 90, 80]))
    for each in (app, other):
        divide(each, "R", **ON_M)
    save(other, tmp_path, "b")
    app.client.post("/api/project/add", json={"path": str(tmp_path / "b.cytomap")})
    app.client.patch("/api/samples/1", json={"name": "Treated"})
    app = reopened(app, tmp_path)
    samples, models = app.project.samples, app.project.models
    assert models["R"].trained_names(samples.values()) == ["Cells"]
    assert models["R (2)"].trained_names(samples.values()) == ["Treated"]
    assert shown(app, "R (2)")["settings"]["samples"] == ["Treated"]
    app.project.remove(list(samples)[1])
    assert models["R (2)"].trained_names(samples.values()) == ["a sample that is not here"]


# Files from before models kept these


def version_4(manifest: dict[str, Any]) -> None:
    """As version 0.0.4 saved it."""
    manifest["rules"] = 4
    for sample in manifest["samples"]:
        for table in (sample, *sample["neighbourhoods"].values()):
            table.pop("runs")
        sample.pop("notes")
    for model in manifest["models"]:
        for key in ("runs", "trained_from", "renamed"):
            model.pop(key)


def test_kinds_of_measurement_are_not_guessed(tmp_path: Path) -> None:
    app = App(two_places(M=range(1, 9), gates={"T": [1] * 5 + [0] * 3}))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    for name, used in {
        "Marker": {"data": "raster", "channels": [{"name": "M"}]},
        "Counts": {"data": "raster", "cell_types": [T], "counts": "Composition"},
        "Inside": {"data": "raster", "cell_types": [T], "counts": "Density inside the tissue"},
        "Cells": ON_M,
    }.items():
        divide(app, name, **used)
    other = models_only(app, tmp_path, two_places(M=range(1, 9), gates={"T": [1] * 5 + [0] * 3}))
    other.ok("neighbourhoods.neighbourhoods", radius=20)

    def older(manifest: dict[str, Any]) -> None:
        version_4(manifest)
        manifest["rules"] = 3
        for model in manifest["models"]:
            del model["measures"], model["mode"]

    save(other, tmp_path, "new")
    repack(tmp_path / "new.cytomap", tmp_path / "old.cytomap", older)
    open_file(other, tmp_path / "old.cytomap", discard=True)
    other = reopened(reopened(other, tmp_path), tmp_path)
    assert current(other) == {"Counts", "Cells"}
    assert "what kind of measurements" in shown(other, "Marker")["outdated"]
    assert refused(other, "Marker") and refused(other, "Inside")
    assert not refused(other, "Counts") and not refused(other, "Cells")


def test_runs_that_were_not_kept_are_mentioned(tmp_path: Path) -> None:
    values = {"X": range(16), "CD3": [1, 9] * 8, "CD68": [4, 4, 6, 6] * 4}
    app = App(cells("A", **values), cells("B", **values))
    channels = [{"name": "CD3"}, {"name": "CD68"}]
    options = {"data": "cells", "channels": channels, "method": "Principal components"}
    app.ok("embeddings.reduce", **options)
    on_it = {"data": "cells", "channels": [{"name": "Principal components 1"}]}
    divide(app, "R", samples=[0], **on_it, intensities="Sum", algorithm="k-means")
    save(app, tmp_path, "new")
    repack(tmp_path / "new.cytomap", tmp_path / "old.cytomap", version_4)
    open_file(app, tmp_path / "old.cytomap", discard=True)
    app = reopened(app, tmp_path)
    assert current(app) == {"R"}
    [a, b] = app.project.samples
    notes = app.ok("neighbourhoods.apply_model", model="R", samples=[b])["notes"]
    assert "did not keep which run Principal components 1 came from" in notes[0]
    equation(app, "CD3", "[CD3] * [CD3]", samples=[b])
    app.ok("embeddings.reduce", samples=[b], **options)
    assert refused_on(app, "R", b)


def test_older_models_lose_settings_that_had_no_effect(tmp_path: Path) -> None:
    app = App(two_places(M=[1, 1, 1, 1, 5, 5, 5, 5]))
    divide(app, "Dense", **ON_M, algorithm="DBSCAN", min_points=2)
    within(app, "Sub", "Dense")

    def older(manifest: dict[str, Any]) -> None:
        version_4(manifest)
        more = {"number": "Davies-Bouldin", "n_clusters": 5, "order_name": "", "counts": "Density"}
        manifest["models"][0]["options"] |= more

    save(app, tmp_path, "new")
    repack(tmp_path / "new.cytomap", tmp_path / "old.cytomap", older)
    open_file(app, tmp_path / "old.cytomap", discard=True)
    app = reopened(app, tmp_path)
    assert current(app) == {"Dense", "Sub"}
    settings = shown(app, "Dense")["settings"]
    assert settings["min_points"] == 2
    assert not {"number", "n_clusters", "order_name", "counts"} & settings.keys()


def test_files_that_only_had_inputs_with_labels_keep_them(tmp_path: Path) -> None:
    app = App(cells(X=np.arange(8) * 10, M=[1] * 4 + [9] * 4))
    scan(app)
    divide(app, "R", data="cell", channels=[{"name": "M"}])
    save(app, tmp_path, "new")
    repack(tmp_path / "new.cytomap", tmp_path / "old.cytomap", version_4)
    open_file(app, tmp_path / "old.cytomap", discard=True)
    scan(app)
    app = reopened(app, tmp_path)
    assert current(app) == {"R"}
    equation(app, "M", "100 * [M]")
    assert not current(app)


# Notes about cells


def test_a_guess_is_remembered_with_the_sample(tmp_path: Path) -> None:
    text = "X,Y,Z\n10,20,0\n"
    sample, notes = add(tmp_path, cells(X=[10, 10, 30], Y=[20, 20, 20]), text)
    assert "a guess" in notes[1] and "keep it when importing" in notes[1]
    app = App(sample)
    app = reopened(app, tmp_path)
    app.client.patch(f"/api/samples/{next(iter(app.project.samples))}", json={"name": "Tumour"})
    ids = [note["id"] for note in app.client.get("/api/project").json()["notes"]]
    assert app.client.post("/api/project/notes/dismiss", json={"ids": ids}).status_code == 200
    app.ok("manage.new_sample", cell_types=[{"path": ["New"]}], name="Part")
    app.ok("manage.merge_samples", name="All")
    app = reopened(app, tmp_path)
    for each in app.client.get("/api/project").json()["samples"]:
        [warning] = each["warnings"]
        assert warning.startswith(f"{each['name']}: 1 of the New cells") and "guess" in warning


def test_guesses_made_when_importing_last(tmp_path: Path) -> None:
    folder = tmp_path / "S"
    folder.mkdir()
    (folder / "S_All.csv").write_text("X,Y,Z,M\n1,1,0,5\n1,1,0,6\n9,9,,7\n")
    (folder / "S_T.csv").write_text("X,Y,Z,N\n1,1,0,5\n")
    [source] = csv_import.inspect(folder).samples
    sample, notes = csv_import.load_sample(source, csv_import.inspect(folder).default_options())
    assert len(sample.notes) == 2 and set(sample.warnings) <= {*notes}
    assert "a guess" in sample.notes[0] and "no Z position" in sample.notes[1]


def test_types_are_only_added_to_cells_that_can_be_counted(tmp_path: Path) -> None:
    def tried(sample: Sample, rows: str) -> tuple[App, dict[str, Any]]:
        (tmp_path / "t.csv").write_text(f"X,Y,Z,M\n{rows}")
        app = App(sample)
        return app, app.run("manage.add_type", file=str(tmp_path / "t.csv"), name="New")

    nan = np.nan
    refusals = [
        # The cell that this is has no depth in the sample.
        (cells(X=[0, 10, 20], Z=[nan, 10, 0], M=[1, 2, 3]), "0,0,0,1\n10,0,10,2\n"),
        # The file has cells at another depth, so the sample is not flat.
        (cells(X=[0, 1], M=[1, 2]), "5,0,,1\n6,0,5,2\n"),
        # Either of two cells would fit, whatever else is in the file.
        (cells(X=[0, 0, 8], Z=[0, 5, 9], M=[1, nan, 2]), "0,0,,1\n8,0,,2\n"),
        (cells(X=[0, 0, 8], Z=[0, 5, 9], M=[1, nan, 2]), "0,0,,1\n8,0,9,2\n"),
    ]
    for sample, rows in refusals:
        app, done = tried(sample, rows)
        assert done["status"] == "failed" and "no Z position" in done["message"], rows
        [after] = app.project.samples.values()
        assert len(after) == len(sample) and not after.gates and not after.notes
    app, done = tried(cells(X=[0, 1], M=[1, 2]), "5,0,,1\n1,0,0,2\n")
    assert done["status"] == "done"
    assert app.project.samples[0].channels["Z"].tolist() == [0, 0, 0]


# Any order of changes

DIRECT = {
    "R": ["M"],
    "Sub": ["N", "R"],
    "Typed": ["N", "T"],
    "D": ["T", "scale"],
    "High": ["D"],
    "Both": ["D", "High"],
    "Mix": ["D", "M"],
    "Deep": ["N", "Both"],
    "Axis": ["P 1"],
}


SCANNED = ("D", "High", "Both", "Mix")
FITTED = ("R", "Sub", "Typed", "Deep", "D", "Mix", "Axis")


class Watched:
    """Makes changes, and works out from the columns themselves what should be out of date."""

    def __init__(self, seed: int) -> None:
        self.random = np.random.default_rng(seed)
        samples = [
            cells(name, X=[0, 1, 50, 51, 52, 53, 54, 55, 90, 91], Keep=range(10),
                  **{c: self.random.permutation(10) + 1 for c in "MN"})
            for name in "AB"
        ]  # fmt: skip
        self.app = App(*samples)
        self.names = {n: {name: name for name in "MNT"} for n in self.app.project.samples}
        """What each sample calls what was called this at first."""
        self.app.ok(
            "neighbourhoods.cell_types_from_values",
            channel="Keep",
            groups=[{"name": "Most", "values": "2 to 9"}],
        )
        for n in self.names:
            self.draw(n, "T", 60)
            self.draw(n, "C", 60)
        self.stale: set[str] = set()
        self.seen: dict[tuple[str, int, str], Any] = {}
        """What each held when regions were found or used there."""
        self.trained: dict[str, list[int]] = {}
        self.parents: dict[str, dict[str, Any]] = {}
        self.swaps = 0
        self.scans: dict[int, Any] = {}
        """The cells that were at the centres, or None for all of them."""
        self.chosen: set[tuple[str, int]] = set()
        """Models, and the samples where they were found from chosen centres."""
        self.old_scans: set[int] = set()
        self.runs: dict[int, bytes] = {}
        """Everything that the run which made P placed."""
        self.reduce(True)
        for n in self.names:
            self.scan(n, False)
        for name in DIRECT:
            assert self.find(name)

    # What the project holds, read without anything that keeps track of it

    def sample(self, number: int) -> Sample:
        return self.app.project.samples[number]

    def labels(self, number: int, model: str) -> Any:
        sample = self.sample(number)
        table = sample.neighbourhoods.get("cell") if model in SCANNED else sample
        return None if table is None else table.labels.get(model)

    def held(self, number: int, model: str, what: str) -> Any:
        sample = self.sample(number)
        if what == "scale":
            return sample.microns
        if what == "C":
            return sample.gates[("C",)]
        if what == "T":
            return sample.gates[(self.names[number]["T"],)]
        if what == "P 1":
            return sample.channels[what]
        if what in "MN":
            values = sample.channels[self.names[number][what]]
            return values[self.held(number, model, "T")] if model == "Typed" else values
        table = sample.neighbourhoods.get("cell") if model in SCANNED else sample
        return table.labels.get(what, 0) if table else 0

    def matches(self, key: tuple[str, int, str]) -> bool:
        model, number, what = key
        return np.array_equal(self.held(number, model, what), self.seen[key], equal_nan=True)

    def identity(self, name: str) -> Any:
        """Differs if a parent would divide other cells differently."""
        if name in ("High", "Both"):
            return [self.parents[name], self.swaps if name == "Both" else 0]
        centres = self.app.project.models[name].centres
        assert centres is not None
        return centres.tolist()

    def expected(self) -> set[str]:
        for number, chosen in self.scans.items():
            if chosen is not None and not np.array_equal(self.held(number, "", "C"), chosen):
                self.old_scans.add(number)
        for name, inputs in DIRECT.items():
            mine = [key for key in self.seen if key[0] == name]
            if not all(map(self.matches, mine)):
                self.stale.add(name)
            if all(self.labels(n, name) is None for n in self.names) and any(
                self.identity(parent) != was for parent, was in self.parents.get(name, {}).items()
            ):
                self.stale.add(name)
            if self.stale & set(inputs):
                self.stale.add(name)
        return self.stale

    # Keeping track of it here

    def look(self, name: str, number: int) -> None:
        if self.labels(number, name) is not None:
            chosen = ["C"] if name in SCANNED and self.scans.get(number) is not None else []
            for what in DIRECT[name] + chosen:
                self.seen[name, number, what] = np.copy(self.held(number, name, what))

    def forget(self, number: int, *models: str) -> None:
        """Regions have gone, but what the model was trained on still matters."""
        for key in list(self.seen):
            model, n, what = key
            kept = number in self.trained[model] and what not in DIRECT
            if what == "C":  # It may only have been used on these centres, not found from them.
                kept &= (model, n) in self.chosen
            if n == number and model in models and not kept:
                del self.seen[key]

    def rows_change(self, number: int, change: Any) -> None:
        self.expected()
        same = [key for key in self.seen if key[1] == number and self.matches(key)]
        change()
        self.scans.pop(number, None)
        self.old_scans.discard(number)
        self.forget(number, *SCANNED, *(["Deep"] if self.labels(number, "Deep") is None else []))
        for key in same:
            if key in self.seen and key[2] != "Both":
                self.seen[key] = np.copy(self.held(number, key[0], key[2]))

    # Changes

    def draw(self, number: int, name: str, right: float) -> None:
        body = {"name": name, "samples": [number], "vertices": box(-1, right), "replace": True}
        axes = {"x": {"name": "X"}, "y": {"name": "Y"}}
        assert self.app.client.post("/api/gates", json=body | axes).status_code == 200

    def reduce(self, together: bool) -> None:
        first = list(self.names)[:2]
        for some in [first] if together else [[n] for n in first]:
            if len({str(self.names[n]) for n in some}) > 1:
                return
            channels = [{"name": self.names[some[0]][c]} for c in "MN"]
            self.app.ok("embeddings.reduce", samples=some, data="cells", channels=channels,
                        name="P", method="Principal components")  # fmt: skip
            placed = b"".join(self.sample(n).channels["P 1"].tobytes() for n in some)
            self.runs |= dict.fromkeys(some, placed)

    def scan(self, number: int, some: bool) -> None:
        scan(self.app, samples=[number], centres=[{"path": ["C"]}] if some else [])
        self.scans[number] = np.copy(self.held(number, "", "C")) if some else None
        self.old_scans.discard(number)
        if self.seen:
            self.forget(number, *SCANNED)

    def find(self, name: str) -> bool:
        self.expected()
        first = list(self.names)[:2]
        parents = [p for p in DIRECT[name] if p in DIRECT]
        calls = [self.names[n] for n in first]
        if calls[0] != calls[1] or any(self.labels(n, p) is None for n in first for p in parents):
            return False
        (n, m, t), options = (calls[0][k] for k in "NMT"), {"name": name}
        channels = {"R": [m], "Sub": [n], "Typed": [n], "Deep": [n], "Mix": ["D", m]}
        channels["Axis"] = ["P 1"]
        if name == "High":
            x = {"kind": "label", "name": "D"}
            region(self.app, name, data="cell", x=x, samples=first, vertices=box(1.5, 2.5),
                   replace=True)  # fmt: skip
        elif name == "Both":
            self.app.client.delete("/api/models/Both")
            self.stale.add("Deep")
            self.app.ok("neighbourhoods.combine", samples=None, models=["D", "High"], name="Both")
            self.swaps = 0
        else:
            options |= {
                "samples": first, "replace": True, "algorithm": "k-means",
                "number": "Choose myself", "n_clusters": 2, "counts": "Density",
                "data": "cell" if name in ("D", "Mix") else "cells",
                "channels": [{"name": c} for c in channels.get(name, [])],
                "cell_types": [{"path": [t]}] if name in ("Typed", "D") else [],
                "within_model": {"Sub": "R", "Deep": "Both"}.get(name, ""),
                "intensities": "Sum" if name == "Axis" else "Fraction of maximum",
            }  # fmt: skip
            allowed = not (name in SCANNED and self.old_scans & {*first})
            allowed &= name not in SCANNED or {*first} <= self.scans.keys()
            allowed &= name != "Axis" or self.runs[first[0]] == self.runs[first[1]]
            done = self.app.run("neighbourhoods.cluster", **options)
            assert (done["status"] == "done") == allowed or "Not enough" in done["message"], done
            if done["status"] != "done":
                return False
        if name == "Axis":
            self.trained_run = self.runs[first[0]]
        self.stale.discard(name)
        self.seen = {key: was for key, was in self.seen.items() if key[0] != name}
        self.trained[name] = [] if name == "Both" else first
        self.parents[name] = {parent: self.identity(parent) for parent in parents}
        for number in self.names:
            self.look(name, number)
        self.chosen = {(model, n) for model, n in self.chosen if model != name}
        self.chosen |= {(name, n) for n in first if (name, n, "C") in self.seen}
        return True

    def use(self, name: str, number: int) -> None:
        """Use a model on one sample, which must work only if everything means the same there."""
        model = self.app.project.models[name]
        wanted = {c["name"] for c in model.options["channels"]} - {*DIRECT, "P 1"}
        wanted |= {c["path"][0] for c in model.options["cell_types"]}
        used = [w for w in DIRECT[name] if w in "MNT"]
        fits = wanted == {self.names[number][w] for w in used} and name not in self.expected()
        fits &= all(self.labels(number, p) is not None for p in DIRECT[name] if p in DIRECT)
        if name in SCANNED:
            fits &= number in self.scans and number not in self.old_scans
        fits &= name != "Axis" or self.runs[number] == self.trained_run
        done = self.app.run("neighbourhoods.apply_model", model=name, samples=[number])
        assert (done["status"] == "done") == fits, (name, number, done["message"], self.names)
        if fits:
            self.look(name, number)

    def rename(self, number: int, letter: str) -> None:
        sample, old = self.sample(number), self.names[number][letter]
        taken = {*sample.channels, *(path[0] for path in sample.gates)}
        new = next(letter + end for end in ("", "x", "y", "z") if letter + end not in taken)
        path, body = "/api/channels", {"samples": [number], "name": old, "new_name": new}
        if letter == "T":
            path, body = "/api/gates/rename", {"samples": [number], "path": [old], "name": new}
        assert self.app.client.post(path, json=body).status_code == 200
        self.names[number][letter] = new

    def change(self) -> str:
        number = int(self.random.choice(list(self.names)))
        letter = str(self.random.choice(["M", "N"]))
        actual, t = self.names[number][letter], self.names[number]["T"]
        choice = int(self.random.integers(24))
        if choice == 0:
            equation(self.app, actual, f"11 - [{actual}]", samples=[number])
        elif choice == 1:
            equation(self.app, actual, f"[{actual}] + 0", samples=[number])
        elif choice == 2:
            equation(self.app, "Other", f"[X] * {self.random.integers(9)}")
        elif choice in (3, 4):
            self.rename(number, str(self.random.choice(["M", "N", "T"])))
        elif choice == 5:
            self.draw(number, t, float(self.random.choice([60, 61, 90.5])))
        elif choice == 6:
            self.draw(number, "C", float(self.random.choice([60, 61, 90.5])))
        elif choice == 7:
            microns = float(self.random.choice([1, 1, 2]))
            self.app.client.patch(f"/api/samples/{number}", json={"microns": microns})
        elif choice in (8, 9):
            name = str(self.random.choice(["R", "D", "Both"]))
            groups = [
                {"name": f"{i}", "regions": f"{i}", "colour": "#ff0000"}
                for i in range(1, self.app.project.models[name].n_clusters + 1)
            ][:: 1 if choice == 8 else -1]
            options = {"model": name, "name": name, "replace": True, "groups": groups}
            self.app.ok("neighbourhoods.annotate", samples=None, **options)
            self.swaps += name == "Both" and choice == 9 and len(groups) > 1
        elif choice == 10 and len(self.names) < 4:
            self.app.ok("manage.new_sample", samples=[number], cell_types=[{"path": ["Most"]}])
            made = max(self.app.project.samples)
            self.names[made] = dict(self.names[number])
            self.runs[made] = self.runs[number]
            for name in ("R", "Sub", "Typed", "Axis"):
                self.look(name, made)
        elif choice == 11:
            self.use(str(self.random.choice(["R", "Typed", "D", "Axis"])), number)
        elif choice in (12, 13):
            self.scan(number, choice == 13)
            self.use("D", number)
        elif choice == 14:
            self.reduce(bool(self.random.integers(2)))
        elif choice == 15:
            mask = f"[{actual}] * [{t}] + (1 - [{t}]) * ([{actual}] + 1)"
            equation(self.app, actual, mask, samples=[number])
        elif choice == 16:
            self.rows_change(number, lambda: self.add(number))
        elif choice == 17:
            self.rows_change(
                number, lambda: self.app.ok("manage.remove_unclassified", samples=[number])
            )
        elif choice == 18 and "T" not in {*self.names[number].values()}:
            self.draw(number, "T", 5)  # Not what was called this before.
        else:
            ready = [m for m, inputs in DIRECT.items() if not self.stale & set(inputs)]
            old = [m for m in ready if m in self.stale]
            self.find(str(self.random.choice(old or ready)))
        return f"{choice} {letter} {number}"

    def add(self, number: int) -> None:
        self.added = getattr(self, "added", 200) + 50
        m, n = (self.names[number][k] for k in "MN")
        file = self.folder / "add.csv"
        file.write_text(f"X,Y,Z,{m},{n}\n{self.added},0,0,3,4\n")
        self.app.ok("manage.add_type", samples=[number], file=str(file), name=f"New {self.added}")

    folder: Path

    def check_names(self) -> None:
        """Models use the new name of something once every sample does."""
        for letter in "MNT":
            called = {names[letter] for names in self.names.values()}
            every = [s.gates if letter == "T" else s.channels for s in map(self.sample, self.names)]
            for name in FITTED if len(called) == 1 else ():
                options = self.app.project.models[name].options
                used = [c["name"] for c in options["channels"]]
                used += ["/".join(c["path"]) for c in options["cell_types"]]
                for each in used if letter in DIRECT[name] else ():
                    elsewhere = any((each,) in e or each in e for e in every)
                    assert each[0] != letter or each in called or elsewhere, (name, used, called)

    def check_imported(self) -> None:
        """Only the models, in a workspace with another sample, divide it by their centres."""
        save(self.app, self.folder, "models", overwrite=True)
        model = self.app.project.models["R"]
        name, values = model.options["channels"][0]["name"], np.arange(1, 9)
        other = App(cells("Other", X=range(8), **{name: values}))
        path = {"path": str(self.folder / "models.cytomap")}
        assert other.client.post("/api/models/import", json=path).status_code == 200
        assert current(other) == current(self.app)
        assert refused(other, "R") == ("R" in self.stale)
        if "R" not in self.stale:
            near = np.abs(values[:, None] / 8 - np.ravel(model.centres)).argmin(axis=1) + 1
            np.testing.assert_array_equal(other.project.samples[0].labels["R"], near)


@pytest.mark.parametrize("seed", range(12))
def test_only_what_could_differ_is_out_of_date(seed: int, tmp_path: Path) -> None:
    watched, done = Watched(seed), []
    watched.folder = tmp_path
    for step in range(40):
        done.append(watched.change())
        assert set(DIRECT) - current(watched.app) == watched.expected(), done
        for number, sample in watched.app.project.samples.items():
            assert bool(sample.warnings) == (number in watched.old_scans), done
        watched.check_names()
        if step % 10 == 9:
            watched.check_imported()
            app = reopened(watched.app, tmp_path)
            again = dict(zip(watched.app.project.samples, app.project.samples, strict=True))
            watched.app = app
            watched.names = {again[n]: names for n, names in watched.names.items()}
            watched.scans = {again[n]: scan for n, scan in watched.scans.items()}
            watched.runs = {again[n]: run for n, run in watched.runs.items()}
            watched.chosen = {(m, again[n]) for m, n in watched.chosen}
            watched.old_scans = {again[n] for n in watched.old_scans}
            watched.trained = {m: [again[n] for n in some] for m, some in watched.trained.items()}
            watched.seen = {(m, again[n], w): was for (m, n, w), was in watched.seen.items()}


# Matching rows of a file to cells


def test_matching_rows_is_as_good_as_trying_everything() -> None:
    random = np.random.default_rng(1)
    for _ in range(400):
        sizes = random.integers(1, 5, 2)
        known, given = (
            pd.DataFrame(
                {"X": random.integers(0, 2, n), "Y": 0.0}
                | {c: random.choice([1, 2, np.nan], n) for c in "ZMN"}
            )
            for n in sizes
        )
        a, b = known.to_numpy()[:, None], given.to_numpy()[None]
        blank = np.isnan(a) | np.isnan(b)
        fits = ((a == b) | blank).all(axis=2)
        exact = ((a == b) | (np.isnan(a) & np.isnan(b))).all(axis=2)

        def best(row: int, left: frozenset[int], fits: Any = fits, exact: Any = exact) -> Any:
            if row == fits.shape[1]:
                return 0, 0
            ways = [best(row + 1, left)]
            for cell in left:
                if fits[cell, row]:
                    more, same = best(row + 1, left - {cell})
                    ways.append((more + 1, same + int(exact[cell, row])))
            return max(ways)

        found, _ = match_rows(known, given)
        rows = np.flatnonzero(found >= 0)
        assert len(set(found[rows])) == len(rows) and fits[found[rows], rows].all()
        assert (len(rows), exact[found[rows], rows].sum()) == best(0, frozenset(range(sizes[0])))


def test_blank_rows_use_up_the_cells_that_others_cannot(tmp_path: Path) -> None:
    for rows in ("5,0,0,\n5,0,0,2\n", "5,0,0,2\n5,0,0,\n"):
        sample, notes = add(tmp_path, cells(X=[5, 5], M=[np.nan, 7]), f"X,Y,Z,M\n{rows}")
        assert sample.gates[("New",)].tolist() == [True, True] and len(notes) == 1


def test_a_cell_without_a_depth_is_placed_or_refused(tmp_path: Path) -> None:
    deep: dict[str, Any] = {"X": [0, 1, 1], "Z": [0, 5, 9], "M": [1, 2, 2]}
    sample, notes = add(tmp_path, cells(**deep), "X,Y,Z,M\n0,0,,1\n1,0,5,2\n")
    assert sample.gates[("New",)].tolist() == [True, True, False] and len(notes) == 1
    sample, _ = add(tmp_path, cells(**deep), "X,Y,Z,M\n1,0,,2\n1,0,,2\n")
    assert sample.gates[("New",)].tolist() == [False, True, True]
    for row in ("1,0,,2", "7,0,,1", "0,0,,9"):
        (tmp_path / "t.csv").write_text(f"X,Y,Z,M\n0,0,0,1\n{row}\n")
        app = App(cells(**deep))
        scan(app)
        failed = app.run("manage.add_type", file=str(tmp_path / "t.csv"), name="New")
        assert failed["status"] == "failed" and "no Z position" in failed["message"], row
        [sample] = app.project.samples.values()
        assert len(sample) == 3 and sample.neighbourhoods and not sample.gates
    # In a flat sample there is only one place it could be.
    sample, _ = add(tmp_path, cells(X=[0, 1], M=[1, 2]), "X,Y,Z,M\n7,0,,1\n1,0,0,2\n")
    assert sample.gates[("New",)].tolist() == [False, True, True]
    assert sample.channels["Z"].tolist() == [0, 0, 0]
