"""Regions must say so when what they came from has changed, however that happened."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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

from cytomap.analyses.manage import match_rows
from cytomap.core.editing import merge, subset
from cytomap.core.sample import Input, Sample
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
}


class Watched:
    """Makes changes, and works out from the columns themselves what should be out of date."""

    def __init__(self, seed: int) -> None:
        self.random = np.random.default_rng(seed)
        self.names = {name: name for name in "MNT"}
        samples = [
            cells(name, X=[0, 1, 50, 51, 52, 53, 54, 55, 90, 91], Keep=range(10),
                  **{c: self.random.permutation(10) + 1 for c in "MN"})
            for name in "AB"
        ]  # fmt: skip
        self.app = App(*samples)
        self.app.ok(
            "neighbourhoods.cell_types_from_values",
            channel="Keep",
            groups=[{"name": "Most", "values": "2 to 9"}],
        )
        gate(self.app, "T", -1, 60)
        scan(self.app)
        self.stale: set[str] = set()
        self.seen: dict[tuple[str, int, str], Any] = {}
        self.fitted = {}
        for name in DIRECT:
            self.find(name)

    def find(self, name: str) -> None:
        n, m, t = (self.names[k] for k in "NMT")
        samples = list(self.app.project.samples)[:2]
        channels = {"R": [m], "Sub": [n], "Typed": [n], "Deep": [n], "Mix": ["D", m]}
        parent = {"Sub": "R", "Deep": "Both"}.get(name, "")
        if name == "High":
            x = {"kind": "label", "name": "D"}
            wide = [[1.5, -9], [2.5, -9], [2.5, 9], [1.5, 9]]
            region(self.app, name, data="cell", x=x, samples=samples, vertices=wide, replace=True)
        elif name == "Both":
            self.app.client.delete("/api/models/Both")
            self.stale.add("Deep")
            self.app.ok("neighbourhoods.combine", samples=None, models=["D", "High"], name="Both")
        else:
            divide(
                self.app, name, replace=True, samples=samples,
                data="cell" if name in ("D", "Mix") else "cells",
                channels=[{"name": c} for c in channels.get(name, [])],
                cell_types=[{"path": [t]}] if name in ("Typed", "D") else [],
                counts="Density", within_model=parent, intensities="Fraction of maximum",
            )  # fmt: skip
        self.stale.discard(name)
        self.seen = {key: was for key, was in self.seen.items() if key[0] != name}
        self.look(name)

    def held(self, number: int, model: str, what: str) -> Any:
        sample = self.app.project.samples[number]
        if what == "scale":
            return sample.microns
        if what == "T":
            return sample.gates[(self.names["T"],)]
        if what in "MN":
            return sample.channels[self.names[what]]
        scanned = model in ("D", "High", "Both", "Mix")
        return (sample.neighbourhoods["cell"] if scanned else sample).labels.get(what, 0)

    def look(self, *models: str, samples: list[int] | None = None) -> None:
        for number in samples or self.app.project.samples:
            for name in models:
                if name in self.app.project.samples[number].labels:
                    for what in DIRECT[name]:
                        self.seen[name, number, what] = np.copy(self.held(number, name, what))

    def change(self) -> str:
        numbers = list(self.app.project.samples)
        some = [int(self.random.choice(numbers))]
        letter = str(self.random.choice(["M", "N"]))
        actual = self.names[letter]
        choice = int(self.random.integers(16))
        if choice == 0:
            equation(self.app, actual, f"11 - [{actual}]", samples=some)
        elif choice == 1:
            equation(self.app, actual, f"[{actual}] + 0")
        elif choice == 2:
            equation(self.app, "Other", f"[{actual}] * {self.random.integers(9)}")
        elif choice == 3:
            new = actual + "x"
            body = {"samples": numbers, "name": actual, "new_name": new}
            assert not self.app.client.post("/api/channels", json=body).json()["warnings"]
            self.names[letter] = new
        elif choice == 4:
            new = self.names["T"] + "x"
            body = {"samples": numbers, "path": [self.names["T"]], "name": new}
            assert self.app.client.post("/api/gates/rename", json=body).status_code == 200
            self.names["T"] = new
        elif choice == 5:
            gate(self.app, self.names["T"], -1, float(self.random.choice([60, 61, 90.5])))
        elif choice == 6:
            microns = float(self.random.choice([1, 1, 2]))
            self.app.client.patch(f"/api/samples/{some[0]}", json={"microns": microns})
        elif choice in (7, 8):
            name = str(self.random.choice(["R", "D", "Both"]))
            groups = [
                {"name": f"{i}", "regions": f"{i}", "colour": "#ff0000"}
                for i in range(1, self.app.project.models[name].n_clusters + 1)
            ][:: 1 if choice == 7 else -1]
            options = {"model": name, "name": name, "replace": True, "groups": groups}
            self.app.ok("neighbourhoods.annotate", samples=None, **options)
        elif choice == 9 or choice > 11:
            ready = [m for m, inputs in DIRECT.items() if not self.stale & set(inputs)]
            old = [m for m in ready if m in self.stale]
            self.find(str(self.random.choice(old or ready)))
        elif choice == 10 and len(numbers) < 4:
            self.app.ok("manage.new_sample", samples=some, cell_types=[{"path": ["Most"]}])
            made = max(self.app.project.samples)
            self.look("R", "Sub", "Typed", samples=[made])
        elif choice == 11 and shown(self.app, "R")["reusable"]:
            assert not refused(self.app, "R")
            self.look("R")
        return f"{choice} {letter} {some}"

    def expected(self) -> set[str]:
        for name, inputs in DIRECT.items():
            for (model, number, what), was in self.seen.items():
                if model == name and not np.array_equal(self.held(number, name, what), was):
                    self.stale.add(name)
            if self.stale & set(inputs):
                self.stale.add(name)
        return self.stale


@pytest.mark.parametrize("seed", range(12))
def test_only_what_could_differ_is_out_of_date(seed: int, tmp_path: Path) -> None:
    watched, done = Watched(seed), []
    for step in range(30):
        done.append(watched.change())
        assert set(DIRECT) - current(watched.app) == watched.expected(), done
        if step % 10 == 9:
            app = reopened(watched.app, tmp_path)
            again = dict(zip(watched.app.project.samples, app.project.samples, strict=True))
            watched.app = app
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

        found, _ = match_rows(known, given, False)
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
