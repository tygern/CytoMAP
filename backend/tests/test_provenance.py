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
    old_file,
    open_file,
    region,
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


def test_old_flags_are_mentioned_until_made_again(tmp_path: Path) -> None:
    app = App(cells(X=[0, 1, 2], N=[2, 4, 1], D=[0, 2, 2], High=[1, 1, 0]))
    path = old_file(app, tmp_path)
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
        assert loaded.trained_from == model.trained_from and list(loaded.trained_from) == [
            before.id
        ]
        assert loaded.called == model.called and loaded.shown == model.shown == [1, 2]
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
    within(app)
    groups = [{"name": "One", "regions": "1", "colour": "#ff0000"}]
    over = {"model": "Sub", "name": "D", "replace": True, "groups": groups}
    done = app.run("neighbourhoods.annotate", samples=None, **over)
    assert done["status"] == "failed" and "a different name" in done["message"]
    app.client.delete("/api/models/Sub")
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
    assert "their centres (Start) have changed" in sample.warnings[0]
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
    assert done["status"] == "failed" and "separate runs" in done["message"]
    done = app.run("neighbourhoods.cluster", samples=[a, b], name="Both", **on_it)
    assert done["status"] == "failed" and "separate runs" in done["message"]
    # What is worked out from it is no more alike.
    for each in (a, b):
        equation(app, "Twice", "2 * [Principal components 1]", samples=[each])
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
    assert not rename(app, 0, "T", "CD3")
    # Something else with the old name is not what the model used.
    body = {"name": "T", "samples": [0], "vertices": box(49, 60)}
    axes = {"x": {"name": "X"}, "y": {"name": "Y"}}
    assert app.client.post("/api/gates", json=body | axes).status_code == 200
    app = reopened(app, tmp_path)
    [a, b] = app.project.samples
    assert app.project.models["R"].options["cell_types"][0]["path"] == ["T"]
    assert not refused_on(app, "R", a) and app.project.samples[a].labels["R"].tolist()[0] == 1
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
    app.ok("neighbourhoods.annotate", samples=None, model="R", groups=groups, name="One")
    groups[0]["regions"] = "1"
    app.ok("neighbourhoods.annotate", samples=None, model="R", groups=groups, name="High")
    app = reopened(app, tmp_path)
    app.project.add([cells("C", **values)])
    new = list(app.project.samples)[-1]
    for name, right in {"One": [1] * 8, "High": [0] * 4 + [1] * 4}.items():
        assert not refused_on(app, name, new)
        assert app.project.samples[new].labels[name].tolist() == right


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
        assert warning.startswith(f"{each['name']}: ") and "are New was a guess" in warning


def test_guesses_made_when_importing_last(tmp_path: Path) -> None:
    folder = tmp_path / "S"
    folder.mkdir()
    (folder / "S_All.csv").write_text("X,Y,Z,M\n1,1,0,5\n1,1,0,6\n9,9,,7\n")
    (folder / "S_T.csv").write_text("X,Y,Z,N\n1,1,0,5\n")
    [source] = csv_import.inspect(folder).samples
    sample, notes = csv_import.load_sample(source, csv_import.inspect(folder).default_options())
    assert len(sample.warnings) == 2 and set(sample.warnings) <= {*notes}
    assert "no Z position" in sample.warnings[0] and "a guess" in sample.warnings[1]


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
        assert len(after) == len(sample) and not after.gates and not after.guesses
    app, done = tried(cells(X=[0, 1], M=[1, 2]), "5,0,,1\n1,0,0,2\n")
    assert done["status"] == "done"
    assert app.project.samples[0].channels["Z"].tolist() == [0, 0, 0]


# One place looks after what models use


def named(name: str, **more: Any) -> dict[str, Any]:
    return {"data": "cells", "channels": [{"name": name}], "intensities": "Sum"} | more


def called(app: App, sample: int, old: str, new: str) -> None:
    body = {"samples": [sample], "name": old, "new_name": new}
    assert app.client.post("/api/channels", json=body).status_code == 200


def reduce(app: App, *samples: int) -> None:
    channels = [{"name": "M"}, {"name": "N"}]
    app.ok("embeddings.reduce", samples=list(samples), data="cells", channels=channels,
           method="Principal components", name="P", intensities="Sum")  # fmt: skip


def two_markers(name: str, shift: float = 0) -> Sample:
    m, n = [1, 9] * 8, np.array([4, 4, 6, 6] * 4) + shift
    return cells(name, X=np.arange(16) + 100 * shift, M=m, N=n, gates={"T": [1] * 16})


def test_a_parent_that_another_sample_replaced_is_noticed() -> None:
    low, high = [0] * 4 + [1] * 4, [1] * 4 + [0] * 4
    app = App(*(
        cells(n, X=range(8), M=range(1, 9), CD3=low, CD8=other)
        for n, other in {"A": low, "B": high}.items()
    ))  # fmt: skip
    divide(app, "R", samples=[0], **named("CD3"))
    divide(app, "Sub", samples=[0], **ON_M, within_model="R", within_regions="2", n_clusters=1)
    divide(app, "R", samples=[0], **named("CD8"), replace=True)
    assert "has changed" in shown(app, "Sub")["outdated"]
    assert not refused_on(app, "R", 1) and refused_on(app, "Sub", 1)


def test_separate_runs_are_never_mixed() -> None:
    app = App(two_markers("A"), two_markers("B", 3))
    reduce(app, 0)
    reduce(app, 1)
    body = {"name": "G", "samples": [0, 1], "vertices": box(-9, 9)}
    axes = {"x": {"name": "P 1"}, "y": {"name": "P 2"}}
    for more in ({"data": "cells"}, {"data": "cells", "as_regions": True}):
        refusal = app.client.post("/api/gates", json=body | axes | more)
        assert refusal.status_code == 422 and "separate runs" in refusal.json()["detail"]
    for analysis, options in {
        "manage.equation": {"name": "Q", "equation": "[P 1] + 1"},
        "simple_plots.histogram": {"data": "cells", "channel": "P 1"},
        "statistics.compare": {"data": "cells", "channels": [{"name": "P 1"}], "cell_types": [T]},
    }.items():
        done = app.run(analysis, samples=[0, 1], **options)
        assert done["status"] == "failed" and "separate runs" in done["message"], analysis
        app.ok(analysis, samples=[0], **options)
    notes = app.ok("manage.merge_samples", name="Both", samples=[0, 1])["notes"]
    assert "Left out P 1, P 2, which came from separate runs" in " ".join(notes)
    assert "P 1" not in app.project.samples[2].channels
    reduce(app, 0, 1)
    app.ok("manage.merge_samples", name="Together", samples=[0, 1])
    assert "P 1" in app.project.samples[3].channels


def test_a_reduction_does_not_depend_on_the_order_of_samples() -> None:
    app = App(two_markers("A"), two_markers("B", 3))
    reduce(app, 0, 1)
    divide(app, "R", **named("P 1"))
    before = app.project.samples[0].channels["P 1"]
    reduce(app, 1, 0)
    np.testing.assert_array_equal(before, app.project.samples[0].channels["P 1"])
    assert current(app) == {"R"} and not refused(app, "R")


def test_values_made_for_neighbourhoods_matter_after_another_scan(tmp_path: Path) -> None:
    app = App(cells(X=[0, 1, 2, 3, 50, 51, 52, 53], M=[1] * 4 + [7] * 4))
    scan(app)
    equation(app, "E", "[M (average)]", data="cell")
    divide(app, "R", data="cell", channels=[{"name": "E"}])
    scan(app)
    app = reopened(app, tmp_path)
    assert current(app) == {"R"}
    equation(app, "E", "[M (average)]", data="cell")
    assert current(app) == {"R"} and not refused(app, "R")
    scan(app)
    equation(app, "E", "[M (average)] / 10", data="cell")
    assert not current(app) and refused(app, "R")


def test_a_name_from_before_another_scan_can_be_used_again() -> None:
    app = App(cells(X=[0, 1, 2, 3, 50, 51, 52, 53], M=[1] * 4 + [7] * 4), two_markers("B"))
    scan(app)
    equation(app, "E", "[M (average)]", data="cell")
    divide(app, "R", data="cell", channels=[{"name": "E"}])
    body = {"samples": [0], "data": "cell", "name": "E", "new_name": "F"}
    assert app.client.post("/api/channels", json=body).status_code == 200
    assert not refused_on(app, "R", 0)
    scan(app, samples=[0])
    equation(app, "E", "[M (average)]", data="cell", samples=[0])
    assert current(app) == {"R"} and not refused_on(app, "R", 0)


def test_ties_go_the_same_way_after_a_new_order(tmp_path: Path) -> None:
    a = cells("A", X=range(8), M=[1] * 4 + [7] * 4)
    app = App(a, cells("B", X=range(8), M=[1, 4, 4, 4, 4, 4, 4, 7]))
    divide(app, "R", samples=[0], **named("M"))
    app.ok("neighbourhoods.apply_model", model="R", samples=[1])
    before = app.project.samples[1].labels["R"]
    reversed_in_place(app, "R")
    app = reopened(app, tmp_path)
    [_, b] = app.project.samples
    assert not refused_on(app, "R", b)
    np.testing.assert_array_equal(app.project.samples[b].labels["R"], 3 - before)


def test_centres_that_several_types_share_are_one_choice() -> None:
    app = App(cells(X=[0, 1, 2, 3, 50, 51, 52, 53], M=[1] * 4 + [7] * 4))
    gate(app, "L", -1, 4)
    gate(app, "Rt", 2.5, 60)
    scan(app, centres=[{"path": ["L"]}, {"path": ["Rt"]}])
    divide(app, "R", data="cell", channels=[{"name": "M"}])
    gate(app, "L", -1, 2.5)
    assert current(app) == {"R"} and not refused(app, "R")
    gate(app, "L", -1, 1.5)
    assert not current(app) and app.project.samples[0].warnings


def test_old_neighbourhoods_of_another_sample_do_not_matter() -> None:
    app = App(two_markers("A"), two_markers("B"))
    gate(app, "Anchor", -1, 9)
    scan(app, samples=[0])
    for name in ("D", "E"):
        region(app, name, data="cell", samples=[0])
    scan(app, samples=[1], centres=[{"path": ["Anchor"]}])
    gate(app, "Anchor", -1, 5)
    assert app.project.samples[1].warnings and current(app) == {"D", "E"}
    app.ok("neighbourhoods.combine", samples=None, models=["D", "E"], name="Both")
    assert current(app) == {"D", "E", "Both"}


@pytest.mark.parametrize("together", [False, True])
def test_names_can_be_exchanged(tmp_path: Path, together: bool) -> None:
    app = App(two_markers("A"), two_markers("B"))
    both = [{"name": "M"}, {"name": "N"}]
    divide(app, "R", data="cells", channels=both, order_equation="[M] - 2 * [N]",
           order_by="An equation", intensities="Sum")  # fmt: skip
    before = app.project.samples[0].labels["R"]
    renames = [("M", "Temp"), ("N", "M"), ("Temp", "N")]
    steps = [(i, *names) for i in (0, 1) for names in renames]
    if together:
        steps = [(i, *names) for names in renames for i in (0, 1)]
    for i, old, new in steps:
        called(app, i, old, new)
        options = app.project.models["R"].options
        assert options["channels"][0]["name"] != options["channels"][1]["name"]
        assert current(app) == {"R"} and not refused(app, "R")
        for sample in app.project.samples.values():
            np.testing.assert_array_equal(sample.labels["R"], before)
    options = app.project.models["R"].options
    assert [c["name"] for c in options["channels"]] == ["N", "M"]
    assert options["order_equation"] == "[N] - 2 * [M]"
    equation(app, "N", "10 - [N]", samples=[1])
    assert not current(reopened(app, tmp_path))


def test_adding_a_workspace_checks_what_is_already_here(tmp_path: Path) -> None:
    values: dict[str, Any] = {"X": np.arange(8) * 10, "M": [1, 9] * 4}
    app = App(cells("A", **values))
    save(app, tmp_path, "before")
    divide(app, "R", **ON_M)
    other = models_only(app, tmp_path, cells("B", **values))
    assert not refused(other, "R")
    save(other, tmp_path, "b")
    app = App()
    open_file(app, tmp_path / "before.cytomap")
    equation(app, "M", "100 * [M]")
    path = {"path": str(tmp_path / "b.cytomap")}
    answer = app.client.post("/api/project/add", json=path).json()
    assert "R is out of date" in " ".join(answer["warnings"]) and not current(app)


def test_new_samples_know_what_models_call_things(tmp_path: Path) -> None:
    gates = {"T": [1] * 8 + [0] * 8, "ROI": [1, 1, 1, 0] * 4}
    app = App(*(cells(n, X=np.arange(16) * 10, M=[1, 9] * 8, gates=gates) for n in "AB"))
    divide(app, "R", **named("M", cell_types=[{"path": ["T"]}]))
    rename(app, 0, "T", "CD3")
    body = {"name": "T", "samples": [0], "vertices": box(75, 155), "replace": True}
    assert (
        app.client.post(
            "/api/gates", json=body | {"x": {"name": "X"}, "y": {"name": "Y"}}
        ).status_code
        == 200
    )
    app.ok("manage.new_sample", samples=[0], cell_types=[{"path": ["ROI"]}], name="Part")
    app.ok("manage.merge_samples", samples=[0, 2], name="Alike")
    app.ok("manage.merge_samples", samples=[0, 1], name="Mixed")
    app = reopened(app, tmp_path)
    [_, _, part, alike, mixed] = app.project.samples
    before = app.project.samples[part].labels["R"]
    assert not refused_on(app, "R", part) and not refused_on(app, "R", alike)
    np.testing.assert_array_equal(app.project.samples[part].labels["R"], before)
    done = app.run("neighbourhoods.apply_model", model="R", samples=[mixed])
    assert done["status"] == "failed" and "different names" in done["message"]


def test_cells_without_a_depth_are_counted_when_shown(tmp_path: Path) -> None:
    app = App(cells(X=[0, 1, 2], Z=[np.nan, np.nan, 0], gates={"T": [0, 1, 1]}))
    assert "2 cells have no Z position" in app.project.samples[0].warnings[0]
    app.ok("manage.new_sample", cell_types=[{"path": ["T"]}], name="Part")
    app = reopened(app, tmp_path)
    first, part = app.project.samples.values()
    assert "2 cells" in first.warnings[0] and "1 cells" in part.warnings[0]


def test_a_guess_belongs_to_its_cell_type(tmp_path: Path) -> None:
    sample, _ = add(tmp_path, cells(X=[0, 0, 20], M=[1, 2, 3]), "X,Y,Z\n0,0,0\n")
    app = App(sample)
    rename(app, 0, "New", "CD3")
    (tmp_path / "t.csv").write_text("X,Y,Z\n20,0,0\n")
    app.ok("manage.add_type", file=str(tmp_path / "t.csv"), name="New")
    app = reopened(app, tmp_path)
    [number] = app.project.samples
    [warning] = app.project.samples[number].warnings
    assert "are CD3 was a guess" in warning
    body = {"samples": [number], "path": ["CD3"]}
    assert app.client.post("/api/gates/remove", json=body).status_code == 200
    assert not app.project.samples[number].warnings


def test_only_a_choice_between_cells_is_a_guess(tmp_path: Path) -> None:
    rows = "X,Y,Z,M\n1,0,0,7\n1,0,0,\n"
    sample, notes = add(tmp_path, cells(X=[1, 1, 5], M=[7, 7, 9]), rows)
    assert len(notes) == 1 and not sample.warnings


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
    "Own": ["E"],
}
"""What each uses. M and N are channels, T a cell type, P a reduction and E made for the scan."""

SCANNED = ("D", "High", "Both", "Mix", "Own")
DIVIDED = [name for name in DIRECT if name not in SCANNED]
LETTERS = "MNTE"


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
        self.names: dict[int, dict[str, Any]] = {
            n: {name: name for name in LETTERS} for n in self.app.project.samples
        }
        """What each sample calls what was called this at first. None if its cells do not agree."""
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
        self.scans: dict[int, Any] = {}
        """The cells that were at the centres, or None for all of them."""
        self.centres: dict[int, str] = {}
        """Which types those were."""
        self.chosen: set[tuple[str, int]] = set()
        """Models, and the samples where they were found from chosen centres."""
        self.old_scans: set[int] = set()
        self.apart: set[tuple[str, int]] = set()
        """Models, and samples that already had other names for what those were found from."""
        self.runs: dict[int, bytes] = {}
        """Everything that the run which made P placed."""
        self.reduce(True)
        for n in self.names:
            self.scan(n, False)
            self.make_own(n, 1)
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
        if what in ("C", "CT"):
            chosen = [self.names[number].get(each, each) for each in what]
            return np.any([sample.gates[(name,)] for name in chosen], axis=0)
        if what == "E":
            table = sample.neighbourhoods.get("cell")
            return table and table.channels.get(self.names[number][what])
        if what == "T":
            return sample.gates[(self.names[number]["T"],)]
        if what == "P 1":
            return sample.channels.get(what)
        if what in "MN":
            values = sample.channels[self.names[number][what]]
            return values[self.held(number, model, "T")] if model == "Typed" else values
        table = sample.neighbourhoods.get("cell") if model in SCANNED else sample
        return table.labels.get(what, 0) if table else 0

    def matches(self, key: tuple[str, int, str]) -> bool:
        model, number, what = key
        now = self.held(number, model, what)
        if now is None:  # It has gone along with the regions, so far.
            return True
        return np.array_equal(now, self.seen[key], equal_nan=True)

    def identity(self, name: str) -> Any:
        """Differs if a parent would divide other cells differently."""
        model = self.app.project.models[name]
        if name in ("High", "Both"):
            return [self.parents[name], list(model.shown)]
        assert model.centres is not None
        return [model.centres.tolist(), list(model.shown)]

    def expected(self) -> set[str]:
        for number, chosen in self.scans.items():
            if chosen is not None and not np.array_equal(
                self.held(number, "", self.centres[number]), chosen
            ):
                self.old_scans.add(number)
        for name, inputs in DIRECT.items():
            mine = [key for key in self.seen if key[0] == name]
            if not all(map(self.matches, mine)):
                self.stale.add(name)
            if any(
                self.identity(parent) != was for parent, was in self.parents.get(name, {}).items()
            ):
                self.stale.add(name)
            if self.stale & set(inputs):
                self.stale.add(name)
        return self.stale

    # Keeping track of it here

    def look(self, name: str, number: int) -> None:
        if self.labels(number, name) is not None:
            centred = name in SCANNED and self.scans.get(number) is not None
            chosen = [self.centres[number]] if centred else []
            for what in DIRECT[name] + chosen:
                needs = {what, "T"} if name == "Typed" else {what}
                known = all(self.names[number][k] is not None for k in needs & {*LETTERS})
                if known and (held := self.held(number, name, what)) is not None:
                    self.seen[name, number, what] = np.copy(held)

    def forget(self, number: int, *models: str) -> None:
        """Regions have gone, but what the model was trained on still matters."""
        for key in list(self.seen):
            model, n, what = key
            kept = number in self.trained[model] and what not in DIRECT
            if what in (
                "C",
                "CT",
            ):  # It may only have been used on these centres, not found from them.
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
            held = self.held(number, key[0], key[2])
            if key in self.seen and key[2] != "Both" and held is not None:
                self.seen[key] = np.copy(held)

    # Changes

    def draw(self, number: int, name: str, right: float) -> None:
        body = {"name": name, "samples": [number], "vertices": box(-1, right), "replace": True}
        axes = {"x": {"name": "X"}, "y": {"name": "Y"}}
        assert self.app.client.post("/api/gates", json=body | axes).status_code == 200

    def reduce(self, together: bool) -> None:
        first = list(self.names)[:2]
        for some in [first] if together else [[n] for n in first]:
            if len({(self.names[n]["M"], self.names[n]["N"]) for n in some}) > 1:
                return
            channels = [{"name": self.names[some[0]][c]} for c in "MN"]
            self.app.ok("embeddings.reduce", samples=some, data="cells", channels=channels,
                        name="P", method="Principal components")  # fmt: skip
            placed = b"".join(self.sample(n).channels["P 1"].tobytes() for n in some)
            self.runs |= dict.fromkeys(some, placed)

    def make_own(self, number: int, times: int) -> None:
        name, m = self.names[number]["E"], self.names[number]["M"]
        if m is not None:
            text = f"[{m} (average)] * {times}"
            equation(self.app, name, text, data="cell", samples=[number])

    def scan(self, number: int, some: bool) -> None:
        both = some and self.names[number]["T"] is not None and self.random.integers(2)
        self.centres[number] = "CT" if both else "C"
        paths = [self.names[number].get(each, each) for each in self.centres[number]]
        centres = [{"path": [name]} for name in paths] if some else []
        scan(self.app, samples=[number], centres=centres)
        self.scans[number] = np.copy(self.held(number, "", self.centres[number])) if some else None
        self.old_scans.discard(number)
        if self.seen:
            self.forget(number, *SCANNED)

    def find(self, name: str) -> bool:
        self.expected()
        first = list(self.names)[:2]
        parents = [p for p in DIRECT[name] if p in DIRECT]
        calls = [{k: self.names[n][k] for k in "MNTE"} for n in first]
        used = {"D": "T", "High": "", "Both": ""}.get(name, DIRECT[name])
        differ = any(calls[0][k] != calls[1][k] for k in used if k in LETTERS)
        if differ or any(self.labels(n, p) is None for n in first for p in parents):
            return False
        (n, m, t), options = (calls[0][k] for k in "NMT"), {"name": name}
        channels = {"R": [m], "Sub": [n], "Typed": [n], "Deep": [n], "Mix": ["D", m]}
        channels |= {"Axis": ["P 1"], "Own": [calls[0]["E"]]}
        if name == "Own" and any(self.held(n, name, "E") is None for n in first):
            return False
        if name == "High":
            x = {"kind": "label", "name": "D"}
            region(self.app, name, data="cell", x=x, samples=first, vertices=box(1.5, 2.5),
                   replace=True)  # fmt: skip
        elif name == "Both":
            self.app.client.delete("/api/models/Both")
            self.stale.add("Deep")
            self.app.ok("neighbourhoods.combine", samples=None, models=["D", "High"], name="Both")
        else:
            options |= {
                "samples": first, "replace": True, "algorithm": "k-means",
                "number": "Choose myself", "n_clusters": 2, "counts": "Density",
                "data": "cell" if name in SCANNED else "cells",
                "channels": [{"name": c} for c in channels.get(name, [])],
                "cell_types": [{"path": [t]}] if name in ("Typed", "D") else [],
                "within_model": {"Sub": "R", "Deep": "Both"}.get(name, ""),
                "intensities": "Sum" if name in ("Axis", "Own") else "Fraction of maximum",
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
        self.apart = {(model, n) for model, n in self.apart if model != name}
        letters = [k for k in used if k in LETTERS]
        for number, names in self.names.items():
            if [names[k] for k in letters] != [calls[0][k] for k in letters]:
                self.apart.add((name, number))
        self.chosen = {(model, n) for model, n in self.chosen if model != name}
        self.chosen |= {
            (name, n) for n in first if {(name, n, "C"), (name, n, "CT")} & {*self.seen}
        }
        return True

    def use(self, name: str, number: int) -> None:
        """Use a model on one sample, which must work only if everything means the same there."""
        if (name, number) in self.apart:  # Names are all that it could go by.
            return
        if name == "Own" and number not in self.trained[name]:
            [channel] = self.app.project.models[name].options["channels"]
            if channel["name"] != self.names[number]["E"]:
                return
        used = [w for w in DIRECT[name] if w in LETTERS]
        fits = name not in self.expected()
        fits &= all(self.names[number][w] is not None for w in used)
        fits &= name != "Own" or self.held(number, name, "E") is not None
        fits &= all(self.labels(number, p) is not None for p in DIRECT[name] if p in DIRECT)
        if name in SCANNED:
            fits &= number in self.scans and number not in self.old_scans
        fits &= name != "Axis" or self.runs.get(number) == self.trained_run
        done = self.app.run("neighbourhoods.apply_model", model=name, samples=[number])
        assert (done["status"] == "done") == fits, (name, number, done["message"], self.names)
        if fits:
            self.look(name, number)

    def rename(self, number: int, letter: str, new: str = "") -> None:
        sample, old = self.sample(number), self.names[number][letter]
        table = sample.neighbourhoods.get("cell")
        if old is None or (letter == "E" and (table is None or old not in table.channels)):
            return
        taken = {*sample.channels, *(path[0] for path in sample.gates)}
        taken |= {*table.channels} if table else set()
        new = new or next(letter + end for end in ("", "x", "y", "z") if letter + end not in taken)
        path, body = "/api/channels", {"samples": [number], "name": old, "new_name": new}
        if letter == "E":
            body["data"] = "cell"
        if letter == "T":
            path, body = "/api/gates/rename", {"samples": [number], "path": [old], "name": new}
        assert self.app.client.post(path, json=body).status_code == 200
        self.names[number][letter] = new

    def change(self) -> str:
        number = int(self.random.choice(list(self.names)))
        letter = str(self.random.choice(["M", "N"]))
        actual, t = self.names[number][letter], self.names[number]["T"]
        choice = int(self.random.integers(32))
        if choice in (0, 1, 5, 15, 16, 18, 24, 25) and None in self.names[number].values():
            return ""
        if choice == 0:
            equation(self.app, actual, f"11 - [{actual}]", samples=[number])
        elif choice == 1:
            equation(self.app, actual, f"[{actual}] + 0", samples=[number])
        elif choice == 2:
            equation(self.app, "Other", f"[X] * {self.random.integers(9)}")
        elif choice in (3, 4):
            self.rename(number, str(self.random.choice([*LETTERS])))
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
        elif choice == 10 and len(self.names) < 5:
            self.app.ok("manage.new_sample", samples=[number], cell_types=[{"path": ["Most"]}])
            made = max(self.app.project.samples)
            self.names[made] = dict(self.names[number])
            self.apart |= {(name, made) for name, n in self.apart if n == number}
            if number in self.runs:
                self.runs[made] = self.runs[number]
            for name in DIVIDED:
                self.look(name, made)
        elif choice in (21, 22) and len(self.names) < 5:
            self.merge()
        elif choice == 23:  # Drawing on what separate runs made is refused.
            first = list(self.names)[:2]
            alike = self.runs[first[0]] == self.runs[first[1]]
            axes = {"x": {"name": "P 1"}, "y": {"name": "P 2"}, "replace": True}
            body = {"name": "Drawn", "samples": first, "vertices": box(-9, 9)} | axes
            assert self.app.client.post("/api/gates", json=body).is_success == alike
        elif choice == 24:
            self.exchange(number)
        elif choice in (25, 26):
            self.expected()
            if number in self.scans and number not in self.old_scans:
                self.make_own(number, int(self.random.choice([1, 1, 2])))
                self.use("Own", number)
        elif choice == 11:
            self.use(str(self.random.choice(["R", "Typed", "D", "Axis", "Own"])), number)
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

    def exchange(self, number: int) -> None:
        """Two channels take each other's names, one at a time."""
        m, n = (self.names[number][k] for k in "MN")
        self.rename(number, "M", "Between")
        self.rename(number, "N", m)
        self.rename(number, "M", n)

    def merge(self) -> None:
        some = [int(n) for n in self.random.choice(list(self.names), 2, replace=False)]
        if len({self.sample(n).microns for n in some}) > 1:
            return
        self.expected()
        self.app.ok("manage.merge_samples", samples=some, name="Merged")
        made = max(self.app.project.samples)
        a, b = (self.names[n] for n in some)
        self.names[made] = {k: a[k] if a[k] == b[k] else None for k in LETTERS} | {"E": "E"}
        self.apart |= {(name, made) for name, n in self.apart if n in some}
        alike = self.runs.get(some[0]) == self.runs.get(some[1])
        assert ("P 1" in self.sample(made).channels) == (alike and some[0] in self.runs)
        if alike and some[0] in self.runs:
            self.runs[made] = self.runs[some[0]]
        for name in DIVIDED:
            self.look(name, made)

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
            called = {names[letter] for names in self.names.values()} - {None}
            for name, inputs in DIRECT.items() if len(called) == 1 else ():
                if letter in inputs and name not in {model for model, _ in self.apart}:
                    options = self.app.project.models[name].options
                    used = [c["name"] for c in options["channels"]]
                    used += ["/".join(c["path"]) for c in options["cell_types"]]
                    assert called <= {*used}, (name, used, called)
        for model in self.app.project.models.values():
            used = [c["name"] for c in model.options.get("channels", [])]
            assert len(used) == len({*used})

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
            far = np.abs(values[:, None] / 8 - np.ravel(model.centres))
            clear = np.ptp(far, axis=1) > 1e-9
            near = np.array(model.shown)[far.argmin(axis=1)]
            found = other.project.samples[0].labels["R"]
            np.testing.assert_array_equal(found[clear], near[clear])

    def check_added(self) -> None:
        """Adding a copy of the workspace says the same of its own regions, and of no others."""
        app = reopened(self.app, self.folder)
        path = {"path": str(self.folder / "again.cytomap")}
        assert app.client.post("/api/project/add", json=path).status_code == 200
        now = current(self.app)
        assert current(app) == now | {f"{name} (2)" for name in now}
        first = list(app.project.samples)[0]
        app.client.post(
            "/api/channels", json={"samples": [first], "name": "P 1", "new_name": "P"}
        )  # fmt: skip
        assert current(app) == now | {f"{name} (2)" for name in now}
        equation(app, "P", "[X] * 3", samples=[first])
        assert current(app) == (now - {"Axis"}) | {f"{name} (2)" for name in now}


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
            watched.check_added()
            app = reopened(watched.app, tmp_path)
            again = dict(zip(watched.app.project.samples, app.project.samples, strict=True))
            watched.app = app
            watched.names = {again[n]: names for n, names in watched.names.items()}
            watched.centres = {again[n]: types for n, types in watched.centres.items()}
            watched.scans = {again[n]: scan for n, scan in watched.scans.items()}
            watched.runs = {again[n]: run for n, run in watched.runs.items()}
            watched.apart = {(m, again[n]) for m, n in watched.apart}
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
