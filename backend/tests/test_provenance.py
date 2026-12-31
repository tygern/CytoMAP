"""Regions must say so when what they came from has changed, however that happened."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from helpers import (
    ON_M,
    App,
    T,
    box,
    cells,
    current,
    divide,
    equation,
    exported,
    open_file,
    refused,
    refused_on,
    region,
    rename,
    reopened,
    repack,
    save,
    scan,
    shown,
    summed,
    two_markers,
    two_places,
)

from cytomap.core.editing import merge, subset
from cytomap.core.model import Model
from cytomap.core.sample import Input, Sample
from cytomap.io import workspace

ALL = {"path": ["All"]}


DENSE = {"data": "cell", "cell_types": [ALL], "counts": "Density"}


INSIDE = {"within_model": "R", "within_regions": "1"}


def ends() -> App:
    """Two cells at one end and six at the other, so that density tells the ends apart."""
    x = [0, 1, 50, 51, 52, 53, 54, 55]
    app = App(cells(X=x, M=range(1, 9), gates={"All": [1] * 8}))
    scan(app)
    divide(app, "D", **DENSE)
    return app


def within(app: App, name: str = "Sub", parent: str = "D") -> None:
    divide(app, name, **ON_M, within_model=parent, within_regions="2")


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


def test_an_extension_that_changes_regions_itself_is_noticed() -> None:
    app = App(two_places(M=range(8)))
    divide(app, "R", **ON_M)
    within(app, parent="R")
    draft = app.project.draft()
    draft.samples[0].labels["R"] = draft.samples[0].labels["R"][::-1].copy()
    app.project.commit(draft, True)
    assert "has changed" in shown(app, "Sub")["outdated"]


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
        assert loaded.shown == model.shown == [1, 2]
        assert loaded.came_from == model.came_from and loaded.signature == model.signature
        assert loaded.measures == model.measures and loaded.mode == model.mode


# Everything that regions used


def reversed_in_place(app: App, name: str) -> None:
    groups = [{"name": f"was {n}", "regions": n, "colour": "#ff0000"} for n in "21"]
    options = {"model": name, "name": name, "replace": True, "groups": groups}
    app.ok("neighbourhoods.annotate", samples=None, **options)


def gate(app: App, name: str, left: float, right: float) -> None:
    body = {"name": name, "samples": list(app.project.samples), "vertices": box(left, right)}
    axes = {"x": {"name": "X"}, "y": {"name": "Y"}, "replace": True}
    response = app.client.post("/api/gates", json=body | axes)
    assert response.status_code == 200, response.text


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
    rename(app, [0], "Anchor", "Start")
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


# Samples, runs and centres


def reduce(app: App, *samples: int) -> None:
    channels = [{"name": "M"}, {"name": "N"}]
    app.ok("embeddings.reduce", samples=list(samples), data="cells", channels=channels,
           method="Principal components", name="P", intensities="Sum")  # fmt: skip


def test_a_parent_that_another_sample_replaced_is_noticed() -> None:
    low, high = [0] * 4 + [1] * 4, [1] * 4 + [0] * 4
    app = App(*(
        cells(n, X=range(8), M=range(1, 9), CD3=low, CD8=other)
        for n, other in {"A": low, "B": high}.items()
    ))  # fmt: skip
    divide(app, "R", samples=[0], **summed("CD3"))
    divide(app, "Sub", samples=[0], **ON_M, within_model="R", within_regions="2", n_clusters=1)
    divide(app, "R", samples=[0], **summed("CD8"), replace=True)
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
    divide(app, "R", **summed("P 1"))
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


def test_ties_go_the_same_way_after_a_new_order(tmp_path: Path) -> None:
    a = cells("A", X=range(8), M=[1] * 4 + [7] * 4)
    app = App(a, cells("B", X=range(8), M=[1, 4, 4, 4, 4, 4, 4, 7]))
    divide(app, "R", samples=[0], **summed("M"))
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


# Parents and densities


def test_new_units_name_the_regions_found_from_densities() -> None:
    app = App(two_places(gates={"T": [1, 1, 1, 1, 0, 0, 0, 0], "B": [0, 0, 0, 0, 1, 1, 1, 1]}))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    choice = {"cell_types": [T, {"path": ["B"]}], "number": "Choose myself", "n_clusters": 2}
    app.ok("neighbourhoods.cluster", name="Dense", counts="Density", **choice)
    app.ok("neighbourhoods.cluster", name="Shares", counts="Composition", **choice)
    changed = app.client.patch("/api/samples/0", json={"microns": 2}).json()
    [note] = changed["warnings"]
    assert "Dense" in note and "Shares" not in note
    assert "Dense" in app.project.samples[0].labels


def test_a_region_is_not_used_without_the_one_that_it_is_within() -> None:
    app = App(two_places(M=range(8)))
    choice = {"data": "cells", "channels": [{"name": "M"}], "number": "Choose myself"}
    app.ok("neighbourhoods.cluster", name="R", n_clusters=2, **choice)
    within = {"within_model": "R", "within_regions": "1"}
    app.ok("neighbourhoods.cluster", name="Sub", n_clusters=2, **choice, **within)
    sample = app.project.samples[0]
    del sample.labels["R"], sample.labels["Sub"]
    refused = app.run("neighbourhoods.apply_model", model="Sub")
    assert refused["status"] == "failed"
    assert refused["message"] == "S has not been divided using R"
    app.ok("neighbourhoods.apply_model", model="R")
    app.ok("neighbourhoods.apply_model", model="Sub")
    np.testing.assert_array_equal(sample.labels["Sub"] > 0, sample.labels["R"] == 1)


def warned(notes: list[str], name: str, about: str) -> bool:
    return len([n for n in notes if n.startswith(f"{name} is out of date") and about in n]) == 1


@pytest.mark.parametrize("route", ["project/add", "models/import"])
def test_regions_never_use_a_stranger_as_their_parent(tmp_path: Path, route: str) -> None:
    source = App(two_places(M=[1, 2, 1, 2, 20, 21, 20, 21]))
    divide(source, "R", **ON_M)
    divide(source, "Sub", **ON_M, **INSIDE)
    assert source.client.delete("/api/models/R").is_success
    assert "R, which it is within, was removed" in shown(source, "Sub")["outdated"]
    assert not shown(source, "Sub")["reusable"]
    save(source, tmp_path, "source")

    app = App(two_places(M=[20, 21, 20, 21, 1, 2, 1, 2]))
    divide(app, "R", **ON_M)
    path = str(tmp_path / "source.cytomap")
    notes = app.client.post(f"/api/{route}", json={"path": path}).json()["warnings"]
    assert warned(notes, "Sub", "was removed")
    assert app.project.models["Sub"].options["within_model"] == "R (not in the file)"
    assert app.run("neighbourhoods.apply_model", model="Sub")["status"] == "failed"


def test_a_file_that_lost_a_parent_is_noticed(tmp_path: Path) -> None:
    app = App(two_places(M=range(8)))
    divide(app, "R", **ON_M)
    divide(app, "Sub", **ON_M, **INSIDE)
    save(app, tmp_path, "a")
    path = tmp_path / "b.cytomap"
    repack(tmp_path / "a.cytomap", path, lambda manifest: manifest["models"].pop(0))
    open_file(app, path, discard=True)
    assert "is missing" in shown(app, "Sub")["outdated"]


def test_replacing_regions_outdates_those_within() -> None:
    app = App(two_places(M=range(8), N=[1, 9, 1, 9, 1, 9, 1, 9]))
    divide(app, "R", **ON_M)
    divide(app, "Sub", **ON_M, **INSIDE)
    divide(app, "R", **ON_M, replace=True)
    assert shown(app, "Sub")["outdated"] == ""
    divide(app, "R", data="cells", channels=[{"name": "N"}], replace=True)
    assert "has changed" in shown(app, "Sub")["outdated"]
    assert shown(app, "R")["outdated"] == ""
    divide(app, "Sub", **ON_M, **INSIDE, replace=True)
    assert shown(app, "Sub")["outdated"] == ""


def test_calibration_outdates_densities_for_good(tmp_path: Path) -> None:
    app = App(two_places(gates={"T": [1, 1, 1, 1, 0, 0, 0, 1]}))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    divide(app, "Dense", cell_types=[T], counts="Density")
    changed = app.client.patch("/api/samples/0", json={"microns": 10}).json()
    assert warned(changed["warnings"], "Dense", "calibrated")
    save(app, tmp_path, "a")
    opened = open_file(app, tmp_path / "a.cytomap").json()
    assert "calibrated" in opened["models"][0]["outdated"]
    refused = app.run("neighbourhoods.apply_model", model="Dense")
    assert refused["status"] == "failed"
    result = app.ok(
        "manage.export",
        folder=str(tmp_path), channels=[{"name": "X"}], cell_types=[], model="Dense", regions="1",
    )  # fmt: skip
    assert warned(result["notes"], "Dense", "calibrated")
    divide(app, "Dense", cell_types=[T], counts="Density", replace=True)
    assert shown(app, "Dense")["outdated"] == ""
    assert app.project.models["Dense"].flat is True


def test_a_failed_change_does_not_leave_a_mark() -> None:
    app = App(two_places(M=range(8)))
    app.project.models["R"] = Model("R", "k-means", "cells", {}, 2)
    with pytest.raises(RuntimeError), app.project.all_or_nothing():
        app.project.models["R"].outdated = "it failed"
        raise RuntimeError
    assert app.project.models["R"].outdated == ""
