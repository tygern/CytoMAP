"""Files, saving and jobs: nothing may be lost, mixed up or changed without saying so."""

import io
import json
import re
import shutil
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import tifffile
from PIL import Image
from test_flowjo import FCS, WSP
from test_out_of_date import App

from cytomap import cli
from cytomap.analyses import manage
from cytomap.analyses.base import REGISTRY, Context, Options, Result, SampleIds, analysis
from cytomap.analyses.extensions import PREFIX
from cytomap.core import images
from cytomap.core.editing import set_channel
from cytomap.core.equations import evaluate
from cytomap.core.model import Model
from cytomap.core.sample import Drawing, Sample
from cytomap.io import csv_import, flowjo, workspace
from cytomap.project import Project

T = {"path": ["T"]}


def cells(name: str = "S", gates: dict[str, Any] | None = None, **channels: Any) -> Sample:
    n = len(next(iter(channels.values())))
    columns = {axis: np.zeros(n) for axis in "XYZ"}
    columns |= {k: np.asarray(v, dtype=np.float64) for k, v in channels.items()}
    flags = {(k,): np.asarray(v, dtype=np.bool_) for k, v in (gates or {}).items()}
    return Sample(name=name, channels=columns, gates=flags)


def save(app: App, folder: Path, name: str, **more: Any) -> Any:
    body = {"folder": str(folder), "name": name} | more
    return app.client.post("/api/project/save", json=body)


def open_file(app: App, path: Path, **more: Any) -> Any:
    return app.client.post("/api/project/open", json={"path": str(path)} | more)


def repack(source: Path, target: Path, change: Callable[[dict[str, Any]], object]) -> None:
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, "w") as new:
        for name in old.namelist():
            content = old.read(name)
            if name == "manifest.json":
                manifest = json.loads(content)
                change(manifest)
                content = json.dumps(manifest).encode()
            new.writestr(name, content)


def points(app: App, *names: str, data: str = "cells", sample: int = 0) -> list[list[float]]:
    body = {"data": data, "columns": [{"kind": "channel", "name": n} for n in names]}
    response = app.client.post(f"/api/samples/{sample}/points", json=body)
    assert response.status_code == 200, response.text
    table = pa.ipc.open_stream(response.content).read_all()
    return [table[f"c{i}"].to_pylist() for i in range(len(names))]


# Opening and saving


def first(key: str, value: object) -> Callable[[dict[str, Any]], object]:
    return lambda manifest: manifest["samples"][0].update({key: value})


@pytest.mark.parametrize(
    "damage",
    [
        first("name", []),
        first("channels", ["X", "Y", "Z", "X"]),
        first("gates", [["T"], ["T"]]),
        first("group", "one"),
        first("annotation", "high"),
        first("channels", ["X", "Y", "Depth", "M"]),
        lambda m: m["models"].append(m["models"][0]),
        lambda m: m["models"][0].update(n_clusters="two"),
        lambda m: m["drawings"]["D"].update(parts=3),
    ],
    ids=["name", "channel", "gate", "group", "annotation", "no Z", "models", "count", "drawing"],
)
def test_a_damaged_file_leaves_the_project_alone(
    tmp_path: Path, damage: Callable[[dict[str, Any]], object]
) -> None:
    good = App(cells(X=[1, 2, 3], M=[4, 5, 6], gates={"T": [1, 0, 1], "U": [0, 0, 1]}))
    good.project.models["R"] = Model("R", "k-means", "cells", {}, 2)
    good.project.drawings["D"] = Drawing("spots", [[[1.0, 2.0]]])
    assert save(good, tmp_path, "good").status_code == 200
    repack(tmp_path / "good.cytomap", tmp_path / "bad.cytomap", damage)

    app = App(cells("Mine", X=[7, 8]))
    save(app, tmp_path, "mine")
    before = app.client.get("/api/project").json()
    refused = open_file(app, tmp_path / "bad.cytomap")
    assert refused.status_code == 422 and "damaged" in refused.json()["detail"]
    refused = app.client.post("/api/project/add", json={"path": str(tmp_path / "bad.cytomap")})
    assert refused.status_code == 422
    assert app.client.get("/api/project").json() == before
    assert save(app, tmp_path, "mine").status_code == 200
    assert len(workspace.load(tmp_path / "mine.cytomap").samples) == 1


def test_scaling_with_infinite_and_undefined_numbers_is_kept(tmp_path: Path) -> None:
    app = App(cells(X=[1, 2]))
    scaling = {"channels": [[0.0, float("inf")], [float("nan"), 1.5]], "most cells": [[3.0]]}
    app.project.models["R"] = Model("R", "k-means", "cells", {}, 2, scaling=scaling)
    app.project.models["Old"] = Model("Old", "k-means", "cells", {}, 2)
    save(app, tmp_path, "a")
    repack(tmp_path / "a.cytomap", tmp_path / "b.cytomap", lambda m: m["models"][1].pop("scaling"))
    assert open_file(app, tmp_path / "b.cytomap").status_code == 200
    np.testing.assert_equal(app.project.models["R"].scaling, scaling)
    assert app.project.models["Old"].scaling is None


def test_a_save_that_waited_for_another_workspace_to_open_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = App(cells("One", X=[1, 2]), cells("Two", X=[1, 2]))
    save(app, tmp_path, "a")
    save(App(cells("Other", X=[1])), tmp_path, "b")
    seen = app.client.get("/api/project").json()["revision"]
    opening, carry_on, load = threading.Event(), threading.Event(), workspace.load

    def slow(path: Path) -> workspace.Contents:
        opening.set()
        carry_on.wait(5)
        return load(path)

    monkeypatch.setattr(workspace, "load", slow)
    found: dict[str, Any] = {}
    opener = threading.Thread(
        target=lambda: found.update(open=open_file(app, tmp_path / "b.cytomap"))
    )
    opener.start()
    opening.wait(5)
    # Without a revision, such as from an older page, the file name still gives it away.
    savers = [
        threading.Thread(target=lambda k=k, m=m: found.update({k: save(app, tmp_path, "a", **m)}))
        for k, m in (("plain", {}), ("seen", {"revision": seen, "overwrite": True}))
    ]
    for saver in savers:
        saver.start()
    time.sleep(0.2)
    carry_on.set()
    for thread in (opener, *savers):
        thread.join()
    assert found["open"].status_code == 200
    assert found["plain"].status_code == 409 and found["plain"].json()["can_replace"]
    assert found["seen"].status_code == 409 and not found["seen"].json()["can_replace"]
    assert found["seen"].json()["stale"]
    assert [s.name for s in load(tmp_path / "a.cytomap").samples] == ["One", "Two"]


def test_changes_that_were_not_on_screen_are_not_saved(tmp_path: Path) -> None:
    app = App(cells("One", X=[1, 2]), cells("Two", X=[1, 2]))
    assert save(app, tmp_path, "a").status_code == 200
    seen = app.client.get("/api/project").json()["revision"]
    assert app.client.delete("/api/samples/0").status_code == 200
    for name in ("a", "b"):
        refused = save(app, tmp_path, name, revision=seen, overwrite=True)
        assert refused.status_code == 409 and refused.json()["stale"], name
    assert len(workspace.load(tmp_path / "a.cytomap").samples) == 2 and app.project.unsaved
    assert not (tmp_path / "b.cytomap").exists()
    assert save(app, tmp_path, "a", revision=app.project.revision).status_code == 200
    assert save(app, tmp_path, "a", revision=app.project.revision).status_code == 200


def test_changes_saved_by_another_copy_are_not_replaced_unasked(tmp_path: Path) -> None:
    save(App(cells(X=[1, 2])), tmp_path, "a")
    one, two = App(), App()
    for app in (one, two):
        assert open_file(app, tmp_path / "a.cytomap", discard=True).status_code == 200
    one.client.patch("/api/samples/0", json={"group": 2})
    two.client.patch("/api/samples/0", json={"annotation": 5})
    assert save(one, tmp_path, "a").status_code == 200
    refused = save(two, tmp_path, "a")
    assert refused.status_code == 409 and refused.json()["can_replace"]
    assert "another copy of CytoMAP" in refused.json()["detail"]
    assert workspace.load(tmp_path / "a.cytomap").samples[0].group == 2
    assert two.project.unsaved
    assert save(two, tmp_path, "a", overwrite=True).status_code == 200
    assert save(two, tmp_path, "a").status_code == 200
    (tmp_path / "a.cytomap").unlink()
    assert save(two, tmp_path, "a").status_code == 200


def test_combining_gives_every_set_of_regions_its_own_name(tmp_path: Path) -> None:
    def app(names: list[str]) -> App:
        samples = [cells(n, X=[0, 1]) for n in names]
        made = App(*samples)
        for i, (sample, name) in enumerate(zip(samples, names, strict=True)):
            sample.labels[name] = np.array([i + 1, 0], np.int32)
            made.project.models[name] = Model(name, "Drawn", "cells", {}, 3)
        return made

    two = app(["R", "R (2)"])
    two.project.models["R (2)"].options = {"within": "R", "regions": [1]}
    two.project.models["All"] = Model("All", "Combined", "cells", {"made_from": ["R", "R (2)"]}, 2)
    save(two, tmp_path, "two")
    one = app(["R"])
    path = {"path": str(tmp_path / "two.cytomap")}
    notes = one.client.post("/api/project/add", json=path).json()["warnings"]
    assert notes == ["R was added as R (3)"]
    assert [list(s.labels) for s in one.project.samples.values()] == [["R"], ["R (3)"], ["R (2)"]]
    models = one.project.models
    assert [(name, model.name) for name, model in models.items()] == [
        (n, n) for n in ("R", "R (3)", "R (2)", "All")
    ]
    assert models["R (2)"].options["within"] == "R (3)"
    assert models["All"].options["made_from"] == ["R (3)", "R (2)"]


def test_averages_from_older_files_count_only_cells_with_a_value(tmp_path: Path) -> None:
    app = App(cells(X=[0, 1, 2, 3], M=[10, 20, np.nan, np.nan]))
    app.ok("neighbourhoods.neighbourhoods", radius=50)
    right = points(app, "M", data="raster")
    assert set(right[0]) == {15}
    save(app, tmp_path, "new")

    def older(manifest: dict[str, Any]) -> None:
        del manifest["rules"]
        for hoods in manifest["samples"][0]["neighbourhoods"].values():
            del hoods["measured"], hoods["own"]

    repack(tmp_path / "new.cytomap", tmp_path / "old.cytomap", older)
    open_file(app, tmp_path / "old.cytomap", discard=True)
    assert points(app, "M", data="raster", sample=1) == right


# Jobs


class Nothing(Options):
    samples: SampleIds = []


@pytest.fixture
def register() -> Iterator[Callable[[Callable[[Context], Result]], str]]:
    """Add an analysis for one test, as an extension would."""
    before = dict(REGISTRY)

    def add(work: Callable[[Context], Result]) -> str:
        def run(context: Context, options: Nothing) -> Result:
            return work(context)

        run.__module__ = f"{PREFIX}test"
        analysis("Test", "Test")(run)
        return f"{PREFIX}test.run"

    yield add
    REGISTRY.clear()
    REGISTRY.update(before)


def test_stopping_and_looking_at_unfinished_changes(
    register: Callable[[Callable[[Context], Result]], str],
) -> None:
    app = App(cells(X=[1, 2, 3], M=[4, 5, 6]))
    started, carry_on = threading.Event(), threading.Event()

    def work(context: Context) -> Result:
        set_channel(context.samples[0], "M", np.zeros(3))
        context.models["Half"] = Model("Half", "Drawn", "cells", {}, 1)
        started.set()
        carry_on.wait(5)
        return Result(changed=True)

    name = register(work)
    before = app.client.get("/api/project").json()
    job = app.client.post(f"/api/analyses/{name}/run", json={"options": {}}).json()
    started.wait(5)
    during = app.client.get("/api/project").json()
    assert during.pop("job") and before.pop("job") is None
    assert during == before and points(app, "M") == [[4, 5, 6]]
    assert app.client.delete(f"/api/jobs/{job['id']}").status_code == 200
    carry_on.set()
    while (job := app.client.get(f"/api/jobs/{job['id']}").json())["status"] == "running":
        time.sleep(0.01)
    assert job["status"] == "cancelled"
    assert app.project.revision == before["revision"] and not app.project.models
    assert points(app, "M") == [[4, 5, 6]]


def test_a_plot_can_count_neighbourhoods_during_an_analysis(
    register: Callable[[Callable[[Context], Result]], str],
) -> None:
    app = App(cells(X=[0, 1, 2], M=[1, 2, 6]))
    app.ok("neighbourhoods.neighbourhoods", radius=50)
    app.ok("manage.equation", name="N", equation="[M] * 2")
    started, carry_on = threading.Event(), threading.Event()

    def work(context: Context) -> Result:
        started.set()
        carry_on.wait(5)
        return Result()

    job = app.client.post(f"/api/analyses/{register(work)}/run", json={"options": {}}).json()
    started.wait(5)
    assert set(points(app, "N", data="raster")[0]) == {6}
    carry_on.set()
    while app.client.get(f"/api/jobs/{job['id']}").json()["status"] == "running":
        time.sleep(0.01)
    # What was counted for the plot is kept, so the next plot is quick.
    points(app, "N", data="raster")
    points(app, "N", data="raster")
    assert "N" in app.project.samples[0].neighbourhoods["raster"].channels


def test_a_late_stop_is_admitted(monkeypatch: pytest.MonkeyPatch) -> None:
    app = App(cells(X=[1, 2, 3], gates={"T": [1, 0, 1]}))
    committing, carry_on, commit = threading.Event(), threading.Event(), app.project.commit

    def slow(*given: Any) -> None:
        committing.set()
        carry_on.wait(5)
        commit(*given)

    monkeypatch.setattr(app.project, "commit", slow)
    url = "/api/analyses/manage.remove_unclassified/run"
    job = app.client.post(url, json={"options": {"samples": [0]}}).json()
    committing.wait(5)
    app.client.delete(f"/api/jobs/{job['id']}")
    carry_on.set()
    while (job := app.client.get(f"/api/jobs/{job['id']}").json())["status"] == "running":
        time.sleep(0.01)
    assert job["status"] == "done" and "too late to stop" in job["result"]["notes"][0]
    assert len(app.project.samples[0]) == 2


def test_bad_additions_undo_everything_else(
    register: Callable[[Callable[[Context], Result]], str],
) -> None:
    app = App(cells(X=[1, 2, 3]))

    def work(context: Context) -> Result:
        set_channel(context.samples[0], "X2", np.zeros(3))
        context.add_samples([cells("New", X=[1]), None])  # type: ignore[list-item]
        return Result(changed=True)

    revision = app.project.revision
    job = app.run(register(work))
    assert job["status"] == "failed" and "Only samples" in job["message"]
    assert len(app.project.samples) == 1 and "X2" not in app.project.samples[0].channels
    assert app.project.revision == revision


# Names


def test_renaming_a_cell_type_in_one_sample_leaves_saved_regions_alone() -> None:
    app = App(
        cells("A", X=[0, 1], gates={"T": [1, 1]}),
        cells("B", X=[0, 1], gates={"T": [1, 0], "B": [0, 1]}),
    )
    app.project.models["R"] = Model("R", "k-means", "cells", {"cell_types": [T]}, 2)
    rename = {"samples": [0], "path": ["T"], "name": "B"}
    found = app.client.post("/api/gates/rename", json=rename).json()
    assert "R still uses the cell type called T" in found["warnings"][0]
    assert app.project.models["R"].options["cell_types"] == [T]
    # Now T means the same everywhere that it exists, but B already meant something else.
    rename = {"samples": [1], "path": ["T"], "name": "B"}
    assert app.client.post("/api/gates/rename", json=rename).status_code == 422

    app.client.post("/api/gates/rename", json={"samples": [0], "path": ["B"], "name": "T"})
    rename = {"samples": [0, 1], "path": ["T"], "name": "New"}
    assert app.client.post("/api/gates/rename", json=rename).json()["warnings"] == []
    assert app.project.models["R"].options["cell_types"] == [{"path": ["New"]}]


def test_an_own_channel_of_neighbourhoods_keeps_its_meaning_when_renamed() -> None:
    app = App(cells(X=[0, 1], M=[1, 3]))
    app.ok("neighbourhoods.neighbourhoods", radius=50)
    app.ok("manage.equation", data="raster", name="Q", equation="[M (average)] + 1")
    rename = {"samples": [0], "data": "raster", "name": "Q", "new_name": "P"}
    assert app.client.post("/api/channels", json=rename).status_code == 200
    assert set(points(app, "P", data="raster")[0]) == {3}
    rename = {"samples": [0], "data": "raster", "name": "M", "new_name": "N"}
    assert app.client.post("/api/channels", json=rename).status_code == 422


def test_names_that_windows_keeps_for_itself(tmp_path: Path) -> None:
    for name in ("NUL.test", "com1.a.b", "aux .x", "CONOUT$", "lpt¹"):
        made = manage.free_path(tmp_path, name).name
        base = made.split(".")[0].rstrip().lower()
        assert base not in {"nul", "com1", "aux", "conout$", "lpt¹"}, made
    assert manage.free_path(tmp_path, "Control.a").name == "Control.a.csv"
    assert save(App(cells(X=[1])), tmp_path, "nul.study").status_code == 422


# Equations and export


def test_arithmetic_on_comparisons_counts() -> None:
    columns = {"A": np.array([2.0, 2, 0]), "B": np.array([2.0, 0, 0])}

    def value(equation: str) -> list[float]:
        return evaluate(equation, columns, 3).tolist()

    assert value("([A]>1)+([B]>1)") == [2, 1, 0]
    assert value("([A]>1)-([B]>1)") == [0, 1, 0]
    assert value("-([A]>1)") == [-1, -1, 0]
    assert value("([A]>1)*([B]>1)") == [1, 0, 0]
    assert value("2^([A]>1)") == [2, 2, 1]
    assert value("abs([A]>1)+abs([B]>1)") == [2, 1, 0]
    assert value("([A]>1) & ~([B]>1)") == [0, 1, 0]
    assert value("([A]>1) + ([B]>1) == 2") == [1, 0, 0]


def test_undefined_results_are_blank() -> None:
    columns = {"A": np.array([1.0, 0, 4, -1]), "D": np.array([0.0, 0, 2, 0])}
    np.testing.assert_equal(evaluate("[A] / [D]", columns, 4), [np.nan, np.nan, 2, np.nan])
    np.testing.assert_equal(evaluate("log([D])", columns, 4)[0], np.nan)
    app = App(cells(X=[0, 1], A=[1, 4], D=[0, 2]))
    app.ok("manage.equation", name="R", equation="[A] / [D]")
    app.ok("neighbourhoods.neighbourhoods", radius=50)
    assert set(points(app, "R", data="raster")[0]) == {2}


@pytest.mark.parametrize("calculation", ["Corrected", "MATLAB slow"])
def test_totals_and_averages_are_named_and_right(tmp_path: Path, calculation: str) -> None:
    whole = calculation == "MATLAB slow"  # It has no way to leave out blank values.
    values = [10, 20, 30, 40] if whole else [10, 20, np.nan, np.nan]
    app = App(cells(X=[0, 1, 2, 3], M=values))
    app.ok("neighbourhoods.neighbourhoods", radius=50, calculation=calculation)
    total, average = np.nansum(values), np.nanmean(values)
    for name, equation, expected in (
        ("Plain", "[M]", total),
        ("Total", "[M (total)]", total),
        ("Average", "[M (average)]", average),
        ("Marked", "[M (channel) (average)]", average),
    ):
        app.ok("manage.equation", data="raster", name=name, equation=equation)
        assert set(points(app, name, data="raster")[0]) == {expected}, name
    for choice, heading, expected in (
        ("Total over the cells", "M (total)", total),
        ("Average over the cells", "M (average)", average),
    ):
        folder = tmp_path / heading
        folder.mkdir()
        chosen = {"channels": [{"name": n} for n in ("X", "M", "Average")]}
        app.ok("manage.export", data="raster", folder=str(folder), channel_values=choice, **chosen)
        [file] = folder.iterdir()
        table = pd.read_csv(file)
        assert list(table) == ["X", heading, "Average", "Cells per neighbourhood"]
        assert set(table[heading]) == {expected} and set(table["Average"]) == {average}
    refused = app.run("manage.equation", name="Q", equation="[M (average)]")
    assert "only one value each" in refused["message"]


def test_exported_headings_never_replace_each_other(tmp_path: Path) -> None:
    app = App(cells(X=[0, 1], M=[1, 2], gates={"M": [1, 1]}, **{"M (cell type)": [7, 8]}))
    wanted = {"channels": [{"name": "M"}, {"name": "M (cell type)"}]}
    app.ok("manage.export", cell_types=[{"path": ["M"]}], folder=str(tmp_path), **wanted)
    [file] = tmp_path.iterdir()
    table = pd.read_csv(file)
    assert list(table) == ["M", "M (cell type)", "M (cell type) (2)"]
    assert table["M (cell type)"].tolist() == [7, 8]


# Reading files


def imported(folder: Path, **files: str) -> tuple[Sample, list[str]]:
    folder.mkdir()
    for name, text in files.items():
        (folder / f"{name}.csv").write_text(text)
    found = csv_import.inspect(folder)
    sample, notes = csv_import.load_sample(found.samples[0], found.default_options())
    return sample, found.samples[0].warnings + notes


def test_rows_that_disagree_are_different_cells(tmp_path: Path) -> None:
    files = {"A": "X,Y,CD3\n1,2,10\n", "B": "X,Y,CD3,CD8\n1,2,90,5\n", "C": "X,Y\n7,8\n"}
    sample, notes = imported(tmp_path / "S", **files)
    assert len(sample) == 3
    np.testing.assert_equal(sample.channels["CD3"], [10, 90, np.nan])
    assert not (sample.gates[("A",)] & sample.gates[("B",)]).any()
    assert "was a guess" in " ".join(notes)
    # Listed in another order, each still finds the row that it agrees with.
    files = {
        "A": "X,Y,CD3\n1,2,10\n1,2,90\n",
        "B": "X,Y,CD3,CD8\n1,2,90,5\n1,2,10,6\n",
        "C": "X,Y\n1,2\n",
    }
    sample, _ = imported(tmp_path / "T", **files)
    assert len(sample) == 2 and sample.gates[("C",)].sum() == 1
    assert dict(zip(sample.channels["CD3"], sample.channels["CD8"], strict=True)) == {10: 6, 90: 5}


def test_a_csv_and_an_excel_file_with_one_name(tmp_path: Path) -> None:
    (tmp_path / "CD4.csv").write_text("X,Y,M\n1,2,10\n")
    pd.DataFrame({"X": [3], "Y": [4], "M": [50]}).to_excel(tmp_path / "CD4.xlsx", index=False)
    found = csv_import.inspect(tmp_path)
    assert found.cell_types == ["CD4", "CD4 (xlsx)"]
    assert "CD4.csv is already called CD4" in " ".join(found.samples[0].warnings)
    sample, _ = csv_import.load_sample(found.samples[0], found.default_options())
    assert [g.tolist() for g in sample.gates.values()] == [[True, False], [False, True]]


def test_adding_a_cell_type_says_what_it_cannot_tell(tmp_path: Path) -> None:
    file = tmp_path / "t.csv"
    app = App(cells(X=[1, 1, 5], Y=[2, 2, 5], Z=[0, 10, 0], M=[10, 10, 3]))
    add = {"file": str(file), "name": "New"}
    file.write_text("X,Y,M\n1,2,10\n")
    refused = app.run("manage.add_type", **add)
    assert refused["status"] == "failed" and "no Z positions" in refused["message"]
    assert ("New",) not in app.project.samples[0].gates
    file.write_text("X,Y,M\n5,5,3\n")
    app.ok("manage.add_type", **add)
    assert app.project.samples[0].gates[("New",)].tolist() == [False, False, True]

    file.write_text("X,Y,Z,M,M\n8.123456789,5,0,3,4\n")
    notes = app.ok("manage.add_type", **add | {"name": "More"})["notes"]
    assert "two columns called 'M'" in " ".join(notes)
    assert app.project.samples[0].channels["X"][-1] == 8.123456789


def test_adding_a_cell_type_updates_drawn_gates(tmp_path: Path) -> None:
    app = App(cells(X=[1, 9], Y=[1, 9]))
    box = {
        "samples": [0], "name": "Box", "x": {"name": "X"}, "y": {"name": "Y"},
        "vertices": [[0, 0], [5, 0], [5, 5], [0, 5]],
    }  # fmt: skip
    assert app.client.post("/api/gates", json=box).status_code == 200
    (tmp_path / "t.csv").write_text("X,Y,Z\n2,2,0\n")
    app.ok("manage.add_type", file=str(tmp_path / "t.csv"), name="New")
    assert app.project.samples[0].gates[("Box",)].tolist() == [True, False, True]


def linked(folder: Path, original: Path, groups: str = "") -> Path:
    """The workspace, saying that its files are in another folder."""

    def local(match: re.Match[str]) -> str:
        return f'uri="{(original / match[1].split("/")[-1]).as_uri()}"'

    text = re.sub('uri="([^"]+)"', local, WSP.read_text(encoding="utf-8"))
    folder.mkdir(exist_ok=True)
    (folder / WSP.name).write_text(
        text.replace("</Groups>", f"{groups}</Groups>", 1), encoding="utf-8"
    )
    return folder / WSP.name


def member_of(**groups: list[int]) -> str:
    return "".join(
        f'<GroupNode name="{name}"><Group name="{name}"><SampleRefs>'
        + "".join(f'<SampleRef sampleID="{number}"/>' for number in numbers)
        + "</SampleRefs></Group></GroupNode>"
        for name, numbers in groups.items()
    )


def test_flowjo_uses_the_file_that_the_workspace_refers_to(tmp_path: Path) -> None:
    right, wrong = FCS[:2]
    original = tmp_path / "original"
    original.mkdir()
    shutil.copy(right, original)
    [expected], _ = flowjo.load_workspace(linked(tmp_path / "study", original))
    shutil.copy(wrong, tmp_path / "study" / right.name)
    [sample], notes = flowjo.load_workspace(tmp_path / "study" / WSP.name)
    np.testing.assert_array_equal(sample.channels["X"], expected.channels["X"])
    assert "which is different" in " ".join(notes)

    # Only the exact file settles it. A folder of the same name could belong to another study.
    for place in ("original", "elsewhere"):
        original = original.rename(tmp_path / "study" / place)
        with pytest.raises(ValueError, match=f"which are different: .*{place}"):
            flowjo.load_workspace(tmp_path / "study" / WSP.name)
    shutil.copy(right, tmp_path / "study")
    [sample], _ = flowjo.load_workspace(tmp_path / "study" / WSP.name)
    np.testing.assert_array_equal(sample.channels["X"], expected.channels["X"])


def test_flowjo_samples_without_a_group_are_not_treated(tmp_path: Path) -> None:
    entries, _ = flowjo._read_entries(WSP, [])
    text = WSP.read_text(encoding="utf-8")
    numbers = {
        name: int(re.search(rf'name="{re.escape(name)}"[^>]*sampleID="(\d+)"', text)[1])  # type: ignore[index]
        for name in entries
    }
    used = [f for f in FCS if f.name in numbers][:3]
    a, b, _ = (numbers[f.name] for f in used)
    original = tmp_path / "original"
    original.mkdir()
    for file in used:
        shutil.copy(file, original)
    path = linked(tmp_path / "study", original, member_of(Treated=[a], Control=[b, a]))
    samples, notes = flowjo.load_workspace(path)
    groups = {s.name: s.group for s in samples}
    assert [groups[f.stem] for f in used] == [1, 2, 3]
    text = " ".join(notes)
    assert "1 is Treated, 2 is Control, 3 is in no group" in text
    assert f"{used[0].stem} is in several groups, Treated, Control" in text


@pytest.mark.parametrize("kind", ["u2", "f4"])
@pytest.mark.parametrize("stacked", [False, True])
def test_shrinking_an_image_keeps_single_bright_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, stacked: bool
) -> None:
    monkeypatch.setattr(images, "LARGEST", 32)
    pixels = np.zeros((2, 50, 65), kind)
    spots = [(1, 1), (10, 21), (31, 40), (49, 64)]
    for y, x in spots:
        pixels[1, y, x] = 900
    path = tmp_path / "a.tif"
    if stacked:
        tifffile.imwrite(path, pixels, photometric="minisblack")
        channel = 1
    else:
        tifffile.imwrite(path, pixels[1])
        channel = 0
    png = images.render(path, {channel: ("#ffffff", 0, 100)})
    drawn = np.asarray(Image.open(io.BytesIO(png)))[:, :, 0]
    assert drawn.shape == (17, 22)
    assert np.argwhere(drawn).tolist() == [[y // 3, x // 3] for y, x in spots]
    even = images._averaged(np.full((5, 7), 8, kind), 3)
    np.testing.assert_allclose(even, 8)


def test_the_key_is_not_written_to_a_log(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """The packaged app has no terminal, so what it prints goes to a file that people send."""
    monkeypatch.setattr(cli, "static_dir", lambda: tmp_path)
    monkeypatch.setattr(cli, "load_extensions", list)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda n: "very-secret")
    monkeypatch.setattr(cli.uvicorn.Server, "run", lambda *_, **__: None)
    monkeypatch.setattr("sys.argv", ["cytomap", "--no-browser", "--url-file", str(tmp_path / "u")])
    cli.main(window=True, logged=True)
    said = capsys.readouterr().out
    assert "running at http://127.0.0.1:" in said and "very-secret" not in said
    assert (tmp_path / "u").read_text().endswith("very-secret")
    cli.main()
    assert "very-secret" in capsys.readouterr().out


# Behaviour that the shared base put right, through the interface that the app uses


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


def test_neighbourhood_results_and_surfaces_keep_their_channels() -> None:
    app = App(cells(X=np.arange(8), Y=np.arange(8) % 2, M=np.arange(1, 9), gates={"T": [1] * 8}))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    app.ok("manage.equation", data="raster", name="Q", equation="[Cells per neighbourhood]")
    before = points(app, "Q", data="raster")
    assert (
        "already uses the name Q" in app.run("manage.equation", name="Q", equation="1")["message"]
    )
    assert points(app, "Q", data="raster") == before

    app.ok("spatial.surface", name="W", x="M", y="Y", radius=10, smallest_region=0)
    rename = {"samples": [0], "name": "M", "new_name": "Marker"}
    assert app.client.post("/api/channels", json=rename).status_code == 200
    [surface] = app.client.get("/api/project").json()["samples"][0]["surfaces"]
    assert surface["axes"] == ["Marker", "Y"]
    app.ok("manage.equation", name="Marker", equation="1", replace=True)
    [surface] = app.client.get("/api/project").json()["samples"][0]["surfaces"]
    assert surface["axes"] == ["Marker (earlier)", "Y"]


def test_combined_project_keeps_ids_and_names(tmp_path: Path) -> None:
    project = Project([cells(X=[1]), cells(X=[1])])
    project.save(tmp_path / "a.cytomap")
    project.open(tmp_path / "a.cytomap")
    assert list(project.samples) == [2, 3] and not project.unsaved


# Second check of these fixes


def two_places(**channels: Any) -> Sample:
    """Four cells close together, and four more far away."""
    return cells(X=[0, 1, 2, 3, 500, 501, 502, 503], **channels)


def region(app: App, name: str, data: str = "raster", **axes: Any) -> None:
    """Everything to the left."""
    gate = {
        "samples": [0], "data": data, "name": name, "x": {"name": "X"}, "y": {"name": "Y"},
        "vertices": [[-900, -900], [250, -900], [250, 900], [-900, 900]],
    } | axes  # fmt: skip
    response = app.client.post("/api/gates", json=gate)
    assert response.status_code == 200, response.text


def test_blanks_stay_blank_in_equations() -> None:
    columns = {"M": np.array([4.0, 4, 4]), "D": np.array([2.0, 0, np.nan])}
    blank = np.nan
    for equation, expected in {
        "[M]/[D] > 1": [1, blank, blank],
        "~([M]/[D])": [0, blank, blank],
        "[M]/[D] & 0": [0, blank, blank],
        "1 | [M]/[D]": [1, blank, blank],
        "1 ^ ([M]/[D])": [1, blank, blank],
        "([M]/[D]) ^ 0": [1, blank, blank],
        "1 / ([M]/[D])": [0.5, blank, blank],
        "mean([M]/[D])": [2, 2, 2],
        "max([M]/[D])": [2, 2, 2],
        "sum(1/(0*[M]))": [blank, blank, blank],
    }.items():
        np.testing.assert_array_equal(evaluate(equation, columns, 3), expected, equation)
    infinite = {"M": np.array([1.0, np.inf])}
    np.testing.assert_array_equal(evaluate("[M] > 0", infinite, 2), [1, np.nan])


def test_names_that_could_mean_two_things_are_refused() -> None:
    sample = two_places(M=[2] * 8, **{"M (cell type)": [7] * 8, "M (average)": [30] * 8})
    sample.gates[("M",)] = np.arange(8) % 2 == 0
    app = App(sample)
    refused = app.run("manage.equation", name="A", equation="[M (cell type)]")
    assert "[M (cell type) (channel)]" in refused["message"]
    app.ok("manage.equation", name="A", equation="[M (cell type) (channel)]")
    assert sample.channels["A"].tolist() == [7] * 8
    app.ok("manage.equation", name="B", equation="[M (average)]")
    assert sample.channels["B"].tolist() == [30] * 8

    app.ok("neighbourhoods.neighbourhoods", radius=20)
    table = sample.neighbourhoods["raster"]
    used = table.counts > 0
    refused = app.run("manage.equation", data="raster", name="C", equation="[M (average)]")
    assert "[M (channel) (average)]" in refused["message"]
    app.ok("manage.equation", data="raster", name="C", equation="[M (channel) (average)]")
    made = app.project.samples[0].neighbourhoods["raster"].channels["C"]
    assert set(made[used]) == {2}


def test_own_channels_are_not_labelled_as_totals(tmp_path: Path) -> None:
    app = App(two_places(M=range(8)))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    table = app.project.samples[0].neighbourhoods["raster"]
    table.set_own("M", np.arange(len(table), dtype=np.float64))
    app.ok(
        "manage.export", data="raster", folder=str(tmp_path),
        channels=[{"name": "M"}], cell_types=[], include_types=False,
    )  # fmt: skip
    [file] = tmp_path.glob("*.csv")
    frame = pd.read_csv(file)
    assert "M" in frame and not [c for c in frame if c.startswith("M (")]
    np.testing.assert_array_equal(frame["M"], table.channels["M"][table.counts > 0])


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


def test_a_new_sample_says_which_regions_it_left_out() -> None:
    app = App(two_places(gates={"T": [1] * 8}))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    region(app, "R")
    notes = app.ok("manage.new_sample", name="New", cell_types=[T])["notes"]
    assert "Left out regions of neighbourhoods: R" in " ".join(notes)


def test_blanks_filled_during_import_still_match(tmp_path: Path) -> None:
    file = tmp_path / "t.csv"
    file.write_text("X,Y,Z,M,N\n0,0,0,,4\n1,1,0,5,4\n9,9,0,5,\n")
    # The blank M was filled with 0. The cell at 9 has another M, so it is a different one.
    app = App(cells(X=[0, 1, 9], Y=[0, 1, 9], M=[0, 5, 6], N=[4, 4, 4]))
    app.ok("manage.add_type", file=str(file), name="New")
    sample = app.project.samples[0]
    assert sample.gates[("New",)].tolist() == [True, True, False, True]


# Files from earlier versions


def old_file(app: App, folder: Path, change: Callable[[dict[str, Any]], object]) -> Path:
    assert save(app, folder, "new").status_code == 200

    def older(manifest: dict[str, Any]) -> None:
        manifest.pop("rules", None)
        for hoods in manifest["samples"][0]["neighbourhoods"].values():
            hoods.pop("own", None)
        change(manifest)

    repack(folder / "new.cytomap", folder / "old.cytomap", older)
    return folder / "old.cytomap"


def nothing(manifest: dict[str, Any]) -> None:
    pass


def test_old_neighbourhood_results_are_kept_under_a_free_name(tmp_path: Path) -> None:
    app = App(two_places(P=range(8), M=range(8)))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    sample = app.project.samples[0]
    table = sample.neighbourhoods["raster"]
    table.total("M")
    scores = np.arange(len(table)) * 1.5 - 3
    table.set_own("P", scores)
    app.project.models["R"] = Model("R", "k-means", "raster", {"channels": [{"name": "P"}]}, 2)
    path = old_file(app, tmp_path, nothing)
    before = path.read_bytes()

    opened = open_file(app, path, discard=True)
    notes = " ".join(opened.json()["warnings"])
    assert "It is now called P (neighbourhoods)" in notes and "M (neighbourhoods)" not in notes
    [sample] = app.project.samples.values()
    table = sample.neighbourhoods["raster"]
    np.testing.assert_array_equal(table.channels["P (neighbourhoods)"], scores)
    assert table.own == {"P (neighbourhoods)"}
    assert app.project.models["R"].options["channels"] == [{"name": "P (neighbourhoods)"}]
    assert path.read_bytes() == before
    save(app, tmp_path, "again")
    assert open_file(app, tmp_path / "again.cytomap", discard=True).json()["warnings"] == []


def test_old_infinite_values_become_blank(tmp_path: Path) -> None:
    app = App(two_places(Q=[2, 2, np.inf, 2, 4, 4, 4, 4]))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    notes = open_file(app, old_file(app, tmp_path, nothing), discard=True).json()["warnings"]
    [number] = app.project.samples
    assert "infinite values of Q" in " ".join(notes)
    assert np.isnan(app.project.samples[number].channels["Q"][2])
    [average] = points(app, "Q", data="raster", sample=number)
    assert {round(v, 9) for v in average if not np.isnan(v)} == {2, 4}


def test_old_regions_follow_their_neighbourhoods(tmp_path: Path) -> None:
    app = App(two_places(M=range(8)))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    region(app, "Kept")
    region(app, "Gone")
    region(app, "Totals", y={"name": "M"})
    sample = app.project.samples[0]
    right = sample.labels["Kept"].copy()
    sample.labels["Kept"] = np.full(8, 1, dtype=np.int32)
    del sample.neighbourhoods["raster"].labels["Gone"]
    opened = open_file(app, old_file(app, tmp_path, nothing), discard=True).json()
    notes = " ".join(opened["warnings"])
    [sample] = app.project.samples.values()
    np.testing.assert_array_equal(sample.labels["Kept"], right)
    assert "Gone" not in sample.labels
    assert "4 cells changed their region of Kept" in notes
    assert "no longer have regions of Gone" in notes
    assert "Totals is out of date: it may have been drawn on the total" in notes


@pytest.mark.parametrize(
    "damage",
    [{"log": []}, {"log": [False]}, {"axes": ["X"]}, {"points": [[1.0]]}],
    ids=["no log", "one log", "one axis", "flat point"],
)
def test_a_damaged_outline_leaves_the_project_alone(tmp_path: Path, damage: dict[str, Any]) -> None:
    good = App(cells(X=[1, 2]))
    region(good, "G", data="cells")
    save(good, tmp_path, "good")

    def change(manifest: dict[str, Any]) -> None:
        manifest["samples"][0]["shapes"][0].update(damage)

    repack(tmp_path / "good.cytomap", tmp_path / "bad.cytomap", change)
    app = App(cells("Mine", X=[7, 8]))
    before = app.client.get("/api/project").json()
    refused = open_file(app, tmp_path / "bad.cytomap", discard=True)
    assert refused.status_code == 422 and "damaged" in refused.json()["detail"]
    assert app.client.get("/api/project").json() == before


def test_what_cannot_be_opened_never_replaces_a_good_file(tmp_path: Path) -> None:
    app = App(cells(X=[1, 2]))
    assert save(app, tmp_path, "a").status_code == 200
    good = (tmp_path / "a.cytomap").read_bytes()
    app.project.samples[0].group = "one"  # type: ignore[assignment]
    app.project.unsaved = True
    refused = save(app, tmp_path, "a", overwrite=True)
    assert refused.status_code == 422 and "could not be opened again" in refused.json()["detail"]
    assert (tmp_path / "a.cytomap").read_bytes() == good


@pytest.mark.parametrize("bad", ["words", "no gates"])
def test_additions_that_could_not_be_saved_are_refused(
    register: Callable[[Callable[[Context], Result]], str], bad: str
) -> None:
    app = App(cells(X=[1, 2, 3]))

    def work(context: Context) -> Result:
        set_channel(context.samples[0], "X2", np.zeros(3))
        new = cells("New", X=[1, 2])
        if bad == "words":
            new.channels["M"] = np.array(["a", "b"])
        else:
            new.gates = None  # type: ignore[assignment]
        context.add_samples([new])
        return Result(changed=True)

    revision = app.project.revision
    assert app.run(register(work))["status"] == "failed"
    assert app.project.revision == revision and len(app.project.samples) == 1
    assert "X2" not in app.project.samples[0].channels
    assert app.client.get("/api/project").status_code == 200


def test_a_region_within_a_renamed_region_keeps_its_parent(tmp_path: Path) -> None:
    other = App(two_places(M=range(8)))
    other.project.models["R"] = Model("R", "k-means", "cells", {}, 2)
    inside = {"within_model": "R", "within_regions": "1"}
    other.project.models["Sub"] = Model("Sub", "k-means", "cells", inside, 2)
    save(other, tmp_path, "other")
    app = App(two_places(M=range(8)))
    app.project.models["R"] = Model("R", "k-means", "cells", {}, 3)
    path = str(tmp_path / "other.cytomap")
    assert app.client.post("/api/models/import", json={"path": path}).status_code == 200
    assert app.project.models["Sub"].options["within_model"] == "R (2)"


def test_renaming_a_channel_leaves_regions_that_use_another_with_that_name() -> None:
    app = App(two_places(M=range(8)))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    table = app.project.samples[0].neighbourhoods["raster"]
    table.set_own("M", np.arange(len(table)))
    divide(app, "R", data="raster", channels=[{"name": "M"}])
    body = {"samples": [0], "name": "M", "new_name": "CD4"}
    changed = app.client.post("/api/channels", json=body)
    assert changed.status_code == 200, changed.text
    assert app.project.models["R"].options["channels"][0]["name"] == "M"
    assert not changed.json()["warnings"] and not shown(app, "R")["outdated"]


def test_an_edit_of_something_that_changed_is_refused() -> None:
    app = App(cells(X=[1, 2], M=[1, 2], gates={"T": [1, 0]}))
    seen = app.project.revision
    assert app.client.patch("/api/samples/0", json={"group": 2, "revision": seen}).is_success
    edits: list[tuple[str, str, dict[str, Any]]] = [
        ("PATCH", "/api/samples/0", {"group": 3}),
        ("POST", "/api/gates/rename", {"samples": [0], "path": ["T"], "name": "U"}),
        ("POST", "/api/gates/remove", {"samples": [0], "path": ["T"]}),
        ("POST", "/api/channels", {"samples": [0], "name": "M", "new_name": "W"}),
        ("POST", "/api/gates", {
            "samples": [0], "data": "cells", "name": "G", "x": {"name": "X"}, "y": {"name": "Y"},
            "vertices": [[0, -1], [5, -1], [5, 5]],
        }),
    ]  # fmt: skip
    for method, url, body in edits:
        refused = app.client.request(method, url, json=body | {"revision": seen})
        assert refused.status_code == 409, (url, refused.text)
        assert "have changed" in refused.json()["detail"]
    assert app.project.samples[0].group == 2 and list(app.project.samples[0].gates) == [("T",)]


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


# Results that must be found again


def warned(notes: list[str], name: str, about: str) -> bool:
    return len([n for n in notes if n.startswith(f"{name} is out of date") and about in n]) == 1


def shown(app: App, name: str) -> dict[str, Any]:
    models = app.client.get("/api/project").json()["models"]
    return next(model for model in models if model["name"] == name)


def divide(app: App, name: str, **more: Any) -> dict[str, Any]:
    choice = {"number": "Choose myself", "n_clusters": 2, "name": name}
    return app.ok("neighbourhoods.cluster", **choice | more)


ON_M = {"data": "cells", "channels": [{"name": "M"}]}
INSIDE = {"within_model": "R", "within_regions": "1"}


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


def forget_units(manifest: dict[str, Any]) -> None:
    for model in manifest["models"]:
        del model["flat"], model["outdated"]


def test_units_of_old_densities(tmp_path: Path) -> None:
    app = App(two_places(gates={"T": [1, 1, 1, 1, 0, 0, 0, 1]}))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    divide(app, "Dense", cell_types=[T], counts="Density")

    # A sample with the right name could be another one, or could have been calibrated since.
    open_file(app, old_file(app, tmp_path, forget_units), discard=True)
    assert "units and sizes" in app.project.models["Dense"].outdated


def old_cells(tmp_path: Path, change: Callable[[Sample], object]) -> tuple[App, list[str]]:
    """A workspace with regions of neighbourhoods and of cells, opened as if it were old."""
    app = App(two_places(M=[0, 0, 0, 0, 5, 6, 7, 8]))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    divide(app, "Cells", **ON_M)
    divide(app, "Hoods", channels=[{"name": "Cells per neighbourhood"}])
    change(app.project.samples[0])
    path = old_file(app, tmp_path, forget_units)
    notes = open_file(app, path, discard=True).json()["warnings"]
    save(app, tmp_path, "again")
    open_file(app, tmp_path / "again.cytomap", discard=True)
    return app, notes


def test_old_regions_that_are_still_right_are_not_outdated(tmp_path: Path) -> None:
    app, notes = old_cells(tmp_path, lambda sample: None)
    assert not shown(app, "Cells")["outdated"] and not shown(app, "Hoods")["outdated"]
    assert shown(app, "Cells")["reusable"]
    assert [n for n in notes if "Channels made from equations" in n]


def test_old_regions_that_left_out_zeros_are_outdated(tmp_path: Path) -> None:
    def leave_out(sample: Sample) -> None:
        sample.labels["Cells"] = np.where(sample.channels["M"] == 0, 0, 1).astype(np.int32)

    app, notes = old_cells(tmp_path, leave_out)
    assert warned(notes, "Cells", "left out rows that measure 0")
    assert "left out rows" in shown(app, "Cells")["outdated"]


def test_old_regions_of_empty_space_are_outdated(tmp_path: Path) -> None:
    def fill(sample: Sample) -> None:
        table = sample.neighbourhoods["raster"]
        table.labels["Hoods"] = np.maximum(table.labels["Hoods"], 1)

    app, notes = old_cells(tmp_path, fill)
    assert warned(notes, "Hoods", "without any cells")
    assert not shown(app, "Hoods")["reusable"]


@pytest.mark.parametrize("mode", ["Corrected", "MATLAB slow"])
def test_old_volumes_are_worked_out_again(tmp_path: Path, mode: str) -> None:
    random = np.random.default_rng(1)
    places = {axis: random.uniform(0, 30, 400) for axis in "XYZ"}
    app = App(cells(**places, gates={"T": np.arange(400) % 2}))
    app.ok("neighbourhoods.neighbourhoods", radius=10, calculation=mode)
    divide(app, "Dense", cell_types=[T], counts="Density inside the tissue")
    table = app.project.samples[0].neighbourhoods["raster"]
    assert table.dimensions == 3 and table.effective_size is not None
    right = table.effective_size
    table.effective_size = right * 3
    open_file(app, old_file(app, tmp_path, forget_units), discard=True)
    [sample] = app.project.samples.values()
    table = sample.neighbourhoods["raster"]
    if mode == "Corrected":
        assert table.effective_size is None
    else:
        np.testing.assert_array_equal(table.effective_size, right * 3)
    assert "units and sizes" in shown(app, "Dense")["outdated"]


def test_an_old_shared_result_gets_one_name_everywhere(tmp_path: Path) -> None:
    app = App(two_places(M=range(8)), two_places(M=range(8), P=range(8)))
    app.project.samples[1].name = "B"
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    for sample in app.project.samples.values():
        table = sample.neighbourhoods["raster"]
        table.set_own("P", table.channels["X"] * 1.5)
    divide(app, "R", data="raster", channels=[{"name": "P"}], intensities="Sum")
    before = [s.labels["R"] for s in app.project.samples.values()]
    region(app, "G", x={"name": "P"}, samples=[1])

    def older(manifest: dict[str, Any]) -> None:
        forget_units(manifest)
        manifest["samples"][1]["neighbourhoods"]["raster"].pop("own", None)

    open_file(app, old_file(app, tmp_path, older), discard=True)
    new = "P (neighbourhoods)"
    for sample in app.project.samples.values():
        assert sample.neighbourhoods["raster"].own == {new}
    assert app.project.models["G"].options["axes"] == [new, "Y"]
    assert not shown(app, "R")["outdated"] and not shown(app, "G")["outdated"]
    app.ok("neighbourhoods.apply_model", model="R")
    for sample, labels in zip(app.project.samples.values(), before, strict=True):
        np.testing.assert_array_equal(sample.labels["R"], labels)


def test_a_stale_page_cannot_remove_anything() -> None:
    app = App(two_places(M=range(8)), two_places(M=range(8)))
    app.project.samples[1].name = "B"
    app.project.models["R"] = Model("R", "k-means", "cells", {}, 2)
    app.project.drawings["D"] = Drawing("spots", [[[1.0, 2.0]]])
    seen = app.project.revision
    assert app.client.patch("/api/samples/0", json={"group": 2}).json()["revision"] == seen + 1
    before = app.client.get("/api/project").json()
    for method, url, body in [
        ("DELETE", "/api/models/R", None),
        ("DELETE", "/api/drawings/D", None),
        ("DELETE", "/api/drawings/Gone", None),
        ("DELETE", "/api/samples/1", None),
        ("DELETE", "/api/samples/9", None),
        ("DELETE", "/api/samples/0/surfaces/Edge", None),
        ("POST", "/api/samples/order", [1, 0]),
    ]:
        refused = app.client.request(method, f"{url}?revision={seen}", json=body)
        assert refused.status_code == 409 and refused.json()["stale"] is True, url
    assert app.client.get("/api/project").json() == before
    now = seen + 1
    for url in ("models/R", "drawings/D", "samples/1"):
        done = app.client.delete(f"/api/{url}?revision={now}")
        assert done.status_code == 200, done.text
        now = done.json()["revision"]
    assert not app.project.models and not app.project.drawings and list(app.project.samples) == [0]


def test_different_rows_are_never_one_cell(tmp_path: Path) -> None:
    file = tmp_path / "t.csv"
    app = App(cells(X=[0, 10], Y=[0, 10], M=[np.nan, 3]))
    file.write_text("X,Y,Z,M\n0,0,0,1\n0,0,0,2\n")
    notes = app.ok("manage.add_type", file=str(file), name="New")["notes"]
    sample = app.project.samples[0]
    assert "Marked 1 existing cells and added 1 new ones" in notes[0]
    assert "a guess" in " ".join(notes)
    assert len(sample) == 3 and sample.gates[("New",)].tolist() == [True, False, True]
    assert sample.channels["M"][2] in (1, 2)

    # Two cells that the file cannot tell apart, listed once and then twice.
    app = App(cells(X=[5, 5], M=[1, 2]))
    file.write_text("X,Y,Z\n5,0,0\n")
    notes = app.ok("manage.add_type", file=str(file), name="One")["notes"]
    assert "Marked 1 existing" in notes[0] and "a guess" in " ".join(notes)
    file.write_text("X,Y,Z\n5,0,0\n5,0,0\n")
    notes = app.ok("manage.add_type", file=str(file), name="Two")["notes"]
    assert "Marked 2 existing cells and added 0 new ones" in notes[0] and len(notes) == 1
