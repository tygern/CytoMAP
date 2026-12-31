"""Saving, opening and combining workspaces: nothing may be lost, mixed up or replaced unasked."""

import json
import os
import stat
import threading
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers import App, cells, client_for, four_cells, open_file, region, repack, save

from cytomap.analyses import manage
from cytomap.core.model import Model
from cytomap.core.neighbourhoods import cell_centred, effective_size
from cytomap.core.progress import silent
from cytomap.core.sample import Drawing, GateShape, Sample, Surface
from cytomap.io import workspace
from cytomap.project import Project


def example() -> Sample:
    return Sample(
        name="Tissue é/1",
        channels={a: np.array([1.0, np.nan]) for a in "XYZ"} | {"c0": np.array([0.1, 2])},
        gates={("T",): np.array([True, False]), ("T", "Ki67+"): np.array([False, False])},
        group=2,
        annotation=1.5,
    )


def test_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "a.cytomap"
    workspace.save(
        path, [example(), Sample(name="Empty", channels={a: np.array([]) for a in "XYZ"})]
    )
    loaded, empty = workspace.load(path).samples
    original = example()
    assert (loaded.name, loaded.group, loaded.annotation) == ("Tissue é/1", 2, 1.5)
    assert list(loaded.channels) == ["X", "Y", "Z", "c0"]
    for name, values in original.channels.items():
        np.testing.assert_array_equal(loaded.channels[name], values)
    for gate, members in original.gates.items():
        np.testing.assert_array_equal(loaded.gates[gate], members)
    assert empty.n_cells == 0


def test_keeps_analysis_results(tmp_path: Path) -> None:
    sample = Sample(
        name="s",
        channels={axis: np.arange(6.0) for axis in "XYZ"},
        gates={("T",): np.ones(6, dtype=bool)},
        labels={"Regions": np.arange(6, dtype=np.int32)},
        shapes={("T",): GateShape(("X", "Y"), [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)])},
        surfaces={
            "S": Surface(np.eye(3), np.array([[0, 1, 2]], np.int32), 1.5, 2.5, 20.0, source="T")
        },
    )
    hoods = sample.neighbourhoods["cell"] = cell_centred(sample, [], 2, silent)
    effective_size(sample, hoods, silent)
    model = Model("Regions", "k-means", "cell", {"a": [1]}, 2, centres=np.eye(2), names=["x", "y"])
    path = tmp_path / "a.cytomap"
    workspace.save(path, [sample], {"Regions": model})
    contents = workspace.load(path)
    # Saving what was loaded gives the same thing, so nothing was dropped.
    again = tmp_path / "b.cytomap"
    workspace.save(again, contents.samples, contents.models)
    with zipfile.ZipFile(path) as a, zipfile.ZipFile(again) as b:
        assert a.namelist() == b.namelist()
        for name in a.namelist():
            if name.endswith(".parquet"):
                one, two = (pq.read_table(pa.BufferReader(z.read(name))) for z in (a, b))
                assert one.equals(two), name
            else:
                assert a.read(name) == b.read(name), name
    [loaded] = contents.samples
    assert loaded.shapes == sample.shapes and loaded.surfaces["S"].size == 1.5
    np.testing.assert_array_equal(loaded.neighbourhoods["cell"].counts, hoods.counts)
    assert loaded.neighbourhoods["cell"].effective_size is not None
    loaded.labels["Regions"][0] = 5


def test_failed_save_keeps_the_previous_file(tmp_path: Path) -> None:
    path = tmp_path / "a.cytomap"
    workspace.save(path, [example()])
    before = path.read_bytes()
    broken = example()
    broken.channels["bad"] = np.array([1.0])
    with pytest.raises(ValueError):
        workspace.save(path, [broken])
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_rejects_other_files(tmp_path: Path) -> None:
    path = tmp_path / "a.cytomap"
    path.write_text("hello")
    with pytest.raises(ValueError, match="not a CytoMAP workspace"):
        workspace.load(path)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({"format_version": 99}))
    with pytest.raises(ValueError, match="newer version"):
        workspace.load(path)


def test_project_tracks_unsaved_changes(tmp_path: Path) -> None:
    project = Project()
    assert not project.unsaved
    project.add([example(), example()])
    assert [s.name for s in project.samples.values()] == ["Tissue é/1", "Tissue é/1 (2)"]
    assert project.unsaved
    project.save(tmp_path / "a.cytomap")
    assert not project.unsaved
    project.remove(0)
    assert project.unsaved
    project.open(tmp_path / "a.cytomap")
    assert len(project.samples) == 2 and 0 not in project.samples and not project.unsaved


# Saving


posix = pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 0)() == 0, reason="needs file permissions"
)


@posix
def test_saved_files_can_be_shared(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.touch()
    path = tmp_path / "a.cytomap"
    workspace.save(path, [four_cells()])
    assert stat.S_IMODE(path.stat().st_mode) == stat.S_IMODE(plain.stat().st_mode)
    path.chmod(0o664)
    workspace.save(path, [four_cells()])
    assert stat.S_IMODE(path.stat().st_mode) == 0o664


@posix
def test_saving_through_a_link_keeps_the_link(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    link = tmp_path / "a.cytomap"
    link.symlink_to(tmp_path / "real" / "b.cytomap")
    workspace.save(link, [four_cells()])
    assert link.is_symlink() and len(workspace.load(tmp_path / "real" / "b.cytomap").samples) == 1


@posix
def test_save_problems_name_the_right_file(tmp_path: Path) -> None:
    client = client_for(Project([four_cells()]))
    folder = tmp_path / "locked"
    folder.mkdir(mode=0o500)
    for place, reason in ((folder, "not allowed"), (tmp_path / "gone", "gone no longer exists")):
        response = client.post("/api/project/save", json={"folder": str(place), "name": "a"})
        assert response.status_code == 422
        assert reason in response.json()["detail"] and ".tmp" not in response.text


def test_saving_waits_for_a_file_that_windows_has_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, tries = os.replace, []

    def replace(old: Path, new: Path) -> None:
        tries.append(new)
        if len(tries) < 3:
            raise PermissionError(13, "in use", str(old))
        real(old, new)

    (tmp_path / "new").touch()
    monkeypatch.setattr(workspace, "BUSY_FILES", True)
    monkeypatch.setattr(workspace.os, "replace", replace)
    workspace._replace(tmp_path / "new", tmp_path / "old")
    assert len(tries) == 3 and (tmp_path / "old").exists()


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


def test_what_cannot_be_opened_never_replaces_a_good_file(tmp_path: Path) -> None:
    app = App(cells(X=[1, 2]))
    assert save(app, tmp_path, "a").status_code == 200
    good = (tmp_path / "a.cytomap").read_bytes()
    app.project.samples[0].group = "one"  # type: ignore[assignment]
    app.project.unsaved = True
    refused = save(app, tmp_path, "a", overwrite=True)
    assert refused.status_code == 422 and "could not be opened again" in refused.json()["detail"]
    assert (tmp_path / "a.cytomap").read_bytes() == good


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


def test_names_that_windows_keeps_for_itself(tmp_path: Path) -> None:
    for name in ("NUL.test", "com1.a.b", "aux .x", "CONOUT$", "lpt¹"):
        made = manage.free_path(tmp_path, name).name
        base = made.split(".")[0].rstrip().lower()
        assert base not in {"nul", "com1", "aux", "conout$", "lpt¹"}, made
    assert manage.free_path(tmp_path, "Control.a").name == "Control.a.csv"
    assert save(App(cells(X=[1])), tmp_path, "nul.study").status_code == 422


# Damaged files


@pytest.mark.parametrize(
    "manifest",
    [
        [],
        {},
        {"format_version": "one", "samples": []},
        {"format_version": 1, "samples": 3},
        {"format_version": 1, "samples": [{"name": "S"}]},
        {"format_version": 1, "samples": [], "drawings": [1]},
        None,
    ],
)
def test_damaged_workspaces(tmp_path: Path, manifest: object) -> None:
    path = tmp_path / "a.cytomap"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
    with pytest.raises(ValueError, match="is damaged or is not"):
        workspace.load(path)


def test_any_damaged_byte_is_explained(tmp_path: Path) -> None:
    path = tmp_path / "a.cytomap"
    workspace.save(path, [four_cells()])
    whole = path.read_bytes()
    random = np.random.default_rng(0)
    for at in random.integers(0, len(whole), 150):
        broken = bytearray(whole)
        broken[at] ^= int(random.integers(1, 255))
        path.write_bytes(broken)
        try:
            workspace.load(path)
        except ValueError as error:
            assert "a.cytomap" in str(error)


def test_details_from_later_versions_are_ignored(tmp_path: Path) -> None:
    path, newer = tmp_path / "a.cytomap", tmp_path / "b.cytomap"
    model = Model("Regions", "k-means", "cells", {}, 2)
    workspace.save(
        path, [four_cells()], {"Regions": model}, {"D": Drawing("spots", [[[1.0, 2.0]]])}
    )
    with zipfile.ZipFile(path) as old, zipfile.ZipFile(newer, "w") as new:
        for name in old.namelist():
            content = old.read(name)
            if name == "manifest.json":
                manifest = json.loads(content)
                manifest["models"][0]["future"] = manifest["drawings"]["D"]["future"] = 1
                content = json.dumps(manifest).encode()
            new.writestr(name, content)
    assert workspace.load(newer).models["Regions"].n_clusters == 2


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


# Combining


def test_combining_workspaces(tmp_path: Path) -> None:
    path = tmp_path / "a.cytomap"
    model = Model("Regions", "k-means", "cells", {}, 2)
    workspace.save(
        path, [four_cells()], {"Regions": model}, {"D": Drawing("spots", [[[1.0, 2.0]]])}
    )
    client = client_for(Project([four_cells()]))
    for _ in range(2):
        found = client.post("/api/project/add", json={"path": str(path)}).json()
    assert [s["name"] for s in found["samples"]] == ["S", "S (2)", "S (3)"]
    assert [m["name"] for m in found["models"]] == ["Regions", "Regions (2)"]
    assert [s["labels"] for s in found["samples"]] == [["Regions"], ["Regions"], ["Regions (2)"]]
    assert set(found["drawings"]) == {"D", "D (2)"} and found["unsaved"] and not found["path"]
    assert found["warnings"] == ["Regions was added as Regions (2)"]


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


def test_combined_project_keeps_ids_and_names(tmp_path: Path) -> None:
    project = Project([cells(X=[1]), cells(X=[1])])
    project.save(tmp_path / "a.cytomap")
    project.open(tmp_path / "a.cytomap")
    assert list(project.samples) == [2, 3] and not project.unsaved
