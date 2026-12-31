"""A page must not act on something that has changed since it was shown."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from helpers import App, cells, save, two_places

from cytomap.core.model import Model
from cytomap.core.sample import Drawing, Sample
from cytomap.io import workspace
from cytomap.project import Project

M = [{"kind": "channel", "name": "M"}]


def tissue(name: str = "A") -> Sample:
    """Ten cells, of which the first three are Low."""
    channels = {axis: np.arange(10.0) for axis in "XYZ"} | {"M": np.arange(10.0)}
    low = np.arange(10) < 3
    labels = {"Classes": np.where(low, 1, 2).astype(np.int32)}
    return Sample(name=name, channels=channels, gates={("Low",): low}, labels=labels)


@pytest.fixture
def app() -> App:
    app = App(tissue(), tissue("B"))
    app.project.models["Classes"] = Model("Classes", "Test", "cells", {}, 2, names=["Low", "High"])
    return app


def state(app: App) -> dict[str, Any]:
    return app.client.get("/api/project").json()


def refused(response: Any) -> None:
    assert response.status_code == 409, response.text
    assert response.json()["stale"]


def unseen(app: App) -> int:
    """An analysis changes something. Returns the revision before, which is still on screen."""
    seen = state(app)["revision"]
    app.ok("manage.move", samples=[1], x=5)
    return seen


REGION = {"model": "Classes", "regions": [1]}


GATE = {"x": M[0], "y": M[0], "vertices": [[0, 0], [1, 0], [1, 1]]}


@pytest.mark.parametrize(
    ("url", "body"),
    [
        ("/api/samples/0/points", {"columns": M, "region": REGION}),
        ("/api/samples/0/gate-preview", GATE),
        ("/api/analyses/manage.remove_unclassified/run", {"options": {"samples": [0]}}),
    ],
)
def test_only_the_revision_on_screen_is_used(app: App, url: str, body: dict[str, Any]) -> None:
    seen = unseen(app)
    before = app.project.revision
    refused(app.client.post(url, json=body | {"revision": seen}))
    assert (app.project.revision, app.project.samples[0].n_cells) == (before, 10)
    current = app.client.post(url, json=body | {"revision": before})
    assert "stale" not in current.text and current.status_code != 409


def test_a_refused_analysis_leaves_the_way_clear(app: App) -> None:
    seen = unseen(app)
    url, options = "/api/analyses/manage.move/run", {"samples": [0], "x": 5}
    refused(app.client.post(url, json={"options": options, "revision": seen}))
    assert app.project.samples[0].channels["X"][0] == 0
    app.ok("manage.move", **options)
    assert app.project.samples[0].channels["X"][0] == 5


def test_only_the_changes_that_were_seen_are_discarded(app: App, tmp_path: Path) -> None:
    other = Project([tissue("Other")])
    other.save(tmp_path / "other.cytomap")
    body = {"path": str(tmp_path / "other.cytomap")}
    seen = unseen(app)
    refused(app.client.post("/api/project/open", json=body | {"discard": True, "revision": seen}))
    refused(app.client.post("/api/project/open", json=body))
    assert app.project.samples[1].channels["X"][0] == 5
    now = {"discard": True, "revision": app.project.revision}
    assert app.client.post("/api/project/open", json=body | now).status_code == 200
    assert [s.name for s in app.project.samples.values()] == ["Other"]


@pytest.mark.parametrize("url", ["/api/project/add", "/api/models/import"])
def test_additions_go_to_the_workspace_on_screen(app: App, tmp_path: Path, url: str) -> None:
    Project([tissue("Other")]).save(tmp_path / "other.cytomap")
    seen = unseen(app)
    body = {"path": str(tmp_path / "other.cytomap")}
    refused(app.client.post(url, json=body | {"revision": seen}))
    assert len(app.project.samples) == 2
    assert app.client.post(url, json=body | {"revision": app.project.revision}).status_code == 200


def test_only_what_was_on_screen_is_saved(app: App, tmp_path: Path) -> None:
    seen = unseen(app)
    body = {"folder": str(tmp_path), "name": "new"}
    refused(app.client.post("/api/project/save", json=body | {"revision": seen}))
    assert not list(tmp_path.iterdir())
    now = body | {"revision": app.project.revision}
    assert app.client.post("/api/project/save", json=now).status_code == 200


def test_another_workspace_is_a_new_instance(app: App, tmp_path: Path) -> None:
    Project([tissue("Other")]).save(tmp_path / "other.cytomap")
    body = {"path": str(tmp_path / "other.cytomap"), "discard": True}
    first = state(app)["instance"]
    app.ok("manage.move", samples=[0], x=5)
    app.client.post("/api/project/add", json=body)
    assert state(app)["instance"] == first
    assert app.client.post("/api/project/open", json=body).json()["instance"] != first


def test_notes_about_files_last_until_they_are_dismissed(app: App, tmp_path: Path) -> None:
    def texts(project: dict[str, Any]) -> list[str]:
        return [note["text"] for note in project["notes"]]

    app.project.keep(["Same", "Same"])
    # A model of the same name is added under another, which is worth a note.
    other = Project([tissue("Other")])
    other.save(tmp_path / "other.cytomap")
    other.models["Classes"] = Model("Classes", "Test", "cells", {}, 2, names=["Low", "High"])
    other.save(tmp_path / "same.cytomap")
    added = app.client.post("/api/project/add", json={"path": str(tmp_path / "same.cytomap")})
    [news] = added.json()["warnings"]
    changed = app.client.patch("/api/samples/0", json={"group": 5}).json()
    assert (changed["warnings"], texts(changed)) == ([], ["Same", "Same", news])
    # Only those that were seen are dismissed, though another says the same.
    seen = {"ids": [state(app)["notes"][0]["id"]]}
    left = app.client.post("/api/project/notes/dismiss", json=seen).json()
    assert texts(left) == texts(state(app)) == ["Same", news]
    body = {"path": str(tmp_path / "other.cytomap"), "discard": True}
    assert app.client.post("/api/project/open", json=body).json()["notes"] == []


def test_import_notes_name_the_sample_as_it_is_here(app: App, tmp_path: Path) -> None:
    folder = tmp_path / "G"
    folder.mkdir()
    (folder / "G_All.csv").write_text("X,Y,CD3,Note\n10,10,1,a\n10,10,9,b\n20,20,5,c\n")
    (folder / "G_Positive.csv").write_text("X,Y,CD8\n10,10,8\n20,20,4\n")
    found = app.client.post("/api/import/csv/inspect", json={"path": str(folder)}).json()
    types = {name: name for name in found["cell_types"]}
    choice = {"path": found["samples"][0]["path"], "name": "A"}
    body = {"path": str(folder), "samples": [choice], "cell_types": types}
    body |= {"channels": {"CD3": "CD3", "CD8": "CD8"}, "positions": found["positions"]}
    added = app.client.post("/api/import/csv", json=body).json()
    # Two folders can be called the same, and so can what is said about their samples.
    again = {**body, "samples": [{**choice, "name": "C"}]}
    more = app.client.post("/api/import/csv", json=again).json()["notes"]
    assert any(note["text"].startswith("C: some cells in the same place") for note in more)
    texts = [note["text"] for note in added["notes"]]
    assert any(text.startswith("A (2): some cells in the same place") for text in texts)
    assert any(text.startswith("A (2): G/G_All.csv: ignored 'Note'") for text in texts)


def test_results_say_which_file_they_were_made_from(app: App, tmp_path: Path) -> None:
    app.project.save(tmp_path / "Control.cytomap")
    app.client.patch("/api/samples/0", json={"microns": 2})
    app.ok("manage.move", samples=[0], x=5)
    source = app.client.get("/api/jobs/1").json()["source"]
    app.project.save(tmp_path / "Later.cytomap")
    assert Path(source.pop("path")).name == "Control.cytomap"
    assert source == {"unsaved": True}
    assert app.client.get("/api/jobs/1").json()["source"]["path"].endswith("Control.cytomap")


def test_samples_say_which_channels_to_check(app: App) -> None:
    app.project.samples[0].unchecked = {"M"}
    app.project.changed()
    first, second = state(app)["samples"]
    assert (first["unchecked"], second["unchecked"]) == (["M"], [])
    assert first["warnings"] and not second["warnings"]


def halves(app: App, algorithm: str, order: str, samples: list[int] | None = None) -> None:
    options = {"channels": [{"name": "M"}], "algorithm": algorithm, "name": "Halves"}
    options |= {"order_by": "An equation", "order_equation": order, "data": "cells"}
    options |= {"number": "Choose myself", "n_clusters": 2, "reach": 0.3, "min_points": 2}
    app.ok("neighbourhoods.cluster", **options, replace=True, samples=samples or [0, 1])


def version(app: App, name: str = "Halves") -> str:
    return next(model["version"] for model in state(app)["models"] if model["name"] == name)


@pytest.fixture
def split() -> App:
    """Each sample has ten cells, in two groups that are far apart."""
    samples = [tissue(), tissue("B")]
    for sample in samples:
        sample.channels["M"] = np.where(np.arange(10) < 3, 0.0, 50.0) + np.arange(10)
        sample.gates[("High",)] = ~sample.gates[("Low",)]
    return App(*samples)


@pytest.mark.parametrize("algorithm", ["k-means", "Gaussian mixture", "DBSCAN"])
def test_region_numbers_that_mean_other_cells_have_another_version(
    split: App, algorithm: str
) -> None:
    halves(split, algorithm, "[M]")
    seen = version(split)
    halves(split, algorithm, "0 - [M]")
    assert version(split) != (again := seen)
    groups = [{"name": f"Region {i}", "regions": str(3 - i), "colour": "#000000"} for i in (1, 2)]
    seen = version(split)
    swap = {"model": "Halves", "name": "Halves", "replace": True, "samples": None}
    split.ok("neighbourhoods.annotate", **swap, groups=groups)
    assert version(split) not in {seen, ""}
    assert algorithm == "DBSCAN" or version(split) == again  # Back as they were.
    seen = version(split)
    halves(split, algorithm, "0 - [M]", [1])
    assert version(split) != seen


@pytest.mark.parametrize("algorithm", ["k-means", "DBSCAN"])
def test_region_numbers_that_mean_the_same_keep_their_version(
    split: App, algorithm: str, tmp_path: Path
) -> None:
    halves(split, algorithm, "[M]", [0])
    seen = version(split)

    def same() -> None:
        assert version(split) == seen

    names = [{"name": n, "regions": str(i), "colour": "#123456"} for i, n in enumerate("PQ", 1)]
    rename = {"model": "Halves", "name": "Halves", "replace": True, "samples": None}
    split.ok("neighbourhoods.annotate", **rename, groups=names)
    same()
    halves(split, algorithm, "[M]", [0])  # The same regions, found again.
    same()
    if algorithm == "k-means":
        split.ok("neighbourhoods.apply_model", samples=[1], model="Halves")
        same()
    split.ok("manage.new_sample", samples=[0], cell_types=[{"path": ["Low"]}], name="Part")
    same()
    split.ok("manage.merge_samples", samples=[0, 1])
    same()
    split.project.save(tmp_path / "kept.cytomap")
    more = tmp_path / "more.csv"
    more.write_text("X,Y,Z,M\n30,30,30,1\n")
    split.ok("manage.add_type", samples=[0], file=str(more), name="Added")
    assert split.project.samples[0].n_cells == 11
    same()
    split.client.delete("/api/samples/0")
    same()
    opened = {"path": str(tmp_path / "kept.cytomap"), "discard": True}
    split.client.post("/api/project/open", json=opened)
    if algorithm == "k-means":
        same()
    seen = version(split)
    split.client.get("/api/project")
    same()


def test_raster_regions_keep_their_version_when_used_again(split: App) -> None:
    scan = {"radius": 2}
    split.ok("neighbourhoods.neighbourhoods", **scan)
    options = {"channels": [{"name": "M"}], "algorithm": "k-means", "name": "R", "data": "raster"}
    split.ok("neighbourhoods.cluster", **options, number="Choose myself", n_clusters=2)
    seen = version(split, "R")
    split.ok("neighbourhoods.neighbourhoods", **scan)
    split.ok("neighbourhoods.apply_model", model="R")
    assert version(split, "R") == seen


# Changes to what was not on screen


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
