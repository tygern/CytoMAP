"""Workspaces from earlier versions open with their cells, and without their regions."""

from pathlib import Path
from typing import Any

import numpy as np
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
    two_places,
)

from cytomap.io.upgrade import RULES

GROUP = {"name": "First", "regions": "1", "colour": "#ff0000"}


def made() -> App:
    x = [0, 9, 9, 0, 50, 59, 59, 50]
    app = App(cells(X=x, Y=[0, 0, 9, 9] * 2, M=range(1, 9), gates={"T": [1] * 5 + [0] * 3}))
    app.client.patch("/api/samples/0", json={"microns": 2, "group": 3})
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    divide(app, "R", data="cells", channels=[{"name": "M"}])
    region(app, "Drawn")
    app.ok("neighbourhoods.cell_types_from_clusters", model="R", samples=None, groups=[GROUP])
    app.ok("spatial.surface", name="Edge")
    return app


@pytest.mark.parametrize("rules", [None, 2, 3, 4, RULES - 1])
def test_cells_are_kept_and_regions_are_listed(tmp_path: Path, rules: int | None) -> None:
    app = made()
    [before] = app.project.samples.values()
    path = old_file(app, tmp_path, rules=rules)
    held = path.read_bytes()
    app = App()
    warnings = open_file(app, path).json()["warnings"]
    note = warnings[0]
    assert note.startswith("old.cytomap was saved by an earlier version")
    for left_out in ("raster scanned neighbourhoods of", "radius 20", "R, Drawn"):
        assert left_out in note
    [after] = app.project.samples.values()
    assert not app.project.models and not after.labels and not after.neighbourhoods
    assert (after.microns, after.group, after.id) == (2, 3, before.id)
    assert after.surfaces.keys() == before.surfaces.keys() == {"Edge"}
    assert after.channels.keys() == before.channels.keys()
    assert after.gates.keys() == before.gates.keys() and len(after.gates) > 1
    for name, values in before.channels.items():
        np.testing.assert_array_equal(after.channels[name], values)
    for gate, members in before.gates.items():
        np.testing.assert_array_equal(after.gates[gate], members)
    # It is a new workspace, so saving cannot replace the old file by accident.
    project = app.project
    assert project.path is None and project.unsaved and project.suggested == path
    assert path.read_bytes() == held
    refused = app.client.post("/api/project/save", json={"path": str(path)})
    assert refused.status_code != 200 and path.read_bytes() == held

    save(app, tmp_path, "again")
    assert project.path and project.suggested is None and not project.unsaved
    app = App()
    again = open_file(app, tmp_path / "again.cytomap").json()["warnings"]
    assert "earlier version" not in " ".join(again)
    assert app.project.path == tmp_path / "again.cytomap" and app.project.suggested is None


def test_nothing_of_the_regions_is_read(tmp_path: Path) -> None:
    def damage(manifest: dict[str, Any]) -> None:
        [sample] = manifest["samples"]
        sample["neighbourhoods"]["raster"]["dimensions"] = "unknown"
        manifest["models"][0]["options"] = {"something": "else"}

    app = App()
    assert open_file(app, old_file(made(), tmp_path, damage)).status_code == 200
    assert len(app.project.samples) == 1


def test_adding_an_older_file_follows_the_same_rule(tmp_path: Path) -> None:
    path = {"path": str(old_file(made(), tmp_path, rules=RULES - 1))}
    app = App(two_places())
    refused = app.client.post("/api/models/import", json=path)
    assert refused.status_code == 422 and "earlier version" in refused.json()["detail"]
    added = app.client.post("/api/project/add", json=path)
    assert added.status_code == 200 and "were left out" in added.json()["warnings"][0]
    assert not app.project.models and not any(s.labels for s in app.project.samples.values())
    assert app.project.suggested is None


def test_infinite_values_become_blank(tmp_path: Path) -> None:
    app = App(two_places(Q=[2, 2, np.inf, 2, 4, 4, 4, 4], gates={"T": [1] * 8}))
    notes = open_file(app, old_file(app, tmp_path), discard=True).json()["warnings"]
    assert "infinite values of Q" in " ".join(notes) and "made from equations" in " ".join(notes)
    [sample] = app.project.samples.values()
    assert np.isnan(sample.channels["Q"][2])
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    divide(app, "R", data="raster", cell_types=[T])


@pytest.mark.parametrize("rules", [3, RULES - 1])
def test_reductions_of_one_file_are_not_taken_for_those_of_another(
    tmp_path: Path, rules: int
) -> None:
    values = {"X": range(16), "M": [1, 9] * 8, "N": [4, 4, 6, 6] * 4}
    app = App(cells("A", **values), cells("B", **values))
    channels = [{"name": "M"}, {"name": "N"}]
    app.ok("embeddings.reduce", data="cells", channels=channels, method="Principal components")

    def forget(manifest: dict[str, Any]) -> None:
        for sample in manifest["samples"]:
            sample["runs"] = {name: "?" for name in sample.pop("runs")}

    path = old_file(app, tmp_path, forget, rules=rules)
    app = App()
    notes = " ".join(open_file(app, path).json()["warnings"])
    assert "does not say whether Principal components 1, Principal components 2" in notes
    on_it = {"data": "cells", "channels": [{"name": "Principal components 1"}]}
    divide(app, "R", **on_it, intensities="Sum")
    [first, _] = app.project.samples
    app.client.post("/api/project/add", json={"path": str(path)})
    other = list(app.project.samples)[-1]
    done = app.run("neighbourhoods.apply_model", model="R", samples=[first, other])
    assert done["status"] == "failed" and "separate runs" in done["message"]


def test_a_run_that_was_kept_is_still_known(tmp_path: Path) -> None:
    values = {"X": range(16), "M": [1, 9] * 8, "N": [4, 4, 6, 6] * 4}
    app = App(cells("A", **values), cells("B", **values))
    channels = [{"name": "M"}, {"name": "N"}]
    for number in (0, 1):
        app.ok("embeddings.reduce", data="cells", channels=channels, samples=[number],
               method="Principal components")  # fmt: skip
    path = old_file(app, tmp_path, rules=RULES - 1)
    app = App()
    assert "does not say whether" not in " ".join(open_file(app, path).json()["warnings"])
    done = app.run("manage.equation", name="Q", equation="[Principal components 1]")
    assert done["status"] == "failed" and "separate runs" in done["message"]
