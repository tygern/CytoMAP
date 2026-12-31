"""A new name for a cell type or channel, in some samples or in all of them."""

from pathlib import Path

import numpy as np
import pytest
from helpers import (
    ON_M,
    App,
    T,
    cells,
    current,
    divide,
    equation,
    one_marker,
    points,
    refused,
    refused_on,
    rename,
    reopened,
    save,
    scan,
    shown,
    summed,
    two_markers,
    two_places,
)

from cytomap.core.editing import inside_shape, rename_channel, set_gate
from cytomap.core.model import Model
from cytomap.core.sample import GateShape


def test_renaming_a_channel_keeps_its_gates_working() -> None:
    s = one_marker()
    shape = GateShape(("CD3", "Y"), [(0, 0), (500, 0), (500, 100), (0, 100)])
    set_gate(s, ("Low",), inside_shape(s, shape), shape)
    rename_channel(s, "CD3", "CD3e")
    assert np.array_equal(inside_shape(s, s.shapes[("Low",)]), s.gates[("Low",)])


def test_an_own_channel_of_neighbourhoods_keeps_its_meaning_when_renamed() -> None:
    app = App(cells(X=[0, 1], M=[1, 3]))
    app.ok("neighbourhoods.neighbourhoods", radius=50)
    app.ok("manage.equation", data="raster", name="Q", equation="[M (average)] + 1")
    rename = {"samples": [0], "data": "raster", "name": "Q", "new_name": "P"}
    assert app.client.post("/api/channels", json=rename).status_code == 200
    assert set(points(app, "P", data="raster")[0]) == {3}
    rename = {"samples": [0], "data": "raster", "name": "M", "new_name": "N"}
    assert app.client.post("/api/channels", json=rename).status_code == 422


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


# Regions that use the name


def test_renaming_a_cell_type_in_one_sample_leaves_saved_regions_alone() -> None:
    app = App(
        cells("A", X=[0, 1], gates={"T": [1, 1]}),
        cells("B", X=[0, 1], gates={"T": [1, 0], "B": [0, 1]}),
    )
    app.project.models["R"] = Model("R", "k-means", "cells", {"cell_types": [T]}, 2)
    rename = {"samples": [0], "path": ["T"], "name": "B"}
    assert app.client.post("/api/gates/rename", json=rename).status_code == 409
    assert app.project.models["R"].options["cell_types"] == [T]
    # B already means something else here.
    rename = {"samples": [1], "path": ["T"], "name": "B"}
    assert app.client.post("/api/gates/rename", json=rename).status_code == 422

    rename = {"samples": [0, 1], "path": ["T"], "name": "New"}
    assert app.client.post("/api/gates/rename", json=rename).json()["warnings"] == []
    assert app.project.models["R"].options["cell_types"] == [{"path": ["New"]}]


def test_a_new_name_in_only_some_samples_asks_first(tmp_path: Path) -> None:
    x, m = [0, 1, 2, 3, 50, 51, 52, 53], [1] * 4 + [7] * 4
    app = App(*(cells(n, X=x, M=m, N=m, gates={"All": [1] * 8}) for n in "AB"))
    for sample in app.project.samples.values():
        sample.gates["All", "T"] = np.arange(8) < 4
    divide(app, "R", **ON_M, cell_types=[{"path": ["All", "T"]}], n_clusters=1)
    divide(app, "Sub", **summed("N"), within_model="R", n_clusters=1)
    divide(app, "Other", **summed("N"))
    asked = rename(app, [0], "All", "Every")
    assert asked.status_code == 409 and asked.json()["can_replace"]
    assert asked.json()["detail"].endswith(": R")
    assert ("All", "T") in app.project.samples[0].gates and current(app) == {"R", "Sub", "Other"}

    assert rename(app, [0], "All", "Every", agreed=True).status_code == 200
    app = reopened(app, tmp_path)
    assert current(app) == {"Other"}
    models = app.project.models
    assert models["R"].outdated == "it uses All/T, which was renamed Every/T in A"
    assert models["Sub"].outdated == "it came from R, which is out of date"
    # There is nothing more to lose.
    assert rename(app, list(app.project.samples)[1:], "All", "Whole").status_code == 200


@pytest.mark.parametrize("kind", ["gate", "channel", "own"])
def test_a_new_name_like_the_others_leaves_their_regions_alone(kind: str) -> None:
    app = App(*(cells(n, X=range(8), M=[1, 9] * 4, gates={"T": [1] * 8}) for n in "AB"))
    scan(app)
    for number, name in enumerate(("Old", "New")):
        if kind == "own":
            equation(app, name, "[M (average)]", data="cell", samples=[number])
        else:
            old = "T" if kind == "gate" else "M"
            assert rename(app, [number], old, name, kind).status_code == 200
        on_it = {"data": "cell" if kind == "own" else "cells", "samples": [number]}
        if kind == "gate":
            divide(app, f"On {name}", **on_it, cell_types=[{"path": [name]}],
                   channels=[{"name": "M"}])  # fmt: skip
        else:
            divide(app, f"On {name}", **on_it, channels=[{"name": name}])
    assert rename(app, [0], "Old", "New", kind).status_code == 409
    assert rename(app, [0], "Old", "New", kind, agreed=True).status_code == 200
    assert current(app) == {"On New"} and not refused_on(app, "On New", 0)


def test_centres_can_have_another_name_in_each_sample(tmp_path: Path) -> None:
    gates = {"Anchor": [1, 0] * 4}
    app = App(*(cells(n, X=range(8), M=range(8), gates=gates) for n in "AB"))
    scan(app, centres=[{"path": ["Anchor"]}])
    divide(app, "D", **(summed("M") | {"data": "cell"}))
    assert rename(app, [0], "Anchor", "Start").status_code == 200
    app = reopened(app, tmp_path)
    assert current(app) == {"D"} and not refused(app, "D")


def test_names_can_be_exchanged(tmp_path: Path) -> None:
    app = App(two_markers("A"), two_markers("B"))
    both = [{"name": "M"}, {"name": "N"}]
    divide(app, "R", data="cells", channels=both, order_equation="[M] - 2 * [N]",
           order_by="An equation", intensities="Sum")  # fmt: skip
    before = app.project.samples[0].labels["R"]
    for old, new in [("M", "Temp"), ("N", "M"), ("Temp", "N")]:
        assert rename(app, [0, 1], old, new, "channel").status_code == 200
        assert current(app) == {"R"} and not refused(app, "R")
        for sample in app.project.samples.values():
            np.testing.assert_array_equal(sample.labels["R"], before)
    options = app.project.models["R"].options
    assert [c["name"] for c in options["channels"]] == ["N", "M"]
    assert options["order_equation"] == "[N] - 2 * [M]"
    equation(app, "N", "10 - [N]", samples=[1])
    assert not current(reopened(app, tmp_path))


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
