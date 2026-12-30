"""Results must never be left over from earlier data, and nothing may be overwritten unasked."""

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cytomap.api.app import create_app
from cytomap.core.neighbourhoods import raster_scan
from cytomap.core.progress import silent
from cytomap.core.sample import Sample
from cytomap.project import Project

T, B = {"path": ["T"]}, {"path": ["B"]}


class App:
    def __init__(self, *samples: Sample) -> None:
        self.project = Project(samples)
        self.client = TestClient(create_app(self.project, "k"), base_url="http://127.0.0.1")
        self.client.get("/launch?key=k", follow_redirects=False)

    def run(self, analysis: str, **options: Any) -> dict[str, Any]:
        options = {"samples": list(self.project.samples)} | options
        if options["samples"] is None:
            del options["samples"]
        started = self.client.post(f"/api/analyses/{analysis}/run", json={"options": options})
        assert started.status_code == 200, started.text
        while (job := self.client.get(f"/api/jobs/{started.json()['id']}").json())[
            "status"
        ] == "running":
            time.sleep(0.01)
        return job

    def ok(self, analysis: str, **options: Any) -> dict[str, Any]:
        job = self.run(analysis, **options)
        assert job["status"] == "done", job["message"]
        return job["result"]


def tissue(name: str = "S", n: int = 2000, share: float = 0.5, depth: float = 0) -> Sample:
    random = np.random.default_rng(len(name) + n)
    t = random.random(n) < share
    channels = {
        "X": random.uniform(0, 400, n),
        "Y": random.uniform(0, 400, n),
        "Z": random.uniform(0, depth, n),
        "CD3": np.where(t, 10, 1) + random.random(n),
    }
    return Sample(name=name, channels=channels, gates={("T",): t, ("B",): ~t})


def test_remade_cell_types_are_counted_again() -> None:
    app = App(tissue())
    s = app.project.samples[0]
    app.ok("neighbourhoods.neighbourhoods", radius=40)
    low = {"channel": "X", "groups": [{"name": "Zone", "values": "0 to 100"}]}
    app.ok("neighbourhoods.cell_types_from_values", **low)
    zone = {"cell_types": [{"path": ["Zone"]}], "number": "Choose myself", "n_clusters": 2}
    app.ok("neighbourhoods.cluster", name="One", **zone)
    high = {"channel": "X", "groups": [{"name": "Zone", "values": "250 to 400"}]}
    refused = app.run("neighbourhoods.cell_types_from_values", **high)
    assert refused["status"] == "failed" and "already has" in refused["message"]
    assert s.channels["X"][s.gates[("Zone",)]].max() <= 100
    app.ok("neighbourhoods.cell_types_from_values", **high, replace=True)
    app.ok("neighbourhoods.cluster", name="Two", **zone)
    np.testing.assert_array_equal(
        s.neighbourhoods["raster"].gates[("Zone",)], raster_scan(s, 40, silent).gates[("Zone",)]
    )


def test_surfaces_do_not_overwrite_cell_types_or_share_distances() -> None:
    app = App(tissue())
    s = app.project.samples[0]
    app.ok("spatial.surface", name="T", radius=50)
    before = s.gates[("T",)].copy()
    assert app.run("spatial.inside_surface", surface="T", name="T")["status"] == "failed"
    np.testing.assert_array_equal(before, s.gates[("T",)])
    app.ok("spatial.distances", cell_types=[T], surfaces=["T"])
    assert (s.channels["Distance to T"] > 0).all()
    assert np.median(s.channels["Distance to T (surface)"]) > np.median(s.channels["Distance to T"])


def test_other_distances_are_kept_when_regions_are_missing() -> None:
    app = App(tissue("A"), tissue("BB"))
    app.ok("neighbourhoods.neighbourhoods", samples=[0], radius=40)
    how = {"number": "Choose myself", "n_clusters": 2, "cell_types": [T]}
    app.ok("neighbourhoods.cluster", samples=[0], name="R", **how)
    result = app.ok("spatial.distances", cell_types=[T], regions_from="R")
    assert "Distance to T" in app.project.samples[1].channels
    assert "BB has not been divided" in result["notes"][0]


def test_random_cells_are_blank_elsewhere_and_clear_neighbourhoods() -> None:
    app = App(tissue())
    s = app.project.samples[0]
    app.ok("spatial.distances", cell_types=[T])
    app.ok("neighbourhoods.neighbourhoods", radius=40)
    result = app.ok("spatial.random_cells", name="Made", number=500)
    assert "cleared" in result["notes"][0] and not s.neighbourhoods
    assert np.isnan(s.channels["Distance to T"][s.gates[("Made",)]]).all()


def test_mixed_samples_do_not_look_like_attraction() -> None:
    app = App(tissue("A", 3000, 0.9), tissue("BB", 3000, 0.1))
    pooled = {"handling": "All samples together", "cell_types": [T, B]}
    for row in app.ok("spatial.nearest_neighbours", **pooled)["tables"][0]["rows"]:
        assert np.abs(row[1:]).max() < 0.06


def test_rare_cells_are_not_biased_against_each_other() -> None:
    found = []
    for seed in range(150):
        random = np.random.default_rng(seed)
        few = np.arange(200) < 5
        channels = {a: random.uniform(0, 100, 200) for a in "XY"} | {"Z": np.zeros(200)}
        app = App(Sample(name="S", channels=channels, gates={("T",): few, ("B",): ~few}))
        result = app.ok("spatial.nearest_neighbours", cell_types=[T, B])
        assert "fewer than 20 T" in result["notes"][0]
        found.append(result["tables"][0]["rows"][0][1])
    assert np.mean(found) == pytest.approx(0, abs=0.2)


@pytest.mark.parametrize("n", [10, 200])
def test_dispersion_is_one_for_random_cells(n: int) -> None:
    scores = []
    for seed in range(40):
        random = np.random.default_rng(seed)
        channels = {a: random.uniform(0, 1000, 3000) for a in "XY"} | {"Z": np.zeros(3000)}
        gate = {("T",): np.arange(3000) < n}
        app = App(Sample(name="S", channels=channels, gates=gate))
        scores.append(app.ok("spatial.dispersion", cell_types=[T])["tables"][0]["rows"][0][4])
    assert np.mean(scores) == pytest.approx(1, abs=0.06)


def test_ripley_compares_with_the_tissue_itself() -> None:
    # Cells fill only a ring, so even random ones look clustered next to an even spread.
    random = np.random.default_rng(0)
    xy = random.uniform(-500, 500, (20_000, 2))
    away = np.linalg.norm(xy, axis=1)
    xy = xy[(away > 350) & (away < 500)]
    n = len(xy)
    channels = {"X": xy[:, 0], "Y": xy[:, 1], "Z": np.zeros(n)}
    app = App(Sample(name="S", channels=channels, gates={("T",): random.random(n) < 0.2}))
    rows = app.ok("spatial.ripley", cell_types=[T], stop=200, steps=8)["tables"][0]["rows"]
    assert rows[-1][5] > 1.05 * rows[-1][3]
    assert all(low * 0.93 < value < high * 1.07 for *_, value, low, high in rows[2:])


def test_samples_get_the_same_shape_of_neighbourhood() -> None:
    app = App(tissue("A", depth=29.5), tissue("BB", depth=31))
    result = app.ok("neighbourhoods.neighbourhoods", radius=30)
    shapes = {s.neighbourhoods["raster"].dimensions for s in app.project.samples.values()}
    assert shapes == {2} and "columns" in result["notes"][0]


def test_replaced_regions_leave_nothing_behind_in_other_samples() -> None:
    app = App(tissue("A"), tissue("BB"))
    app.ok("neighbourhoods.neighbourhoods", radius=40)
    how = {"number": "Choose myself", "cell_types": [T], "data": "raster"}
    app.ok("neighbourhoods.cluster", samples=[0], name="Small", n_clusters=2, **how)
    app.ok("neighbourhoods.cluster", samples=[1], name="Named", n_clusters=6, **how)
    group = [{"name": "All", "regions": "1, 2", "colour": "#ff0000"}]
    options = {"model": "Small", "name": "Named", "groups": group, "replace": True}
    app.ok("neighbourhoods.annotate", samples=None, **options)
    assert "Named" not in app.project.samples[1].neighbourhoods["raster"].labels


def test_region_names_cannot_hide_a_channel() -> None:
    app = App(tissue())
    app.ok("neighbourhoods.neighbourhoods", radius=40)
    job = app.run("neighbourhoods.cluster", name="CD3", cell_types=[T])
    assert job["status"] == "failed" and "channel called CD3" in job["message"]


def test_regions_can_be_numbered_by_an_equation() -> None:
    app = App(tissue())
    app.ok("neighbourhoods.neighbourhoods", radius=40)
    how = {"number": "Choose myself", "n_clusters": 3, "cell_types": [T, B]}
    how |= {"order_by": "An equation", "order_equation": "0 - [T] / ([B] + 1)"}
    app.ok("neighbourhoods.cluster", name="R", **how)
    hoods = app.project.samples[0].neighbourhoods["raster"]
    score = hoods.gates[("T",)] / (hoods.gates[("B",)] + 1)
    means = [score[hoods.labels["R"] == i].mean() for i in (1, 2, 3)]
    assert means == sorted(means, reverse=True)


def test_surfaces_can_be_drawn_on_other_channels() -> None:
    app = App(tissue())
    s = app.project.samples[0]
    app.ok("spatial.surface", name="Plot", x="X", y="CD3", radius=20)
    assert s.surfaces["Plot"].axes == ("X", "CD3")
    app.ok("spatial.inside_surface", surface="Plot", name="In")
    assert s.gates[("In",)].all()


def test_exporting_an_unknown_region_is_refused(tmp_path: Path) -> None:
    app = App(tissue())
    app.ok("neighbourhoods.neighbourhoods", radius=40)
    how = {"number": "Choose myself", "n_clusters": 2, "cell_types": [T], "data": "raster"}
    app.ok("neighbourhoods.cluster", name="R", **how)
    wanted = {"channels": [{"name": "CD3"}], "data": "raster", "model": "R", "regions": "7"}
    job = app.run("manage.export", folder=str(tmp_path), **wanted)
    assert job["status"] == "failed" and "no region 7" in job["message"]


def test_a_gate_on_neighbourhoods_keeps_to_the_cell_types_shown() -> None:
    app = App(tissue(share=0.02))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    corners = [[-50, -50], [450, -50], [450, 450], [-50, 450]]
    gate = {"x": {"name": "X"}, "y": {"name": "Y"}, "vertices": corners, "data": "raster"}
    gate |= {"parents": [["T"]]}
    count = app.client.post("/api/samples/0/gate-preview", json=gate).json()
    made = app.client.post("/api/gates", json=gate | {"samples": [0], "name": "Drawn"})
    assert made.status_code == 200, made.text
    hoods = app.project.samples[0].neighbourhoods["raster"]
    np.testing.assert_array_equal(hoods.labels["Drawn"] == 1, hoods.gates[("T",)] > 0)
    assert 0 < count["inside"] == hoods.labels["Drawn"].sum() < len(hoods)
