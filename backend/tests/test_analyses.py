"""Run every analysis the way the interface does, and check the answers that can be known."""

import csv
import io
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cytomap.analyses.base import REGISTRY
from cytomap.analyses.extensions import load_extensions
from cytomap.api.app import create_app
from cytomap.core.sample import Sample
from cytomap.project import Project


def tissue(name: str, group: int, seed: int) -> Sample:
    """T cells fill the left half and B cells the right, with a few of each elsewhere."""
    random = np.random.default_rng(seed)
    x, y = random.uniform(0, 400, 1500), random.uniform(0, 200, 1500)
    t = (x < 200) ^ (random.random(1500) < 0.05)
    active = t & (random.random(1500) < 0.3)
    channels = {
        "X": x,
        "Y": y,
        "Z": np.zeros(1500),
        "CD3": np.where(t, 10, 1) + random.random(1500),
        "CD19": np.where(t, 1, 8) + random.random(1500),
        "Size": random.uniform(1, 2, 1500),
    }
    gates = {("T",): t, ("B",): ~t, ("T", "Active"): active}
    return Sample(name=name, channels=channels, gates=gates, group=group, annotation=seed * 1.5)


class App:
    def __init__(self, project: Project) -> None:
        self.project = project
        self.client = TestClient(create_app(project, "k"), base_url="http://127.0.0.1")
        self.client.get("/launch?key=k", follow_redirects=False)

    def run(self, analysis: str, **options: Any) -> dict[str, Any]:
        started = self.client.post(f"/api/analyses/{analysis}/run", json={"options": options})
        assert started.status_code == 200, started.text
        for _ in range(3000):
            job = self.client.get(f"/api/jobs/{started.json()['id']}").json()
            if job["status"] != "running":
                break
            time.sleep(0.02)
        assert job["status"] == "done", job["message"]
        return job["result"] | {"job": job["id"]}

    def fail(self, analysis: str, **options: Any) -> str:
        with pytest.raises(AssertionError) as error:
            self.run(analysis, **options)
        return str(error.value)


SAMPLES = [0, 1, 2]
T, B, ACTIVE = ({"path": p} for p in (["T"], ["B"], ["T", "Active"]))
CD3, CD19, SIZE = ({"name": n} for n in ("CD3", "CD19", "Size"))
BOTH = {"samples": SAMPLES, "cell_types": [T, B]}
MARKERS = {"samples": SAMPLES, "channels": [CD3, CD19]}


@pytest.fixture(scope="module")
def app() -> App:
    app = App(Project([tissue(f"S{i}", 1 + (i > 0), i + 1) for i in range(3)]))
    app.run("neighbourhoods.neighbourhoods", samples=SAMPLES, radius=40)
    centred = {"method": "Centred on cells", "centres": [ACTIVE], "radius": 30}
    app.run("neighbourhoods.neighbourhoods", samples=SAMPLES, **centred)
    app.run("neighbourhoods.cluster", **BOTH, number="Choose myself", n_clusters=2, name="Regions")
    clusters = {"data": "cells", "name": "Clusters", "algorithm": "k-means", "n_clusters": 2}
    app.run("neighbourhoods.cluster", **MARKERS, **clusters, number="Choose myself")
    app.run("spatial.surface", samples=SAMPLES, name="Tissue", radius=60)
    app.run("spatial.surface", samples=SAMPLES, cell_types=[ACTIVE], name="Zone", radius=60)
    outline = [[100, 50], [300, 50], [300, 150], [100, 150]]
    for name, kind, parts in (("Vessel", "outlines", [outline]), ("Spots", "spots", [[[10, 10]]])):
        saved = app.client.put(f"/api/drawings/{name}", json={"kind": kind, "parts": parts})
        assert saved.status_code == 200, saved.text
    left = [[0, 0], [200, 0], [200, 200], [0, 200]]
    gate = {
        "x": {"name": "X"},
        "y": {"name": "Y"},
        "vertices": left,
        "name": "Left half",
        "data": "raster",
    }
    assert app.client.post("/api/gates", json=gate | {"samples": SAMPLES}).status_code == 200
    return app


CASES: list[tuple[str, dict[str, Any], int, int]] = [
    # analysis, options, figures, tables
    ("embeddings.reduce", {**BOTH, "method": "PHATE"}, 1, 0),
    ("embeddings.reduce", {**BOTH, "method": "Principal components", "cell_types": [T, B, ACTIVE]}, 2, 2),
    ("embeddings.reduce", {**MARKERS, "data": "cells", "method": "TSCAN", "limit": 500}, 1, 0),
    ("embeddings.reduce", {**MARKERS, "data": "cells", "method": "t-SNE", "limit": 300}, 1, 0),
    ("embeddings.reduce", {**MARKERS, "data": "cells", "method": "Locally linear embedding", "limit": 300}, 1, 0),
    ("manage.enriched", {"samples": SAMPLES, "model": "Regions"}, 0, 1),
    ("manage.enriched", {"samples": SAMPLES, "model": "Clusters"}, 0, 1),
    ("manage.gallery", {"samples": SAMPLES, "model": "Regions", "cell_types": [T, B]}, 6, 0),
    ("neighbourhoods.cluster", {**BOTH, "name": "Auto", "replace": True, "algorithm": "k-means"}, 4, 1),
    ("neighbourhoods.cluster", {**BOTH, "name": "Mix", "replace": True, "algorithm": "Gaussian mixture", "number": "Choose myself", "n_clusters": 3, "data": "cell"}, 3, 1),
    ("neighbourhoods.cluster", {**BOTH, "name": "Scan", "replace": True, "algorithm": "DBSCAN", "reach": 0.05}, 3, 1),
    ("neighbourhoods.cluster", {**BOTH, "name": "Within", "replace": True, "within_model": "Regions", "within_regions": "2", "number": "Choose myself", "n_clusters": 2, "order_by": "One cell type or channel", "order_name": "B"}, 3, 1),
    ("neighbourhoods.combine", {"models": ["Regions", "Left half"], "name": "Joined"}, 3, 0),
    ("regions.heatmap", {**BOTH, "model": "Regions", "channels": [CD3]}, 3, 0),
    ("regions.heatmap", {**BOTH, "model": "Regions", "counts": "Standardised", "layout": "All samples together", "even_regions": True, "region_order": "2"}, 1, 0),
    ("regions.interactions", {"samples": SAMPLES, "model": "Regions"}, 6, 6),
    ("regions.statistics", {**BOTH, "model": "Regions", "channels": [CD3]}, 10, 5),
    ("simple_plots.cells_per_neighbourhood", {**BOTH}, 6, 0),
    ("simple_plots.density", {"samples": SAMPLES, "x": "CD3", "y": "CD19"}, 3, 0),
    ("simple_plots.density", {**BOTH, "style": "Number in each square"}, 6, 0),
    ("simple_plots.histogram", {**BOTH, "channel": "CD3", "scale": "Log"}, 1, 1),
    ("simple_plots.trend", {**BOTH, "x": "X", "y": "CD3"}, 1, 6),
    ("simple_plots.trend", {**BOTH, "x": "X", "y": "CD3", "method": "Running total"}, 1, 6),
    ("spatial.dispersion", BOTH, 2, 1),
    ("spatial.distances", {**BOTH, "drawings": ["Vessel", "Spots"], "surfaces": ["Tissue"], "regions_from": "Regions", "density": True}, 0, 1),
    ("spatial.nearest_neighbours", {**BOTH, "model": "Regions", "regions": "1 | 2", "save": True}, 19, 19),
    ("spatial.nearest_neighbours", {**BOTH, "handling": "Each sample group", "neighbours": "All cells within a distance", "distance": 20, "scale": "Log2 fold change"}, 5, 5),
    ("spatial.region_surfaces", {"samples": SAMPLES, "model": "Regions"}, 0, 1),
    ("spatial.ripley", {**BOTH, "stop": 100, "reference": "B"}, 4, 1),
    ("spatial.ripley", {**BOTH, "stop": 100, "window": "Surface", "surface": "Tissue"}, 2, 1),
    ("spatial.surface_sizes", {"samples": SAMPLES}, 0, 1),
    ("statistics.binned", {**BOTH, "x": "X", "channels": [CD3], "stop": 400, "fit": True}, 2, 2),
    ("statistics.binned", {**BOTH, "x": "X", "channels": [CD3], "stop": 400, "data": "raster"}, 2, 1),
    ("statistics.cell_heatmap", {**MARKERS, "model": "Clusters"}, 3, 3),
    ("statistics.cell_heatmap", {**MARKERS, "cell_types": [T, B], "layout": "All samples together", "scale": "Log"}, 1, 1),
    ("statistics.cells_in_regions", {**BOTH, "model": "Regions", "regions": "1"}, 2, 1),
    ("statistics.cellularity", {**BOTH, "boxes": True, "stacked": True, "by_group": True}, 5, 1),
    ("statistics.cellularity", {**BOTH, "show": "Percentage of cells", "percent_of": "Parent cell type", "divide_by": "Imaged area or volume"}, 1, 2),
    ("statistics.compare", {**BOTH, "channels": [CD3, SIZE], "show": "Every cell, as violins"}, 2, 1),
    ("statistics.compare", {**BOTH, "channels": [CD3], "show": "Average of each sample", "data": "raster", "values": "Average per cell"}, 1, 1),
    *(
        ("statistics.correlation", {**BOTH, "channels": [CD3], "model": "Regions", "method": method}, figures, tables)
        for method, figures, tables in (
            ("Pearson", 8, 8), ("Spearman", 8, 8), ("Kendall", 8, 8), ("Covariance", 5, 5), ("Cross products", 5, 5),
            ("Average in each region", 3, 3), ("Fold change weighted average", 5, 5), ("Pair plots", 3, 0),
        )
    ),
    ("statistics.correlation", {**BOTH, "model": "Regions", "regions": "1|2", "handling": "All samples together", "middle": 0.9, "method": "Covariance"}, 3, 3),
    ("statistics.prevalence", {"samples": SAMPLES, "model": "Regions", "divide_by": "2"}, 9, 2),
    ("statistics.pseudospace", {**BOTH, "sort_types": [T], "smoothing": 50}, 3, 3),
    ("statistics.tree", {**BOTH, "channels": [CD3, SIZE]}, 2, 1),
]  # fmt: skip


@pytest.mark.parametrize(("analysis", "options", "figures", "tables"), CASES)
def test_analysis(
    app: App, analysis: str, options: dict[str, Any], figures: int, tables: int
) -> None:
    result = app.run(analysis, **options)
    # Differences between groups add to correlation and neighbour results.
    assert (len(result["figures"]), len(result["tables"])) == (figures, tables)
    for figure in result["figures"]:
        assert figure["data"] and figure["layout"]["title"]["text"]
    for table in result["tables"]:
        assert table["rows"] and {len(row) for row in table["rows"]} == {len(table["columns"])}


def test_every_analysis_is_tested() -> None:
    elsewhere = Path(__file__).read_text()
    assert [key for key in REGISTRY if key.split(".")[0] != "mine" and key not in elsewhere] == []


def value(result: dict[str, Any], table: int, column: str, **where: Any) -> Any:
    found = result["tables"][table]
    rows = [dict(zip(found["columns"], row, strict=True)) for row in found["rows"]]
    [row] = [r for r in rows if all(r[k] == v for k, v in where.items())]
    return row[column]


def test_regions_match_the_tissue(app: App) -> None:
    for sample in list(app.project.samples.values())[:3]:
        x, region = sample.channels["X"], sample.labels["Regions"]
        middle = [np.median(x[region == r]) for r in (1, 2)]
        assert abs(middle[0] - middle[1]) > 100
        # Nearly every cell in one region is on the same side.
        assert np.mean((x < 200) == (region == region[x < 200][0])) > 0.9


def test_clusters_match_the_cell_types(app: App) -> None:
    sample = app.project.samples[0]
    t, clusters = sample.gates[("T",)], sample.labels["Clusters"]
    assert {len(np.unique(clusters[t])), len(np.unique(clusters[~t]))} == {1}


def test_values(app: App) -> None:
    result = app.run("spatial.nearest_neighbours", **BOTH, count=5)
    fold = result["tables"][0]["rows"]
    assert fold[0][1] > 0.3 and fold[0][2] < -0.3 and fold[1][1] < -0.3 and fold[1][2] > 0.3

    result = app.run("spatial.dispersion", samples=SAMPLES, cell_types=[T], surface="Tissue")
    assert value(result, 0, "Eberhardt", Sample="S0") > 1.5
    assert app.run("spatial.random_cells", samples=[2], number=4000, name="Random")["changed"]
    random = {"path": ["Random"]}
    result = app.run("spatial.dispersion", samples=[2], cell_types=[random], surface="Tissue")
    assert value(result, 0, "Clark-Evans", Sample="S2") == pytest.approx(1, abs=0.05)
    assert value(result, 0, "Eberhardt", Sample="S2") == pytest.approx(4 / np.pi, abs=0.05)
    result = app.run("spatial.ripley", samples=[2], cell_types=[random], start=2, stop=12, steps=5)
    for row in result["tables"][0]["rows"]:
        assert row[5] == pytest.approx(row[3], rel=0.1)
        assert row[6] * 0.9 < row[5] < row[7] * 1.1

    result = app.run("statistics.tree", **BOTH, channels=[SIZE, CD3])
    importance = {row[0]: row[1] for row in result["tables"][0]["rows"]}
    assert importance["CD3"] > 10 * importance["Size"]

    result = app.run("simple_plots.histogram", samples=[0], channel="CD3", bins=10)
    assert sum(row[1] for row in result["tables"][0]["rows"]) == 1500

    result = app.run("statistics.correlation", samples=[0], cell_types=[T, B], model="Regions")
    assert result["tables"][0]["rows"][0][2] < -0.5
    assert result["figures"][1]["data"][0]["z"][0][0] is None


def test_apply_regions_to_another_sample(app: App) -> None:
    app.run("neighbourhoods.apply_model", model="Regions", samples=[0])
    app.project.add([tissue("Extra", 1, 9)])
    new = max(app.project.samples)
    assert "Make them first" in app.fail(
        "neighbourhoods.apply_model", model="Regions", samples=[new]
    )
    app.run("neighbourhoods.neighbourhoods", samples=[new], radius=40)
    app.run("neighbourhoods.apply_model", model="Regions", samples=[new])
    sample, first = app.project.samples[new], app.project.samples[0]
    # The same side of the tissue gets the same number as in the original samples.
    assert (
        np.bincount(sample.labels["Regions"][sample.channels["X"] < 150]).argmax()
        == np.bincount(first.labels["Regions"][first.channels["X"] < 150]).argmax()
    )
    app.client.delete(f"/api/samples/{new}")


def test_annotate_and_make_cell_types(app: App) -> None:
    groups = [
        {"name": "Right", "regions": "2", "colour": "#ff0000"},
        {"name": "Left", "regions": "1", "colour": "#00ff00"},
    ]
    app.run("neighbourhoods.annotate", model="Regions", name="Named", groups=groups)
    sample = app.project.samples[0]
    old, new = sample.labels["Regions"], sample.labels["Named"]
    np.testing.assert_array_equal(new == 1, old == 2)
    assert app.project.models["Named"].names == ["Right", "Left"]
    app.run("neighbourhoods.cell_types_from_clusters", model="Regions", groups=groups)
    np.testing.assert_array_equal(sample.gates[("Left",)], old == 1)
    values = [{"name": "High", "values": "5 to 20"}, {"name": "Low", "values": "0 to 4.99"}]
    app.run("neighbourhoods.cell_types_from_values", samples=[0], channel="CD3", groups=values)
    np.testing.assert_array_equal(sample.gates[("High",)], sample.gates[("T",)])


def test_surfaces(app: App) -> None:
    app.run("spatial.inside_surface", samples=[0], surface="Tissue", name="Within", parents=[T])
    sample = app.project.samples[0]
    np.testing.assert_array_equal(sample.gates[("T", "Within")], sample.gates[("T",)])
    options = {
        "surface": "Tissue",
        "other": "Zone",
        "side": "Outside",
        "name": "Rest",
    }
    app.run("spatial.subsurface", samples=[0], **options)
    whole, zone, rest = (sample.surfaces[n].size for n in ("Tissue", "Zone", "Rest"))
    assert rest == pytest.approx(whole - zone, rel=0.15)
    shape = app.client.get("/api/samples/0/surfaces/Rest").json()
    assert shape["axes"] == ["X", "Y"] and len(shape["faces"][0]) == 2
    app.client.delete("/api/samples/0/surfaces/Rest")
    assert "Rest" not in sample.surfaces


def test_edit_cell_types_channels_and_samples(tmp_path: Path) -> None:
    # Adding cells clears neighbourhoods that other tests need.
    app = App(Project([tissue(f"S{i}", 1, i + 1) for i in range(2)]))
    app.run("neighbourhoods.neighbourhoods", samples=[1], radius=40)
    everything = {"path": ["Everything"]}
    app.run("manage.merge_types", samples=[1], cell_types=[T, B], name="Everything")
    assert app.project.samples[1].gates[("Everything",)].all()
    app.run("manage.equation", samples=[1], name="Ratio", equation="[CD3] / [CD19] * [T/Active]")
    sample = app.project.samples[1]
    expected = sample.channels["CD3"] / sample.channels["CD19"] * sample.gates[("T", "Active")]
    np.testing.assert_allclose(sample.channels["Ratio"], expected)
    options = {"data": "raster", "name": "Share", "equation": "[T] / [Cells per neighbourhood]"}
    app.run("manage.equation", samples=[1], **options)

    app.run("manage.new_sample", samples=[1], cell_types=[T], name="Only T")
    made = max(app.project.samples)
    assert len(app.project.samples[made]) == sample.gates[("T",)].sum()
    app.run("manage.merge_samples", samples=[0, 1], name="Merged")
    assert app.project.samples[made + 1].n_cells == 3000

    file = tmp_path / "more.csv"
    positions = [(sample.channels[a][0], sample.channels[a][1]) for a in ("X", "Y")]
    rows = "\n".join(f"{x},{y}" for x, y in zip(*positions, strict=True))
    file.write_text(f"Position X,Position Y\n{rows}\n999,999\n")
    app.run("manage.add_type", samples=[1], file=str(file), name="Listed")
    assert sample.gates[("Listed",)].sum() == 3 and len(sample) == 1501
    assert not sample.gates[("Everything",)][-1] and everything
    app.run("manage.remove_unclassified", samples=[made])
    app.run("manage.move", samples=[made], angle=90, x=5)
    for extra in (made, made + 1):
        app.client.delete(f"/api/samples/{extra}")


def test_exports(app: App, tmp_path: Path) -> None:
    options = {"samples": [0], "channels": [CD3], "folder": str(tmp_path)}
    app.run("manage.export", **options, cell_types=[T], model="Regions", regions="1")
    with (tmp_path / "S0.csv").open() as file:
        rows = list(csv.DictReader(file))
    sample = app.project.samples[0]
    kept = sample.gates[("T",)] & (sample.labels["Regions"] == 1)
    assert list(rows[0]) == ["CD3", "Regions", "T"]
    np.testing.assert_allclose([float(r["CD3"]) for r in rows], sample.channels["CD3"][kept])
    per_type = {"cell_types": [T, ACTIVE], "layout": "One file per cell type"}
    app.run("manage.export", **options, **per_type)
    app.run("manage.export", **options, cell_types=[T], data="raster")
    app.run("manage.export_prism", **options, cell_types=[T, B])
    names = {p.name for p in tmp_path.iterdir()}
    assert names == {"S0.csv", "S0 T.csv", "S0 T_Active.csv", "S0 raster.csv", "S0 for Prism.csv"}
    prism = (tmp_path / "S0 for Prism.csv").read_text().splitlines()
    assert prism[:2] == ["T,B", "CD3,CD3"]
    # Exporting again must not replace anything.
    app.run("manage.export", **options, cell_types=[T])
    assert (tmp_path / "S0 (2).csv").exists()


def test_download_a_table(app: App) -> None:
    result = app.run("simple_plots.histogram", samples=[0], channel="CD3", bins=1000)
    assert len(result["tables"][0]["rows"]) == 500 and result["tables"][0]["n_rows"] == 1000
    response = app.client.get(f"/api/jobs/{result['job']}/tables/0")
    rows = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))
    assert len(rows) == 1001 and rows[0] == ["CD3", "S0"]


def test_gates(app: App) -> None:
    corners = [[0, 0], [200, 0], [200, 200], [0, 200]]
    gate = {
        "samples": [0, 1],
        "x": {"name": "X"},
        "y": {"name": "Y"},
        "vertices": corners,
        "name": "Left side",
    }
    made = app.client.post("/api/gates", json=gate | {"parents": [["T"], ["B"]]})
    assert made.status_code == 200, made.text
    sample = app.project.samples[0]
    left = sample.channels["X"] <= 200
    np.testing.assert_array_equal(sample.gates[("T", "Left side")], left & sample.gates[("T",)])
    nested = gate | {
        "parents": [["T", "Left side"]],
        "name": "Low",
        "vertices": [[0, 0], [200, 0], [200, 50], [0, 50]],
    }
    app.client.post("/api/gates", json=nested)
    # Moving a gate also updates the gates drawn inside it.
    moved = gate | {"parents": [["T"]], "vertices": [[0, 0], [90, 0], [90, 200], [0, 200]]}
    assert app.client.post("/api/gates", json=moved).status_code == 422
    app.client.post("/api/gates", json=moved | {"replace": True})
    assert sample.channels["X"][sample.gates[("T", "Left side", "Low")]].max() <= 90

    request = {"samples": [0, 1], "path": ["T", "Left side"]}
    info = app.client.post("/api/gates/rename", json=request | {"name": "West"}).json()
    paths = [g["path"] for g in info["samples"][0]["gates"]]
    assert ["T", "West", "Low"] in paths and ["T", "Left side"] not in paths
    app.client.post("/api/gates/remove", json=request | {"path": ["T", "West"]})
    assert ("T", "West", "Low") not in sample.gates

    region = app.client.post("/api/gates", json=gate | {"data": "raster", "name": "Drawn"}).json()
    assert "models" in region, region
    assert next(m for m in region["models"] if m["name"] == "Drawn")["algorithm"] == "Drawn"
    app.run("regions.interactions", samples=[0], model="Drawn", include_unassigned=True)
    app.client.delete("/api/models/Drawn")
    assert "Drawn" not in sample.labels


def test_points(app: App) -> None:
    import pyarrow as pa

    request = {
        "data": "raster",
        "columns": [
            {"name": "X"},
            {"name": "Y"},
            {"kind": "gate", "path": ["T", "Active"]},
            {"kind": "density"},
        ],
        "gate": ["B"],
    }
    response = app.client.post("/api/samples/0/points", json=request)
    assert response.status_code == 200, response.text
    table = pa.ipc.open_stream(response.content).read_all()
    hoods = app.project.samples[0].neighbourhoods["raster"]
    assert table.num_rows == (hoods.gates[("B",)] > 0).sum() and table.num_columns == 5
    regions = {"columns": [{"name": "X"}], "region": {"model": "Regions", "regions": [1]}}
    response = app.client.post("/api/samples/0/points", json=regions)
    count = pa.ipc.open_stream(response.content).read_all().num_rows
    assert count == (app.project.samples[0].labels["Regions"] == 1).sum()


def test_samples_and_channels(app: App) -> None:
    info = app.client.patch("/api/samples/0", json={"name": "New", "group": 4}).json()
    assert info["samples"][0]["name"] == "New" and info["samples"][0]["group"] == 4
    assert app.client.patch("/api/samples/0", json={"name": "S1"}).status_code == 422
    app.client.patch("/api/samples/0", json={"name": "S0", "group": 1})
    ids = [s["id"] for s in info["samples"]]
    assert (
        app.client.post("/api/samples/order", json=ids[::-1]).json()["samples"][0]["id"] == ids[-1]
    )
    app.client.post("/api/samples/order", json=ids)
    rename = {"samples": [0], "name": "Size", "new_name": "Area"}
    assert "Area" in app.client.post("/api/channels", json=rename).json()["samples"][0]["channels"]
    app.client.post("/api/channels", json={"samples": [0], "name": "Area", "new_name": "Size"})
    assert app.client.post("/api/channels", json={"samples": [0], "name": "X"}).status_code == 422


def test_problems_are_explained(app: App) -> None:
    message = app.fail("neighbourhoods.neighbourhoods", samples=[0], radius=-1)
    assert "Radius: input should be greater than 0" in message
    assert "at least one sample" in app.fail("neighbourhoods.neighbourhoods", samples=[])
    assert "already something called Regions" in app.fail("neighbourhoods.cluster", **BOTH)
    assert app.client.post("/api/analyses/nope/run", json={"options": {}}).status_code == 404


def test_saves_and_reuses_regions(app: App, tmp_path: Path) -> None:
    saved = app.client.post("/api/project/save", json={"folder": str(tmp_path), "name": "a"})
    assert saved.status_code == 200, saved.text
    other = App(Project([tissue("Other", 1, 5)]))
    path = {"path": str(tmp_path / "a.cytomap")}
    models = other.client.post("/api/models/import", json=path).json()["models"]
    assert {"Regions", "Clusters"} <= {m["name"] for m in models}
    other.run("neighbourhoods.neighbourhoods", samples=[0], radius=40)
    other.run("neighbourhoods.apply_model", samples=[0], model="Regions")
    opened = other.client.post("/api/project/open", json=path | {"discard": True}).json()
    # These are only for telling samples and versions apart while CytoMAP is open.
    own = {"id": 0, "contents": 0}
    assert [s | own for s in opened["samples"]] == [s | own for s in saved.json()["samples"]]


def test_extension(app: App, tmp_path: Path) -> None:
    # The example that people are told to start from.
    guide = Path(__file__).parents[2] / "docs" / "extensions.md"
    code = guide.read_text(encoding="utf-8").split("```python\n")[1].split("```")[0]
    (tmp_path / "mine.py").write_text(code, encoding="utf-8")
    (tmp_path / "broken.py").write_text("1 / 0")
    [problem] = load_extensions(tmp_path)
    assert "broken.py: ZeroDivisionError" in problem
    [key] = [k for k in REGISTRY if k.endswith("mine.bright_cells")]
    result = app.run(key, samples=[0], channel="CD3", above=0)
    assert result["tables"][0]["rows"] == [["S0", 1500]]
    assert result["figures"][0]["data"][0]["y"] == [1500]
    del REGISTRY[key]


def test_images(app: App, tmp_path: Path) -> None:
    pixels = np.zeros((20, 30, 3), np.uint8)
    pixels[:5, :, 0] = 200
    Image.fromarray(pixels).save(tmp_path / "a.tif")
    path = str(tmp_path / "a.tif")
    info = app.client.post("/api/image/inspect", json={"path": path}).json()
    assert info["extent"] == [0, 0, 30, 20] and len(info["channels"]) == 3
    shown = {"index": 0, "colour": "#00ff00", "low": 0, "high": 200}
    response = app.client.post("/api/image", json={"path": path, "channels": [shown]})
    drawn = np.asarray(Image.open(io.BytesIO(response.content)))
    assert drawn[0, 0].tolist() == [0, 255, 0] and drawn[10, 0].tolist() == [0, 0, 0]

    def letters(text: str) -> np.ndarray:
        return np.array(list(text), dtype="S1")

    ims = tmp_path / "b.ims"
    with h5py.File(ims, "w") as file:
        about = file.create_group("DataSetInfo/Image")
        for key, text in {
            "ExtMin0": "10",
            "ExtMin1": "20",
            "ExtMax0": "40",
            "ExtMax1": "40",
        }.items():
            about.attrs[key] = letters(text)
        channel = file.create_group("DataSetInfo/Channel 0")
        channel.attrs["Name"], channel.attrs["Color"] = letters("CD3"), letters("1.0 0.5 0.0")
        place = file.create_group("DataSet/ResolutionLevel 0/TimePoint 0/Channel 0")
        place.attrs["ImageSizeX"], place.attrs["ImageSizeY"] = letters("30"), letters("20")
        block = np.zeros((2, 32, 32), np.uint16)
        block[:, 0, :] = 50
        place["Data"] = block
    info = app.client.post("/api/image/inspect", json={"path": str(ims)}).json()
    assert info["extent"] == [10, 20, 40, 40]
    assert info["channels"][0] | {"low": 0, "high": 0} == {
        "name": "CD3",
        "colour": "#ff8000",
        "low": 0,
        "high": 0,
    }
    shown = {"index": 0, "colour": "#ffffff", "low": 0, "high": 100}
    response = app.client.post("/api/image", json={"path": str(ims), "channels": [shown]})
    drawn = np.asarray(Image.open(io.BytesIO(response.content)))
    # The lowest Y is at the bottom of the picture.
    assert drawn.shape == (20, 30, 3) and drawn[-1, 0, 0] == 255 and drawn[0, 0, 0] == 0
    assert app.client.post("/api/image/inspect", json={"path": str(tmp_path)}).status_code >= 400
