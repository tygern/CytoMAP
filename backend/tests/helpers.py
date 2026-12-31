"""Samples, and an app to use them in, for all of the tests."""

import json
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from fastapi.testclient import TestClient

from cytomap.analyses.base import REGISTRY, Context, Result
from cytomap.api.app import create_app
from cytomap.core.model import Model
from cytomap.core.progress import silent
from cytomap.core.sample import Neighbourhoods, Sample
from cytomap.project import Project

# An app


def client_for(project: Project, port: int = 80) -> TestClient:
    """A signed in page of an app of its own."""
    client = TestClient(create_app(project, f"key{port}"), base_url=f"http://127.0.0.1:{port}")
    client.get(f"/launch?key=key{port}", follow_redirects=False)
    return client


class App:
    """A workspace, used in the way that the page does."""

    def __init__(self, *samples: Sample) -> None:
        self.project = Project(samples)
        self.client = client_for(self.project)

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
        return job["result"] | {"job": job["id"]}

    def fail(self, analysis: str, **options: Any) -> str:
        """What it says when it is refused, at the start or later."""
        with pytest.raises(AssertionError) as error:
            self.ok(analysis, **options)
        return str(error.value)


def save(app: App, folder: Path, name: str, **more: Any) -> Any:
    body = {"folder": str(folder), "name": name} | more
    return app.client.post("/api/project/save", json=body)


def open_file(app: App, path: Path, **more: Any) -> Any:
    return app.client.post("/api/project/open", json={"path": str(path)} | more)


def reopened(app: App, folder: Path) -> App:
    save(app, folder, "again", overwrite=True)
    other = App()
    assert open_file(other, folder / "again.cytomap").status_code == 200
    return other


def repack(source: Path, target: Path, change: Callable[[dict[str, Any]], object]) -> None:
    """Copy a workspace file, with changes to its manifest."""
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


# Samples


T, B = {"path": ["T"]}, {"path": ["B"]}


def cells(name: str = "S", gates: dict[Any, Any] | None = None, **channels: Any) -> Sample:
    """Cells at 0 on every axis that is not given."""
    n = len(next(iter(channels.values())))
    every = {axis: np.zeros(n) for axis in "XYZ"} | channels
    found = {(k,) if isinstance(k, str) else k: v for k, v in (gates or {}).items()}
    return Sample(
        name=name,
        channels={k: np.asarray(v, dtype=float) for k, v in every.items()},
        gates={k: np.asarray(v, dtype=np.bool_) for k, v in found.items()},
    )


def tissue(name: str = "S", n: int = 2000, share: float = 0.5, depth: float = 0) -> Sample:
    """T cells and B cells, mixed at random."""
    random = np.random.default_rng(len(name) + n)
    t = random.random(n) < share
    channels = {
        "X": random.uniform(0, 400, n),
        "Y": random.uniform(0, 400, n),
        "Z": random.uniform(0, depth, n),
        "CD3": np.where(t, 10, 1) + random.random(n),
    }
    return Sample(name=name, channels=channels, gates={("T",): t, ("B",): ~t})


def mixed_tissue(seed: int = 0, n: int = 1500, depth: float = 0) -> Sample:
    """T cells and B cells at random, with markers and a distance from the left."""
    random = np.random.default_rng(seed)
    x, y = random.uniform(0, 400, n), random.uniform(0, 200, n)
    t = random.random(n) < 0.6
    channels = {
        "X": x,
        "Y": y,
        "Z": random.uniform(0, depth, n) if depth else np.zeros(n),
        "CD3": np.where(t, 10.0, 1.0) + random.random(n),
        "Size": random.uniform(1, 2, n),
        "Distance": x / 2,
    }
    return Sample(name=f"S{seed}", channels=channels, gates={("T",): t, ("B",): ~t})


def overlapping_tissue(n: int = 600, seed: int = 0, depth: float = 0, name: str = "S") -> Sample:
    """T cells to the left and B cells below, of which some are both."""
    random = np.random.default_rng(seed)
    sample = Sample(
        name=name,
        channels={
            "X": random.uniform(0, 100, n),
            "Y": random.uniform(0, 100, n),
            "Z": random.uniform(0, depth, n) if depth else np.zeros(n),
            "CD3": random.uniform(0, 10 * (seed + 1), n),
        },
    )
    sample.gates[("T",)] = sample.channels["X"] < 40
    sample.gates[("B",)] = sample.channels["Y"] < 30 + 20 * seed
    return sample


def slab(thickness: float, n: int = 400, seed: int = 1) -> Sample:
    """A section with a depth, a skewed marker and one blank value."""
    rng = np.random.default_rng(seed)
    marker = rng.lognormal(size=n)
    marker[3] = np.nan
    return Sample(
        name="s",
        channels={
            "X": rng.uniform(-100, 100, n),
            "Y": rng.uniform(0, 150, n),
            "Z": rng.uniform(0, thickness, n),
            "CD3": marker,
        },
        gates={("T",): rng.random(n) < 0.3, ("B",): rng.random(n) < 0.1},
    )


def one_marker(n: int = 200) -> Sample:
    """T cells on the left, and a marker over a wide range."""
    random = np.random.default_rng(0)
    made = Sample(
        name="S",
        channels={
            "X": random.uniform(0, 100, n),
            "Y": random.uniform(0, 100, n),
            "Z": np.zeros(n),
            "CD3": random.uniform(1, 1000, n),
        },
    )
    made.gates[("T",)] = made.channels["X"] < 50
    return made


def two_markers(name: str, shift: float = 0) -> Sample:
    """Two channels that divide the cells differently."""
    m, n = [1, 9] * 8, np.array([4, 4, 6, 6] * 4) + shift
    return cells(name, X=np.arange(16) + 100 * shift, M=m, N=n, gates={"T": [1] * 16})


def small(name: str = "S", **channels: list[float]) -> Sample:
    """Four cells, where a cell type and a channel have the same name."""
    given = {"X": [0, 10, 20, 30], "Y": [0, 0, 5, 5], "Z": [0] * 4, "CD3": [1, 10, 10, 1]}
    arrays = {k: np.array(v, dtype=np.float64) for k, v in (given | channels).items()}
    gates = {("CD3",): np.array([True, True, False, False]), ("T",): np.array([1, 1, 0, 0]) > 0}
    return Sample(name=name, channels=arrays, gates=gates)


def three_cells() -> Sample:
    return Sample(name="S", channels={a: np.arange(3.0) for a in ("X", "Y", "Z", "CD3")})


def four_cells(name: str = "S") -> Sample:
    place = np.arange(4.0)
    sample = Sample(name=name, channels={"X": place, "Y": place, "Z": place * 0})
    sample.labels["Regions"] = np.array([1, 2, 1, 0], np.int32)
    return sample


def two_places(**channels: Any) -> Sample:
    """Four cells close together, and four more far away."""
    return cells(X=[0, 1, 2, 3, 500, 501, 502, 503], **channels)


def places(points: Any, dimensions: Any = 2, radius: float = 2, **more: Any) -> Neighbourhoods:
    """Neighbourhoods with one cell each, at these points."""
    points = np.asarray(points, dtype=float)
    return Neighbourhoods(
        channels=dict(zip("XYZ", points.T, strict=True)),
        counts=np.ones(len(points), dtype=np.int64),
        radius=radius,
        dimensions=dimensions,
        **more,
    )


def counted(sample: Sample, averaged: bool = False) -> Neighbourhoods:
    """Give a sample two neighbourhoods, one of them without a value."""
    hoods = Neighbourhoods(
        channels={a: np.zeros(2) for a in "XYZ"} | {"CD3": np.array([12.0, 0])},
        counts=np.array([4, 2]),
        measured={"CD3": np.array([3, 0])},
        averaged=averaged,
        flat=True,
        size=2.0,
    )
    sample.neighbourhoods["raster"] = hoods
    return hoods


BLOBS = np.random.default_rng(1).normal(np.repeat([0, 5, 10], 200)[:, None], 0.3, (600, 3))
TRUTH = np.repeat([0, 1, 2], 200)
"""Three groups of rows, and which each is in."""


# Analyses


def run(analysis: str, samples: list[Sample], *models: Model, **options: Any) -> Result:
    """Run an analysis directly, by its key. Regions of the samples need their models."""
    context = Context(dict(enumerate(samples)), {m.name: m for m in models}, silent)
    found = REGISTRY[analysis]
    given = {"samples": list(range(len(samples))), **options}
    return found.run(context, found.options.model_validate(given))


def run_titled(project: Project, title: str, /, **options: Any) -> Any:
    """Run an analysis directly on a workspace, by its title."""
    chosen = next(a for a in REGISTRY.values() if a.title == title)
    context = Context(project.samples, project.models, silent, project.drawings)
    if "samples" in chosen.options.model_fields:
        options = {"samples": list(project.samples)} | options
    made = chosen.options.model_validate(options)
    return chosen.run(context, made)


def run_on(function: Any, options: Any, *samples: Sample) -> tuple[Result, list[Sample]]:
    """Run a function of an analysis. Also returns the samples that it made."""
    made: list[Sample] = []
    context = Context(dict(enumerate(samples)), {}, silent, add_samples=made.extend)
    chosen = options(list(range(len(samples))))
    return function(context, chosen), made


def table(result: dict[str, Any], title: str) -> dict[str, Any]:
    """The first table with this in its title."""
    return next(t for t in result["tables"] if title in t["title"])


def column(found: dict[str, Any], name: str) -> list[Any]:
    return [row[found["columns"].index(name)] for row in found["rows"]]


def named(*names: str) -> list[dict[str, Any]]:
    return [{"name": name} for name in names]


def kinds(*names: str) -> list[dict[str, Any]]:
    return [{"path": name.split("/")} for name in names]


def nearby(sample: Sample, points: np.ndarray, radius: float) -> np.ndarray:
    """Which cells are around each point, found the slow way."""
    gap = points[:, None, :2] - sample.positions()[None, :, :2]
    return np.asarray((gap**2).sum(axis=2) <= radius**2)


def model(n: int, data: str = "cells", name: str = "M") -> Model:
    return Model(name, "", data, {}, n)


# Changes to a workspace


def scan(app: App, radius: float = 10, **more: Any) -> dict[str, Any]:
    """Neighbourhoods around every cell."""
    more = {"method": "Centred on cells", "radius": radius} | more
    return app.ok("neighbourhoods.neighbourhoods", **more)


def equation(app: App, name: str, text: str, **more: Any) -> None:
    app.ok("manage.equation", name=name, equation=text, replace=True, **more)


def rename(
    app: App, samples: list[int], old: str, new: str, kind: str = "gate", agreed: bool = False
) -> Any:
    body: dict[str, Any] = {"samples": samples, "agreed": agreed}
    if kind == "gate":
        return app.client.post("/api/gates/rename", json=body | {"path": [old], "name": new})
    body |= {"name": old, "new_name": new, "data": "cell" if kind == "own" else "cells"}
    return app.client.post("/api/channels", json=body)


def box(left: float, right: float) -> list[list[float]]:
    """Corners around everything between two positions."""
    return [[left, -9], [right, -9], [right, 9], [left, 9]]


def region(app: App, name: str, data: str = "raster", **axes: Any) -> None:
    """Everything to the left."""
    gate = {
        "samples": [0], "data": data, "name": name, "x": {"name": "X"}, "y": {"name": "Y"},
        "vertices": [[-900, -900], [250, -900], [250, 900], [-900, 900]],
    } | axes  # fmt: skip
    response = app.client.post("/api/gates", json=gate)
    assert response.status_code == 200, response.text


def exported(app: App, folder: Path, **more: Any) -> str:
    """What exporting says."""
    options = {"channels": [{"name": "X"}], "cell_types": [], "folder": str(folder)}
    return " ".join(app.ok("manage.export", **options | more)["notes"])


# Regions


ON_M = {"data": "cells", "channels": [{"name": "M"}]}


def summed(name: str, **more: Any) -> dict[str, Any]:
    """Settings to find regions from one channel, just as it is."""
    return {"data": "cells", "channels": [{"name": name}], "intensities": "Sum"} | more


def divide(app: App, name: str, **more: Any) -> dict[str, Any]:
    choice = {"number": "Choose myself", "n_clusters": 2, "name": name}
    return app.ok("neighbourhoods.cluster", **choice | more)


def put_regions(app: App, *labels: Any, data: Any = "cells", n: int | None = None) -> None:
    """Put regions in place without clustering, so that the answers are known."""
    n = n or max(int(np.max(own)) for own in labels)
    app.project.models["R"] = Model(
        name="R", data=data, algorithm="Drawn", options={}, n_clusters=n,
        colours=["#112233"] * n, names=[f"Region {i + 1}" for i in range(n)],
    )  # fmt: skip
    for sample, own in zip(app.project.samples.values(), labels, strict=True):
        sample.table(data).labels["R"] = np.asarray(own, dtype=np.int32)


def shown(app: App, name: str) -> dict[str, Any]:
    models = app.client.get("/api/project").json()["models"]
    return next(model for model in models if model["name"] == name)


def current(app: App) -> set[str]:
    """The regions that are not out of date."""
    return {model.name for model in app.project.models.values() if not model.outdated}


def refused(app: App, name: str) -> bool:
    """Whether a model can no longer be used on the samples."""
    return app.run("neighbourhoods.apply_model", model=name)["status"] == "failed"


def refused_on(app: App, name: str, *samples: int) -> bool:
    done = app.run("neighbourhoods.apply_model", model=name, samples=list(samples))
    return bool(done["status"] == "failed")
