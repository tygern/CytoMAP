"""Every analysis refuses neighbourhoods, and warns about models, that are out of date."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_out_of_date import App
from test_second_review_files import cells, divide

import cytomap.analyses  # noqa: F401
from cytomap.analyses.base import REGISTRY
from cytomap.analyses.extensions import PREFIX

TYPES = [{"path": ["T"]}, {"path": ["U"]}]
GROUPS = [{"name": n, "regions": n, "colour": "#ff0000"} for n in "12"]
MORE: dict[str, dict[str, Any]] = {
    "manage.add_type": {},
    "manage.equation": {"name": "New", "equation": "[R] + 1"},
    "manage.merge_types": {"name": "Both"},
    "manage.move": {"x": 5},
    "neighbourhoods.annotate": {"groups": GROUPS, "name": "Other"},
    "neighbourhoods.cell_types_from_clusters": {"groups": GROUPS},
    "neighbourhoods.cell_types_from_values": {"groups": [{"name": "Low", "values": "0 to 3"}]},
    "neighbourhoods.cluster": {"name": "New", "algorithm": "k-means", "number": "Choose myself",
                               "n_clusters": 2},
    "neighbourhoods.combine": {"name": "Joined"},
    "embeddings.reduce": {"method": "Principal components"},
}  # fmt: skip
"""What some analyses need besides the first of everything that they can use."""

NO_REGIONS = {
    "manage.add_type", "manage.merge_samples", "manage.merge_types", "manage.move",
    "manage.new_sample", "manage.remove_unclassified", "neighbourhoods.neighbourhoods",
    "simple_plots.cells_per_neighbourhood", "spatial.dispersion", "spatial.inside_surface",
    "spatial.random_cells", "spatial.ripley", "spatial.subsurface", "spatial.surface",
    "spatial.surface_sizes", "statistics.cellularity",
}  # fmt: skip
"""These use cells, cell types and surfaces, never regions."""


def workspace() -> App:
    random = np.random.default_rng(1)
    x, y = random.uniform(0, 60, (2, 300))
    gates = {"T": np.arange(300) % 2 == 0, "U": np.arange(300) % 2 == 1}
    app = App(*(
        cells(name, X=x, Y=y, M=x + 1, N=random.uniform(1, 9, 300), gates=gates) for name in "AB"
    ))  # fmt: skip
    for method in ("Raster scan (evenly spaced)", "Centred on cells"):
        app.ok("neighbourhoods.neighbourhoods", radius=12, method=method)
    for name in ("R", "S"):
        divide(app, name, data="raster", channels=[{"name": "M"}])
    app.ok("spatial.surface", name="Edge")
    return app


def widgets(key: str) -> dict[str, str]:
    fields = REGISTRY[key].options.model_fields.items()
    extras = {name: f.json_schema_extra for name, f in fields}
    return {n: str(e.get("widget", "")) for n, e in extras.items() if isinstance(e, dict)}


def options(key: str, folder: Path, channel: str, data: str) -> dict[str, Any]:
    """Something for each part of the form, so that a new analysis is tried without help."""
    several, others = [{"name": channel}, {"name": "N"}], iter([channel, "Y", "N"])
    chosen: dict[str, Any] = {}
    if "samples" not in REGISTRY[key].options.model_fields:
        chosen["samples"] = None
    for name, widget in widgets(key).items():
        found = {
            "model": "R", "models": ["R", "S"], "channels": several, "surface": "Edge",
            "data_type": data, "cell_types": TYPES, "folder": str(folder),
            "equation": f"[{channel}] + 1",
        }  # fmt: skip
        if widget == "channel":
            chosen[name] = next(others)
        elif widget in found:
            chosen[name] = found[widget]
    return chosen | MORE.get(key, {})


KEYS = [key for key in REGISTRY if not key.startswith(PREFIX)]


@pytest.mark.parametrize("key", KEYS)
def test_every_analysis_warns_about_the_regions_it_uses(key: str, tmp_path: Path) -> None:
    kinds = {*widgets(key).values()}
    takes_model = kinds & {"model", "models"}
    if key in NO_REGIONS:
        assert not takes_model and "data_type" not in kinds
        return
    app = workspace()
    for model in app.project.models.values():
        model.outdated = "it is out of date for a test"
    # Region numbers can be used as if they were measurements.
    done = app.run(key, **options(key, tmp_path, "M" if takes_model else "R", "raster"))
    notes = done["result"]["notes"] if done["status"] == "done" else []
    assert "R is out of date" in " ".join(notes) or "out of date for" in done["message"], done


@pytest.mark.parametrize("data", ["raster", "cell"])
@pytest.mark.parametrize("key", KEYS)
def test_every_analysis_refuses_old_neighbourhoods(key: str, data: str, tmp_path: Path) -> None:
    if "data_type" not in widgets(key).values():
        return
    app = workspace()
    for sample in app.project.samples.values():
        for table in sample.neighbourhoods.values():
            table.outdated = "the cells at their centres have changed"
    chosen = options(key, tmp_path, "M", data) | {"model": "", "within_model": ""}
    chosen = {name: value for name, value in chosen.items() if value or name in widgets(key)}
    done = app.run(key, **chosen)
    assert done["status"] == "failed" and "Make them again" in done["message"], done
