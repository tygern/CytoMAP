"""Save and open CytoMAP workspaces.

A .cytomap file is a zip archive holding ``manifest.json``, Parquet tables and NumPy arrays. Table
columns have neutral names, and the manifest maps them to channels, gates and labels.
"""

import io
import json
import os
import tempfile
import zipfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cytomap.core.model import Model
from cytomap.core.sample import Drawing, GateShape, Neighbourhoods, Sample, Surface, Table

SUFFIX = ".cytomap"
FORMAT_VERSION = 1
SURFACE_FIELDS = (
    "size",
    "edge",
    "alpha",
    "smallest_region",
    "largest_hole",
    "axes",
    "source",
    "colour",
    "opacity",
)


@dataclass
class Contents:
    samples: list[Sample]
    models: dict[str, Model] = field(default_factory=dict)
    drawings: dict[str, Drawing] = field(default_factory=dict)


def save(
    path: Path,
    samples: Sequence[Sample],
    models: dict[str, Model] | None = None,
    drawings: dict[str, Drawing] | None = None,
) -> None:
    """Write the workspace, leaving any existing file untouched if something goes wrong."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp")
    try:
        # Parquet compresses its own data, so the archive does not need to.
        with os.fdopen(handle, "wb") as file, zipfile.ZipFile(file, "w") as archive:
            manifest = {
                "format_version": FORMAT_VERSION,
                "cytomap_version": version("cytomap"),
                "samples": [
                    _save_sample(archive, f"samples/{i}", sample)
                    for i, sample in enumerate(samples)
                ],
                "models": [
                    _save_model(archive, f"models/{i}", model)
                    for i, model in enumerate((models or {}).values())
                ],
                "drawings": {name: asdict(d) for name, d in (drawings or {}).items()},
            }
            archive.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def load(path: Path) -> Contents:
    try:
        with zipfile.ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            if manifest["format_version"] > FORMAT_VERSION:
                raise ValueError(f"{path.name} was saved by a newer version of CytoMAP")
            models = [_load_model(archive, entry) for entry in manifest.get("models", [])]
            return Contents(
                samples=[_load_sample(archive, entry) for entry in manifest["samples"]],
                models={model.name: model for model in models},
                drawings={k: Drawing(**d) for k, d in manifest.get("drawings", {}).items()},
            )
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError, pa.ArrowException) as error:
        raise ValueError(f"{path.name} is damaged or is not a CytoMAP workspace") from error


def _save_sample(archive: zipfile.ZipFile, place: str, sample: Sample) -> dict[str, Any]:
    hoods = {}
    for scan, table in sample.neighbourhoods.items():
        extra: dict[str, np.ndarray] = {"counts": table.counts}
        if table.effective_size is not None:
            extra["effective"] = table.effective_size
        measured = list(table.measured)
        extra |= {f"m{i}": table.measured[name] for i, name in enumerate(measured)}
        hoods[scan] = _save_table(archive, f"{place}/{scan}", table, extra) | {
            key: getattr(table, key) for key in ("size", "flat", "radius", "dimensions", "averaged")
        }
        hoods[scan]["measured"] = measured
    surfaces = {}
    for i, (name, surface) in enumerate(sample.surfaces.items()):
        surfaces[name] = {
            "points": _save_array(archive, f"{place}/surface{i}-points", surface.points),
            "faces": _save_array(archive, f"{place}/surface{i}-faces", surface.faces),
            **{key: getattr(surface, key) for key in SURFACE_FIELDS},
        }
    return _save_table(archive, f"{place}/cells", sample) | {
        "name": sample.name,
        "group": sample.group,
        "annotation": sample.annotation,
        "shapes": [
            {
                "gate": list(gate),
                "axes": list(shape.axes),
                "points": shape.points,
                "log": list(shape.log),
            }
            for gate, shape in sample.shapes.items()
        ],
        "neighbourhoods": hoods,
        "surfaces": surfaces,
    }


def _load_sample(archive: zipfile.ZipFile, entry: dict[str, Any]) -> Sample:
    sample = Sample(
        name=entry["name"],
        group=entry["group"],
        annotation=entry["annotation"],
        **_load_table(archive, entry)[0],
    )
    for shape in entry.get("shapes", []):
        x, y = shape["axes"]
        points = [(float(px), float(py)) for px, py in shape["points"]]
        sample.shapes[tuple(shape["gate"])] = GateShape(
            (x, y), points, tuple(shape.get("log", (False, False)))
        )
    for scan, saved in entry.get("neighbourhoods", {}).items():
        columns, extra = _load_table(archive, saved)
        sample.neighbourhoods[scan] = Neighbourhoods(
            **columns,
            counts=extra["counts"],
            effective_size=extra.get("effective"),
            measured={name: extra[f"m{i}"] for i, name in enumerate(saved.get("measured", []))},
            **{k: saved[k] for k in ("size", "flat", "radius", "dimensions", "averaged")},
        )
    for name, saved in entry.get("surfaces", {}).items():
        sample.surfaces[name] = Surface(
            points=_load_array(archive, saved["points"]),
            faces=_load_array(archive, saved["faces"]),
            axes=tuple(saved["axes"]),
            **{key: saved[key] for key in SURFACE_FIELDS if key != "axes" and key in saved},
        )
    return sample


def _save_table(
    archive: zipfile.ZipFile,
    place: str,
    table: Table,
    extra: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    columns: dict[str, np.ndarray] = {
        f"c{i}": values for i, values in enumerate(table.channels.values())
    }
    columns |= {f"g{i}": values for i, values in enumerate(table.gates.values())}
    columns |= {f"l{i}": values for i, values in enumerate(table.labels.values())}
    with archive.open(f"{place}.parquet", "w", force_zip64=True) as member:
        pq.write_table(pa.table(columns | (extra or {})), member, compression="zstd")
    return {
        "table": f"{place}.parquet",
        "channels": list(table.channels),
        "gates": [list(gate) for gate in table.gates],
        "labels": list(table.labels),
    }


def _load_table(
    archive: zipfile.ZipFile, entry: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    table = pq.read_table(pa.BufferReader(archive.read(entry["table"])))

    def column(name: str) -> np.ndarray:
        # Arrow lends out read-only memory, but labels and channels can be edited.
        return np.array(table[name].to_numpy())

    return (
        {
            "channels": {name: column(f"c{i}") for i, name in enumerate(entry["channels"])},
            "gates": {tuple(gate): column(f"g{i}") for i, gate in enumerate(entry["gates"])},
            "labels": {name: column(f"l{i}") for i, name in enumerate(entry.get("labels", []))},
        },
        {
            name: column(name)
            for name in table.column_names
            if name[0] not in "cgl" or name == "counts"
        },
    )


def _save_model(archive: zipfile.ZipFile, place: str, model: Model) -> dict[str, Any]:
    entry = asdict(model)
    if model.centres is not None:
        entry["centres"] = _save_array(archive, f"{place}-centres", model.centres)
    if model.mixture is not None:
        entry["mixture"] = {
            key: _save_array(archive, f"{place}-{key}", values)
            for key, values in model.mixture.items()
        }
    return entry


def _load_model(archive: zipfile.ZipFile, entry: dict[str, Any]) -> Model:
    model = Model(**entry)
    if entry["centres"] is not None:
        model.centres = _load_array(archive, entry["centres"])
    if entry["mixture"] is not None:
        model.mixture = {k: _load_array(archive, v) for k, v in entry["mixture"].items()}
    return model


def _save_array(archive: zipfile.ZipFile, place: str, values: np.ndarray) -> str:
    buffer = io.BytesIO()
    np.save(buffer, values, allow_pickle=False)
    archive.writestr(f"{place}.npy", buffer.getvalue())
    return f"{place}.npy"


def _load_array(archive: zipfile.ZipFile, place: str) -> np.ndarray:
    return np.load(io.BytesIO(archive.read(place)), allow_pickle=False)
