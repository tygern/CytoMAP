"""Save and open CytoMAP workspaces.

A .cytomap file is a zip archive holding ``manifest.json``, Parquet tables and NumPy arrays. Table
columns have neutral names, and the manifest maps them to channels, gates and labels.
"""

import io
import json
import os
import secrets
import shutil
import time
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field, fields
from importlib.metadata import version
from pathlib import Path
from typing import IO, Annotated, Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from cytomap.core.model import Model
from cytomap.core.provenance import mark_outdated
from cytomap.core.sample import (
    AXES,
    Drawing,
    GateShape,
    Input,
    Inputs,
    Neighbourhoods,
    Sample,
    Surface,
    Table,
)
from cytomap.io.problems import explain
from cytomap.io.upgrade import RULES, upgrade

SUFFIX = ".cytomap"
NUMBERS = "biuf"
FORMAT_VERSION = 1
BUSY_FILES = os.name == "nt"
"""Virus scanners and synced folders on Windows can hold a file for a moment."""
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


def _all_different[T](names: list[T]) -> list[T]:
    """Two columns with one name would silently replace each other."""
    if repeated := [name for name, n in Counter(map(str, names)).items() if n > 1]:
        raise ValueError(f"{repeated[0]} is there twice")
    return names


type _Two[T] = Annotated[list[T], Field(min_length=2, max_length=2)]
type _Names = Annotated[list[str], AfterValidator(_all_different)]


class _Saved(BaseModel):
    """What a manifest must hold. Anything else, such as from later versions, is ignored."""

    model_config = ConfigDict(strict=True)


class _SavedInput(_Saved):
    place: Literal["cells", "raster", "cell"]
    kind: Literal["channel", "gate", "label", "scale"]
    name: list[str]
    among: list[list[str]] = []
    content: str


class _SavedTable(_Saved):
    table: str
    channels: _Names
    gates: Annotated[list[list[str]], AfterValidator(_all_different)]
    labels: _Names = []
    inputs: dict[str, list[_SavedInput]] = {}
    runs: dict[str, str] = {}
    unchecked: _Names = []


class _SavedShape(_Saved):
    gate: list[str]
    axes: _Two[str]
    points: list[_Two[float]]
    log: _Two[bool] = [False, False]


class _SavedHoods(_SavedTable):
    size: float
    flat: bool
    radius: float
    dimensions: Literal[2, 3]
    averaged: bool
    mode: str = ""
    centres: list[_SavedInput] = []
    outdated: str = ""
    measured: _Names = []
    own: _Names = []


class _SavedSurface(_Saved):
    points: str
    faces: str
    axes: _Names
    size: float
    edge: float
    alpha: float
    smallest_region: float = 0
    largest_hole: float = 0
    source: str = ""
    colour: str = ""
    opacity: float = 0.3


class _SavedSample(_SavedTable):
    id: str = ""
    name: str
    group: int
    annotation: float | None
    microns: float = 1
    shapes: list[_SavedShape] = []
    neighbourhoods: dict[Literal["raster", "cell"], _SavedHoods] = {}
    surfaces: dict[str, _SavedSurface] = {}
    notes: list[str] = []


class _SavedModel(_Saved):
    name: str
    algorithm: str
    data: Literal["cells", "raster", "cell"]
    options: dict[str, Any]
    n_clusters: int
    scaling: dict[str, list[list[float]]] | None = None
    """Python writes and reads infinite and undefined numbers here, though JSON has none."""
    colours: list[str] = []
    names: list[str] = []
    flat: bool | None = None
    outdated: str = ""
    measures: list[str] = []
    runs: list[str] = []
    mode: str = ""
    trained_on: dict[str, float] = {}
    trained_from: dict[str, list[_SavedInput]] = {}
    renamed: dict[str, list[_Two[_SavedInput]]] = {}
    came_from: dict[str, str] = {}


class _SavedDrawing(_Saved):
    kind: Literal["spots", "outlines"]
    parts: list[list[list[float]]]
    colour: str = ""


class _Manifest(_Saved):
    rules: int = 1
    samples: list[_SavedSample]
    models: list[_SavedModel] = []
    drawings: dict[str, _SavedDrawing] = {}


@dataclass
class Contents:
    samples: list[Sample]
    models: dict[str, Model] = field(default_factory=dict)
    drawings: dict[str, Drawing] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    """What was brought up to date in the samples of an older file."""
    older: bool = False


def check(
    samples: Sequence[Sample], models: Mapping[str, Model], drawings: Mapping[str, Drawing]
) -> None:
    """Refuse anything that could be saved but not opened again, without saving it."""
    try:
        _check_manifest(_describe(None, samples, models, drawings))
        for sample in samples:
            for table in (sample, *sample.neighbourhoods.values()):
                if missing := [axis for axis in AXES if axis not in table.channels]:
                    raise ValueError(f"{sample.name} has no {', '.join(missing)}")
    except ValidationError as error:
        problem = error.errors()[0]
        place = " ".join(str(part) for part in problem["loc"])
        raise ValueError(
            f"This could not be opened again if it were saved: {place}. {problem['msg']}"
        ) from error
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError(f"This could not be opened again if it were saved: {error}") from error


def save(
    path: Path,
    samples: Sequence[Sample],
    models: dict[str, Model] | None = None,
    drawings: dict[str, Drawing] | None = None,
    before_replacing: Callable[[], None] = lambda: None,
) -> None:
    """Write the workspace, leaving any existing file untouched if something goes wrong.

    ``before_replacing`` can still raise an error when everything else is ready.
    """
    if not path.parent.is_dir():
        raise ValueError(f"The folder {path.parent.name} no longer exists")
    # Save through a shortcut to the real file, rather than replacing the shortcut.
    target = path.resolve()
    temporary = target.with_name(f".{target.stem[:100]}-{secrets.token_hex(4)}.tmp")
    check(samples, models or {}, drawings or {})
    try:
        # Unlike tempfile, this lets other people read the file if they can read the user's others.
        with temporary.open("xb") as file:
            _write(file, samples, models or {}, drawings or {})
            file.flush()
            # Otherwise a power cut could leave an empty file in place of the old one.
            os.fsync(file.fileno())
        if target.exists():
            with suppress(OSError):
                shutil.copymode(target, temporary)
        before_replacing()
        _replace(temporary, target)
    except BaseException as error:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)
        if isinstance(error, OSError):
            reason = explain(error, path.parent.name)
            raise ValueError(f"{path.name} could not be saved. {reason}") from error
        raise


def _replace(temporary: Path, target: Path) -> None:
    for wait in (0.1, 0.2, 0.4, 0.8, 1.6):
        try:
            os.replace(temporary, target)
            return
        except PermissionError:
            if not BUSY_FILES:
                raise
            time.sleep(wait)
    os.replace(temporary, target)


def _write(
    file: IO[bytes],
    samples: Sequence[Sample],
    models: Mapping[str, Model],
    drawings: Mapping[str, Drawing],
) -> None:
    # Parquet compresses its own data, so the archive does not need to.
    with zipfile.ZipFile(file, "w") as archive:
        manifest = _describe(archive, samples, models, drawings)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))


def _describe(
    archive: zipfile.ZipFile | None,
    samples: Sequence[Sample],
    models: Mapping[str, Model],
    drawings: Mapping[str, Drawing],
) -> dict[str, Any]:
    """The manifest. Tables and arrays go in the archive, if there is one."""
    return {
        "format_version": FORMAT_VERSION,
        "rules": RULES,
        "cytomap_version": version("cytomap"),
        "samples": [
            _save_sample(archive, f"samples/{i}", sample) for i, sample in enumerate(samples)
        ],
        "models": [
            _save_model(archive, f"models/{i}", model) for i, model in enumerate(models.values())
        ],
        "drawings": {name: asdict(d) for name, d in drawings.items()},
    }


def _check_manifest(manifest: Any) -> Any:
    """As it will be read. Python's tuples become lists, for example."""
    manifest = json.loads(json.dumps(manifest), object_pairs_hook=_object)
    _Manifest.model_validate(manifest)
    _all_different([model["name"] for model in manifest.get("models", [])])
    return manifest


def fingerprint(path: Path) -> object:
    """Differs between files with different contents, and is quick to work out. None if damaged."""
    try:
        with zipfile.ZipFile(path) as archive:
            return [(member.filename, member.CRC, member.file_size) for member in archive.filelist]
    except (OSError, ValueError, zipfile.BadZipFile, NotImplementedError):
        return None


def load(path: Path) -> Contents:
    newer = False
    try:
        with zipfile.ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"), object_pairs_hook=_object)
            newer = manifest["format_version"] > FORMAT_VERSION
            if newer:
                raise ValueError("Unknown format")
            _check_manifest(manifest)
            models = {
                entry["name"]: _load_model(archive, entry) for entry in manifest.get("models", [])
            }
            samples = [_load_sample(archive, entry) for entry in manifest["samples"]]
            notes = []
            rules = manifest.get("rules", 1)
            older = rules < RULES
            if older:
                notes = upgrade(samples, models, rules)
            mark_outdated(samples, models)
            return Contents(
                samples=samples,
                models=models,
                notes=notes,
                older=older,
                drawings={
                    name: Drawing(**_known(Drawing, drawing))
                    for name, drawing in manifest.get("drawings", {}).items()
                },
            )
    except MemoryError:
        raise
    except Exception as error:  # Damaged files can fail in any way at all.
        if isinstance(error, OSError) and error.errno:
            raise
        if newer:
            raise ValueError(f"{path.name} was saved by a newer version of CytoMAP") from error
        raise ValueError(f"{path.name} is damaged or is not a CytoMAP workspace") from error


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    _all_different([name for name, _ in pairs])
    return dict(pairs)


def _known(kind: type, entry: dict[str, Any]) -> dict[str, Any]:
    """Without details that this version has no use for."""
    names = {f.name for f in fields(kind)}
    return {key: value for key, value in entry.items() if key in names}


def _save_sample(archive: zipfile.ZipFile | None, place: str, sample: Sample) -> dict[str, Any]:
    hoods = {}
    for scan, table in sample.neighbourhoods.items():
        extra: dict[str, np.ndarray] = {"counts": table.counts}
        if table.effective_size is not None:
            extra["effective"] = table.effective_size
        measured = list(table.measured)
        extra |= {f"m{i}": table.measured[name] for i, name in enumerate(measured)}
        hoods[scan] = _save_table(archive, f"{place}/{scan}", table, extra) | {
            key: getattr(table, key)
            for key in ("size", "flat", "radius", "dimensions", "averaged", "mode", "outdated")
        }
        hoods[scan] |= {"measured": measured, "own": sorted(table.own)}
        hoods[scan]["centres"] = _save_inputs(table.centres)
    surfaces = {}
    for i, (name, surface) in enumerate(sample.surfaces.items()):
        surfaces[name] = {
            "points": _save_array(archive, f"{place}/surface{i}-points", surface.points),
            "faces": _save_array(archive, f"{place}/surface{i}-faces", surface.faces),
            **{key: getattr(surface, key) for key in SURFACE_FIELDS},
        }
    return _save_table(archive, f"{place}/cells", sample) | {
        "id": sample.id,
        "name": sample.name,
        "group": sample.group,
        "annotation": sample.annotation,
        "microns": sample.microns,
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
        "notes": sample.notes,
    }


def _load_sample(archive: zipfile.ZipFile, entry: dict[str, Any]) -> Sample:
    sample = Sample(
        name=entry["name"],
        group=entry["group"],
        annotation=entry["annotation"],
        microns=float(entry.get("microns", 1)),
        notes=list(entry.get("notes", [])),
        **_load_table(archive, entry)[0],
    )
    sample.id = entry.get("id") or sample.id
    for shape in entry.get("shapes", []):
        x, y = shape["axes"]
        points = [(float(px), float(py)) for px, py in shape["points"]]
        sample.shapes[tuple(shape["gate"])] = GateShape(
            (x, y), points, tuple(shape.get("log", (False, False)))
        )
    if not set(AXES) <= sample.channels.keys():
        raise ValueError("The cells have no positions")
    for scan, saved in entry.get("neighbourhoods", {}).items():
        columns, extra = _load_table(archive, saved)
        sample.neighbourhoods[scan] = Neighbourhoods(
            **columns,
            counts=extra["counts"],
            effective_size=extra.get("effective"),
            # Older files did not say, but such channels have no counterpart in the cells.
            own=set(saved.get("own", set(columns["channels"]) - set(sample.channels))),
            measured={name: extra[f"m{i}"] for i, name in enumerate(saved.get("measured", []))},
            **{k: saved[k] for k in ("size", "flat", "radius", "dimensions", "averaged")},
            mode=saved.get("mode", ""),
            centres=_load_inputs(saved.get("centres", [])),
            outdated=saved.get("outdated", ""),
        )
        _check_neighbourhoods(sample.neighbourhoods[scan])
    for name, saved in entry.get("surfaces", {}).items():
        sample.surfaces[name] = Surface(
            points=_load_array(archive, saved["points"]),
            faces=_load_array(archive, saved["faces"]),
            axes=tuple(saved["axes"]),
            **{key: saved[key] for key in SURFACE_FIELDS if key != "axes" and key in saved},
        )
    return sample


def _check_neighbourhoods(table: Neighbourhoods) -> None:
    if not set(AXES) <= table.channels.keys():
        raise ValueError("The neighbourhoods have no positions")
    lengths = {len(values) for values in (table.counts, *table.measured.values())}
    if lengths != {len(table)}:
        raise ValueError("The neighbourhoods have different lengths")


def _save_table(
    archive: zipfile.ZipFile | None,
    place: str,
    table: Table,
    extra: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    columns: dict[str, np.ndarray] = {
        f"c{i}": values for i, values in enumerate(table.channels.values())
    }
    columns |= {f"g{i}": values for i, values in enumerate(table.gates.values())}
    columns |= {f"l{i}": values for i, values in enumerate(table.labels.values())}
    columns |= extra or {}
    for values in columns.values():
        if not isinstance(values, np.ndarray) or values.dtype.kind not in NUMBERS:
            raise ValueError("A channel, cell type or set of regions does not hold numbers")
        if values.shape != (len(table),):
            raise ValueError("Columns have different lengths")
    if archive:
        with archive.open(f"{place}.parquet", "w", force_zip64=True) as member:
            pq.write_table(pa.table(columns), member, compression="zstd")
    return {
        "table": f"{place}.parquet",
        "channels": list(table.channels),
        "gates": [list(gate) for gate in table.gates],
        "labels": list(table.labels),
        "inputs": {
            name: _save_inputs(inputs)
            for name, inputs in table.origins.items()
            if name in table.labels
        },
        "runs": {name: run for name, run in table.runs.items() if name in table.channels},
        "unchecked": sorted(table.unchecked & table.channels.keys()),
    }


def _save_inputs(inputs: Inputs) -> list[dict[str, Any]]:
    return [{**used._asdict(), "content": content} for used, content in inputs.items()]


def _load_inputs(saved: list[dict[str, Any]]) -> Inputs:
    return {
        Input(
            used["place"],
            used["kind"],
            tuple(used["name"]),
            tuple(tuple(path) for path in used.get("among", [])),
        ): used["content"]
        for used in saved
    }


def _load_table(
    archive: zipfile.ZipFile, entry: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    table = pq.read_table(pa.BufferReader(archive.read(entry["table"])))

    def column(name: str) -> np.ndarray:
        # Arrow lends out read-only memory, but labels and channels can be edited.
        values = np.array(table[name].to_numpy())
        if values.dtype.kind not in NUMBERS:
            raise ValueError("A column does not hold numbers")
        return values

    return (
        {
            "channels": {name: column(f"c{i}") for i, name in enumerate(entry["channels"])},
            "gates": {tuple(gate): column(f"g{i}") for i, gate in enumerate(entry["gates"])},
            "labels": {name: column(f"l{i}") for i, name in enumerate(entry.get("labels", []))},
            "origins": {name: _load_inputs(i) for name, i in entry.get("inputs", {}).items()},
            "runs": dict(entry.get("runs", {})),
            "unchecked": set(entry.get("unchecked", [])),
        },
        {
            name: column(name)
            for name in table.column_names
            if name[0] not in "cgl" or name == "counts"
        },
    )


def _save_model(archive: zipfile.ZipFile | None, place: str, model: Model) -> dict[str, Any]:
    entry = {each.name: getattr(model, each.name) for each in fields(Model)}
    entry["trained_from"] = {key: _save_inputs(i) for key, i in model.trained_from.items()}
    entry["renamed"] = {
        key: [_save_inputs({used: "", now: ""}) for used, now in names.items()]
        for key, names in model.renamed.items()
    }
    if model.centres is not None:
        entry["centres"] = _save_array(archive, f"{place}-centres", model.centres)
    if model.mixture is not None:
        entry["mixture"] = {
            key: _save_array(archive, f"{place}-{key}", values)
            for key, values in model.mixture.items()
        }
    return entry


def _load_model(archive: zipfile.ZipFile, entry: dict[str, Any]) -> Model:
    model = Model(**_known(Model, entry))
    model.trained_from = {k: _load_inputs(v) for k, v in entry.get("trained_from", {}).items()}
    model.renamed = {
        key: {Input(*used): Input(*now) for used, now in (_load_inputs(p) for p in pairs)}
        for key, pairs in entry.get("renamed", {}).items()
    }
    if entry.get("centres") is not None:
        model.centres = _load_array(archive, entry["centres"])
    if entry.get("mixture") is not None:
        model.mixture = {k: _load_array(archive, v) for k, v in entry["mixture"].items()}
    return model


def _save_array(archive: zipfile.ZipFile | None, place: str, values: np.ndarray) -> str:
    if not isinstance(values, np.ndarray) or values.dtype.kind not in NUMBERS:
        raise ValueError("Something is not an array of numbers")
    if archive is None:
        return f"{place}.npy"
    buffer = io.BytesIO()
    np.save(buffer, values, allow_pickle=False)
    archive.writestr(f"{place}.npy", buffer.getvalue())
    return f"{place}.npy"


def _load_array(archive: zipfile.ZipFile, place: str) -> np.ndarray:
    return np.load(io.BytesIO(archive.read(place)), allow_pickle=False)
