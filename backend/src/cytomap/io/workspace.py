"""Save and open CytoMAP workspaces.

A .cytomap file is a zip archive holding ``manifest.json`` and one Parquet table per sample.
Columns have neutral names in the tables, and the manifest maps them to channels and gates.
"""

import json
import os
import tempfile
import zipfile
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cytomap.core.sample import Sample

SUFFIX = ".cytomap"
FORMAT_VERSION = 1


def save(path: Path, samples: Sequence[Sample]) -> None:
    """Write the workspace, leaving any existing file untouched if something goes wrong."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp")
    try:
        # Parquet compresses its own data, so the archive does not need to.
        with os.fdopen(handle, "wb") as file, zipfile.ZipFile(file, "w") as archive:
            entries = []
            for index, sample in enumerate(samples):
                table = f"samples/{index}.parquet"
                channels = {f"c{i}": values for i, values in enumerate(sample.channels.values())}
                gates = {f"g{i}": members for i, members in enumerate(sample.gates.values())}
                with archive.open(table, "w", force_zip64=True) as member:
                    pq.write_table(pa.table(channels | gates), member, compression="zstd")
                entries.append(
                    {
                        "name": sample.name,
                        "group": sample.group,
                        "annotation": sample.annotation,
                        "table": table,
                        "channels": list(sample.channels),
                        "gates": [list(gate) for gate in sample.gates],
                    }
                )
            manifest = {
                "format_version": FORMAT_VERSION,
                "cytomap_version": version("cytomap"),
                "samples": entries,
            }
            archive.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def load(path: Path) -> list[Sample]:
    try:
        with zipfile.ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            if manifest["format_version"] > FORMAT_VERSION:
                raise ValueError(f"{path.name} was saved by a newer version of CytoMAP")
            return [_load_sample(archive, entry) for entry in manifest["samples"]]
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError, pa.ArrowException) as error:
        raise ValueError(f"{path.name} is damaged or is not a CytoMAP workspace") from error


def _load_sample(archive: zipfile.ZipFile, entry: dict[str, Any]) -> Sample:
    table = pq.read_table(pa.BufferReader(archive.read(entry["table"])))
    return Sample(
        name=entry["name"],
        group=entry["group"],
        annotation=entry["annotation"],
        channels={
            name: table[f"c{i}"].to_numpy().astype(np.float64)
            for i, name in enumerate(entry["channels"])
        },
        gates={
            tuple(gate): table[f"g{i}"].to_numpy().astype(np.bool_)
            for i, gate in enumerate(entry["gates"])
        },
    )
