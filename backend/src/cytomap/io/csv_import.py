"""Import samples stored as one .csv file per cell type.

A cell that belongs to several types appears in several files, so rows with identical values are
treated as the same cell.
"""

import csv
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from cytomap.core.sample import AXES, GatePath, Sample, guess_position

# Kept apart from the file's own columns, one of which might also be called X.
_POSITION = {axis: f"position:{axis}" for axis in AXES}


@dataclass(frozen=True)
class CsvFile:
    path: Path
    cell_type: str
    columns: dict[str, int]
    """Column name to its position in the file."""
    width: int
    encoding: str


@dataclass(frozen=True)
class CsvSample:
    path: Path
    name: str
    files: list[CsvFile]
    warnings: list[str]


@dataclass(frozen=True)
class CsvOptions:
    """Names map original to imported; anything left out is not imported."""

    channels: Mapping[str, str]
    cell_types: Mapping[str, str]
    positions: Mapping[str, str | None]
    """The column holding each axis. Only Z may be None, for flat samples."""
    missing_value: float | None = None


@dataclass
class CsvInspection:
    samples: list[CsvSample]
    cell_types: list[str] = field(default_factory=list)
    channels: list[str] = field(default_factory=list)

    def default_options(self) -> CsvOptions:
        positions = {axis: guess_position(self.channels, axis) for axis in AXES}
        return CsvOptions(
            channels={c: c for c in self.channels if c not in positions.values()},
            cell_types={c: c for c in self.cell_types},
            positions=positions,
        )


def inspect(path: Path) -> CsvInspection:
    """Read only the headers at ``path``.

    A .csv file is one sample, and so is a folder of them. For a folder without .csv files, each
    subfolder that has some is a sample.
    """
    if path.is_file():
        groups = [(path, [path])]
    else:
        groups = [(path, _csv_files(path))]
        if not groups[0][1]:
            folders = sorted(p for p in path.iterdir() if p.is_dir() and not _hidden(p))
            groups = [(folder, files) for folder in folders if (files := _csv_files(folder))]
    if not groups:
        raise ValueError(f"There are no .csv files in {path}")

    samples = [_inspect_sample(source, files) for source, files in groups]
    every_file = [file for sample in samples for file in sample.files]
    return CsvInspection(
        samples=samples,
        cell_types=_unique(file.cell_type for file in every_file),
        channels=_unique(column for file in every_file for column in file.columns),
    )


def load_sample(source: CsvSample, options: CsvOptions) -> tuple[Sample, list[str]]:
    """Return the sample and anything the user should know about how it was read."""
    wanted = [file for file in source.files if file.cell_type in options.cell_types]
    if not wanted:
        raise ValueError(f"No cell types were chosen for sample {source.name}")
    _check_names(options)

    warnings: list[str] = []
    tables = [_read(file, warnings) for file in wanted]
    tables = [
        table.rename(columns=_position_columns(file, table, options))
        for file, table in zip(wanted, tables, strict=True)
    ]

    channels = _unique(column for table in tables for column in table.columns)
    shared = [c for c in channels if all(c in table.columns for table in tables)]
    rows = pd.concat(tables, ignore_index=True)
    file_of_row = np.repeat(np.arange(len(tables)), [len(table) for table in tables])
    # Blank values compare equal here, so a cell with a gap still matches itself.
    cell_of_row = rows.groupby(shared, sort=False, dropna=False).ngroup().to_numpy()
    n_cells = int(cell_of_row.max(initial=-1)) + 1

    repeats = len(rows) - len(np.unique(file_of_row * n_cells + cell_of_row))
    if repeats:
        warnings.append(f"{source.name}: ignored {repeats:,} rows repeated within a single file")

    def per_cell(channel: str) -> np.ndarray:
        values = rows[channel].to_numpy(dtype=np.float64)
        known = ~np.isnan(values)
        column = np.full(n_cells, np.nan)
        column[cell_of_row[known]] = values[known]
        if options.missing_value is not None and channel not in _POSITION.values():
            column[np.isnan(column)] = options.missing_value
        return column

    columns = {axis: per_cell(key) for axis, key in _POSITION.items() if key in channels}
    columns.setdefault("Z", np.zeros(n_cells))
    columns |= {new: per_cell(old) for old, new in options.channels.items() if old in channels}

    gates: dict[GatePath, np.ndarray] = {}
    for index, file in enumerate(wanted):
        members = np.zeros(n_cells, dtype=np.bool_)
        members[cell_of_row[file_of_row == index]] = True
        gates[(options.cell_types[file.cell_type],)] = members
    return Sample(name=source.name, channels=columns, gates=gates), warnings


def read_cells(path: Path) -> dict[str, np.ndarray]:
    """Every numeric column of one file, with the positions called X, Y and Z."""
    [file] = _inspect_sample(path, [path]).files
    table = _read(file, [])
    positions = {guess_position(table.columns, axis): axis for axis in AXES}
    return {
        positions.get(name, name): table[name].to_numpy(dtype=np.float64, copy=True)
        for name in table.columns
    }


def _check_names(options: CsvOptions) -> None:
    positions = {c for c in options.positions.values() if c is not None}
    channels = [new for old, new in options.channels.items() if old not in positions]
    for kind, names in (
        ("channels", [*AXES, *channels]),
        ("cell types", list(options.cell_types.values())),
    ):
        if any(not name.strip() for name in names):
            raise ValueError(f"Some {kind} have no name")
        if repeated := [name for name, count in Counter(names).items() if count > 1]:
            raise ValueError(f"Two {kind} would both be called {repeated[0]!r}")


def _position_columns(file: CsvFile, table: pd.DataFrame, options: CsvOptions) -> dict[str, str]:
    names = {}
    for axis in AXES:
        column = options.positions.get(axis)
        if column is None and axis == "Z":
            continue
        if column is None:
            raise ValueError(f"Choose which column holds the {axis} position")
        if column not in table.columns:
            # Files can name positions differently, for example "Position X" and "X".
            column = guess_position(table.columns, axis)
        if column is None:
            raise ValueError(f"{file.path.name} has no {axis} position")
        names[column] = _POSITION[axis]
    return names


def _inspect_sample(source: Path, paths: list[Path]) -> CsvSample:
    name = (source.stem if source.is_file() else source.name).removeprefix("export_")
    prefix = _shared_prefix([path.stem for path in paths]) if len(paths) > 1 else ""
    warnings: list[str] = []
    files = []
    for path in paths:
        header, encoding = _header(path)
        columns: dict[str, int] = {}
        for index, column in enumerate(header):
            if not column:
                warnings.append(
                    f"{name}/{path.name}: ignored column {index + 1}, which has no name"
                )
            elif column in columns:
                warnings.append(
                    f"{name}/{path.name}: has two columns called {column!r}; ignored the second"
                )
            else:
                columns[column] = index
        cell_type = path.stem.removeprefix(prefix) if len(paths) > 1 else "All"
        files.append(CsvFile(path, cell_type or "All", columns, len(header), encoding))

    every_column = _unique(column for file in files for column in file.columns)
    for file in files:
        if missing := [column for column in every_column if column not in file.columns]:
            warnings.append(
                f"{name}/{file.path.name}: has no {', '.join(missing)}, "
                "so cells found only in this file will be blank there"
            )
    return CsvSample(source, name, files, warnings)


def _header(path: Path) -> tuple[list[str], str]:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with path.open(encoding=encoding, newline="") as file:
                header = next(csv.reader(file), None)
        except UnicodeDecodeError:
            continue
        if not header:
            raise ValueError(f"{path.name} is empty")
        return [column.strip() for column in header], encoding
    raise ValueError(f"{path.name} is not a text file")


def _read(file: CsvFile, warnings: list[str]) -> pd.DataFrame:
    # Unlike pandas, pyarrow rejects rows with too many values instead of cutting them short.
    names = [str(index) for index in range(file.width)]
    try:
        found = pacsv.read_csv(
            file.path,
            read_options=pacsv.ReadOptions(column_names=names, skip_rows=1, encoding=file.encoding),
            convert_options=pacsv.ConvertOptions(
                include_columns=[names[index] for index in file.columns.values()],
                strings_can_be_null=True,
            ),
        )
    except pa.ArrowInvalid as error:
        if "Empty CSV file" in str(error):
            return pd.DataFrame(columns=list(file.columns), dtype=np.float64)
        raise ValueError(f"{file.path.name} could not be read: {error}") from error
    table = pd.DataFrame(
        {
            name: (
                values
                if pa.types.is_integer(values.type) or pa.types.is_floating(values.type)
                else values.cast(pa.string())
            ).to_pandas()
            for name, values in zip(file.columns, found.columns, strict=True)
        }
    )

    where = f"{file.path.parent.name}/{file.path.name}"
    for column in list(table.columns):
        if pd.api.types.is_numeric_dtype(table[column]):
            continue
        numbers = pd.to_numeric(table[column], errors="coerce")
        lost = int((numbers.isna() & table[column].notna()).sum())
        if len(table) and numbers.isna().all():
            if lost:
                warnings.append(f"{where}: ignored {column!r}, which contains text")
                del table[column]
                continue
        elif lost:
            warnings.append(f"{where}: {lost:,} values of {column!r} are not numbers; left blank")
        table[column] = numbers
    return table.astype(np.float64)


def _shared_prefix(names: list[str]) -> str:
    """The start shared by every name, cut at a separator so "CD4+" and "CD4-" stay whole."""
    length = 0
    for characters in zip(*(name.lower() for name in names), strict=False):
        if len(set(characters)) > 1:
            break
        length += 1
    shared = names[0][:length]
    return shared[: max(shared.rfind("_"), shared.rfind(" ")) + 1]


def _csv_files(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir() if p.suffix.lower() == ".csv" and p.is_file() and not _hidden(p)
    )


def _hidden(path: Path) -> bool:
    return path.name.startswith(".")


def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))
