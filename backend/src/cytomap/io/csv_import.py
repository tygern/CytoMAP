"""Import samples stored as one .csv or Excel file per cell type.

A cell that belongs to several types appears in several files, so rows with identical values are
treated as the same cell.
"""

import codecs
import csv
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
from python_calamine import CalamineError, load_workbook

from cytomap.core.sample import AXES, GatePath, Sample, guess_position

EXCEL = (".xlsx", ".xls", ".xlsm")
SUFFIXES = (".csv", ".tsv", *EXCEL)
_TITLE_LINES = 40
# Kept apart from the file's own columns, one of which might also be called X.
_POSITION = {axis: f"position:{axis}" for axis in AXES}


@dataclass(frozen=True)
class CsvFile:
    path: Path
    cell_type: str
    columns: dict[str, int]
    """Column name to its position in the file."""
    width: int
    encoding: str = "utf-8"
    delimiter: str = ","
    decimal: str = "."
    skip: int = 1
    """Lines before the first cell: a title, the column names and perhaps their units."""


@dataclass(frozen=True)
class CsvSample:
    path: Path
    name: str
    files: list[CsvFile]
    warnings: list[str]
    shortened: str = ""
    """Left out of every cell type's name, apart from the name of the sample."""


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

    A file is one sample, and so is a folder of them. For a folder without files, each subfolder
    that has some is a sample.
    """
    ignored: list[str] = []
    if path.is_file():
        groups = [(path, [path])]
    else:
        groups = [(path, _csv_files(path))]
        folders = sorted(p for p in path.iterdir() if p.is_dir() and not _hidden(p))
        inner = [(folder, files) for folder in folders if (files := _csv_files(folder))]
        if groups[0][1]:
            ignored = [folder.name for folder, _ in inner]
        else:
            groups = inner
    if not groups:
        raise ValueError(f"There are no .csv files or Excel files in {path}")

    samples = [_inspect_sample(source, files) for source, files in groups]
    if ignored:
        samples[0].warnings.append(
            f"{path.name}: only the files directly inside were read, not the folders "
            f"{', '.join(ignored)}. Move the files out to import the folders as samples"
        )
    if len({sample.shortened for sample in samples}) > 1:
        # "Ki67" could have been "CD4_Ki67" in one sample and "CD8_Ki67" in another.
        for sample in samples:
            if sample.shortened:
                sample.warnings.append(
                    f"{sample.name}: {sample.shortened!r} was left out of the cell type names. "
                    "Check that the same name means the same cells in every sample"
                )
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
    lasting: list[str] = []
    tables = [_read(file, warnings) for file in wanted]
    tables = [
        table.rename(columns=_position_columns(file, table, options))
        for file, table in zip(wanted, tables, strict=True)
    ]

    channels = _unique(column for table in tables for column in table.columns)
    shared = [c for c in channels if all(c in table.columns for table in tables)]
    rows = pd.concat(tables, ignore_index=True)
    file_of_row = np.repeat(np.arange(len(tables)), [len(table) for table in tables])
    cell_of_row, guessed = _match_cells(tables, shared)
    n_cells = int(cell_of_row.max(initial=-1)) + 1

    repeats = len(rows) - len(np.unique(file_of_row * n_cells + cell_of_row))
    if repeats:
        warnings.append(f"{source.name}: ignored {repeats:,} rows repeated within a single file")
    if guessed:
        lasting.append(
            f"{guessed:,} cells are in the same place as another cell, so matching them between "
            "files that have different columns was a guess"
        )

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

    if unplaced := int((~np.isfinite(columns["X"]) | ~np.isfinite(columns["Y"])).sum()):
        warnings.append(f"{source.name}: {unplaced:,} cells have no position")
    if without_z := int((np.isnan(columns["Z"]) & np.isfinite(columns["X"])).sum()):
        lasting.append(f"{without_z:,} cells have no Z position, so no neighbourhood counts them")
    gates: dict[GatePath, np.ndarray] = {}
    for index, file in enumerate(wanted):
        members = np.zeros(n_cells, dtype=np.bool_)
        members[cell_of_row[file_of_row == index]] = True
        gates[(options.cell_types[file.cell_type],)] = members
    warnings += [f"{source.name}: {note}" for note in lasting]
    return Sample(name=source.name, channels=columns, gates=gates, notes=lasting), warnings


def _match_cells(tables: list[pd.DataFrame], shared: list[str]) -> tuple[np.ndarray, int]:
    """Number the cells, giving matching rows of different files the same number.

    Files with the same columns are compared on all of them. Others can only be compared on the
    columns that they share, so different cells may look alike. Those are kept apart, and paired in
    the order that they are listed. Rows are never paired if a value known in both is different.
    Also returns how many cells that affects.
    """
    kinds = _unique(tuple(sorted(table.columns)) for table in tables)
    kind_of_file = [kinds.index(tuple(sorted(table.columns))) for table in tables]
    cells = [np.empty(0, np.intp)] * len(tables)
    keys = []
    for kind, names in enumerate(kinds):
        files = [i for i, k in enumerate(kind_of_file) if k == kind]
        rows = pd.concat([tables[i] for i in files], ignore_index=True)
        # Blank values compare equal here, so a cell with a gap still matches itself.
        found = rows.groupby(list(names), sort=False, dropna=False).ngroup().to_numpy()
        ends = np.cumsum([len(tables[i]) for i in files])[:-1]
        for i, part in zip(files, np.split(found, ends), strict=True):
            cells[i] = part
        keys.append(rows.loc[np.unique(found, return_index=True)[1]])
    if len(kinds) == 1:
        return np.concatenate(cells), 0
    start = np.cumsum([0, *(len(key) for key in keys)])
    distinct = pd.concat([key[shared] for key in keys], ignore_index=True)
    place = distinct.groupby(shared, sort=False, dropna=False).ngroup().to_numpy()
    kind_of_cell = np.repeat(np.arange(len(keys)), np.diff(start))
    known = pd.DataFrame({"place": place, "kind": kind_of_cell})
    alike = known.groupby(["place", "kind"])["kind"]
    known["turn"] = alike.cumcount()
    turn = known["turn"].to_numpy(copy=True)
    corrected = _tell_apart(keys, kind_of_cell, place, turn)
    known["turn"] = turn
    crowded = pd.Series(alike.transform("size") > 1).groupby(place).transform("any")
    crowded |= np.isin(place, corrected)
    several = known.groupby("place")["kind"].transform("nunique") > 1
    final = known.groupby(["place", "turn"], sort=False).ngroup().to_numpy()
    matched = [final[start[kind_of_file[i]] + part] for i, part in enumerate(cells)]
    return np.concatenate(matched), int(np.unique(final[crowded & several]).size)


def _tell_apart(
    kinds: list[pd.DataFrame], kind_of_cell: np.ndarray, place: np.ndarray, turn: np.ndarray
) -> np.ndarray:
    """Correct the turns wherever they would join rows with different values of some column.

    ``kinds`` hold every column of each kind of file, in the order that the rows are numbered.
    Returns the places that were corrected.
    """
    start = np.cumsum([0, *(len(kind) for kind in kinds)])
    count = Counter(column for kind in kinds for column in kind.columns)
    joined = pd.DataFrame({"p": place, "t": turn}).groupby(["p", "t"]).ngroup().to_numpy()
    wrong = np.zeros(len(place), dtype=np.bool_)
    for column, held in count.items():
        if not 1 < held < len(kinds):
            continue  # Only in one kind of file, or compared already.
        values = np.full(len(place), np.nan)
        for i, kind in enumerate(kinds):
            if column in kind:
                values[start[i] : start[i + 1]] = kind[column]
        known = ~np.isnan(values)
        one = np.full(joined.max(initial=-1) + 1, np.nan)
        one[joined[known]] = values[known]
        wrong |= known & (values != one[joined])
    places = np.unique(place[wrong])
    doubtful = np.flatnonzero(np.isin(place, places))
    for _, rows in pd.Series(doubtful).groupby(place[doubtful]):
        cells: list[tuple[set[int], dict[str, float]]] = []
        for row in rows:
            kind_number = int(kind_of_cell[row])
            found = kinds[kind_number].iloc[row - start[kind_number]].dropna().to_dict()
            best, most = len(cells), -1
            for number, (used, known_so_far) in enumerate(cells):
                both = found.keys() & known_so_far.keys()
                agrees = all(found[c] == known_so_far[c] for c in both)
                if kind_number not in used and agrees and len(both) > most:
                    best, most = number, len(both)
            if best == len(cells):
                cells.append((set(), {}))
            cells[best][0].add(kind_number)
            cells[best][1].update(found)
            turn[row] = best
    return places


def read_cells(path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    """Every numeric column of one file, with the positions called X, Y and Z, and any notes."""
    source = _inspect_sample(path, [path])
    [file] = source.files
    notes = list(source.warnings)
    table = _read(file, notes)
    positions = {guess_position(table.columns, axis): axis for axis in AXES}
    cells = {
        positions.get(name, name): table[name].to_numpy(dtype=np.float64, copy=True)
        for name in table.columns
    }
    return cells, notes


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
    files: list[CsvFile] = []
    for path in paths:
        where = f"{name}/{path.name}"
        header, layout, notes = _layout(path)
        warnings += [f"{where}: {note}" for note in notes]
        columns: dict[str, int] = {}
        for index, column in enumerate(header):
            if not column:
                warnings.append(f"{where}: ignored column {index + 1}, which has no name")
            elif column in columns:
                warnings.append(f"{where}: has two columns called {column!r}; ignored the second")
            else:
                columns[column] = index
        cell_type = path.stem.removeprefix(prefix) if len(paths) > 1 else "All"
        cell_type = cell_type or "All"
        if clash := next((f for f in files if f.cell_type == cell_type), None):
            wanted, number = f"{cell_type} ({path.suffix[1:].lower()})", 2
            new = wanted
            while any(f.cell_type == new for f in files):
                new, number = f"{wanted} {number}", number + 1
            warnings.append(
                f"{where}: called {new}, because {clash.path.name} is already called {cell_type}"
            )
            cell_type = new
        files.append(CsvFile(path, cell_type, columns, len(header), **layout))

    every_column = _unique(column for file in files for column in file.columns)
    for file in files:
        if missing := [column for column in every_column if column not in file.columns]:
            warnings.append(
                f"{name}/{file.path.name}: has no {', '.join(missing)}, "
                "so cells found only in this file will be blank there"
            )
    shortened = prefix.removeprefix("export_").strip("_ ")
    if shortened.lower().startswith(name.lower()):
        shortened = shortened[len(name) :].strip("_ ")
    return CsvSample(source, name, files, warnings, shortened)


def _layout(path: Path) -> tuple[list[str], dict[str, Any], list[str]]:
    """The column names, how to read the file, and notes about anything unusual."""
    notes: list[str] = []
    layout: dict[str, Any] = {}
    if path.suffix.lower() in EXCEL:
        rows, notes = _sheet(path)
        lines = list(range(1, len(rows) + 1))
    else:
        rows, lines, layout = _first_rows(path)
    filled = [i for i, row in enumerate(rows[:_TITLE_LINES]) if any(_text(c) for c in row)]
    if not filled:
        raise ValueError(f"{path.name} is empty")
    # Titles come before the table and have fewer columns than it does.
    usual = Counter(len(rows[i]) for i in filled[-10:]).most_common(1)[0][0]
    names = filled[0]
    for i in filled:
        used = [_text(cell) for cell in rows[i] if _text(cell)]
        if len(rows[i]) == usual and len(used) * 2 > usual and not all(map(_is_number, used)):
            names = i
            break
    if names > filled[0]:
        notes.append("skipped the title above the column names")
    skip = lines[names]
    later = [i for i in filled if i > names]
    if len(later) > 1:
        # A row of units has no numbers, unlike the cells below it.
        first, second = ([_text(c) for c in rows[i] if _text(c)] for i in later[:2])
        numeric = sum(map(_is_number, second))
        if not any(map(_is_number, first)) and numeric * 2 > len(second):
            skip = lines[later[0]]
            notes.append("skipped a row below the column names that has no numbers")
    return [_text(cell) for cell in rows[names]], layout | {"skip": skip}, notes


def _text(cell: object) -> str:
    return str(cell).strip()


def _is_number(value: str) -> bool:
    return bool(re.fullmatch(r"[-+]?(\d+[.,]?\d*|[.,]\d+)([eE][-+]?\d+)?", value.strip()))


def _first_rows(path: Path) -> tuple[list[list[str]], list[int], dict[str, Any]]:
    """Some rows, the number of lines read by the end of each, and how the file is written."""
    with path.open("rb") as raw:
        start = raw.read(4)
    unicode16 = start.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    for encoding in ["utf-16"] if unicode16 else ["utf-8-sig", "cp1252"]:
        try:
            with path.open(encoding=encoding, newline="") as file:
                text = list(islice(file, _TITLE_LINES))
        except UnicodeError:
            continue
        if any("\0" in line for line in text):
            break
        delimiter = _delimiter(text)
        rows, lines = [], []
        reader = csv.reader(text, delimiter=delimiter)
        for row in reader:
            rows.append(row)
            lines.append(reader.line_num)
        cells = [cell.strip() for row in rows for cell in row]
        comma = any(re.fullmatch(r"-?\d*,\d+", cell) for cell in cells)
        point = any(re.fullmatch(r"-?\d*\.\d+", cell) for cell in cells)
        decimal = "," if delimiter != "," and comma and not point else "."
        return rows, lines, {"encoding": encoding, "delimiter": delimiter, "decimal": decimal}
    raise ValueError(f"{path.name} is not a text file")


def _delimiter(lines: list[str]) -> str:
    """The separator between the column names, which never hold a decimal comma."""
    best, most = ",", 0
    for candidate in (",", ";", "\t"):
        rows = [row for row in csv.reader(lines, delimiter=candidate) if len(row) > 1]
        names = [r for r in rows if not any(_is_number(cell) for cell in r)]
        width = max((len(row) for row in names), default=0)
        if width > most:
            best, most = candidate, width
    return best


def _sheet(path: Path) -> tuple[list[list[Any]], list[str]]:
    """The rows of the first sheet with anything in it."""
    try:
        with load_workbook(path) as book:
            sheets = [
                (name, book.get_sheet_by_name(name).to_python(skip_empty_area=False))
                for name in book.sheet_names
            ]
    except CalamineError as error:
        raise ValueError(f"{path.name} is damaged or is not an Excel file") from error
    filled = [(name, rows) for name, rows in sheets if rows]
    if not filled:
        raise ValueError(f"{path.name} is empty")
    others = ", ".join(name for name, _ in filled[1:])
    note = f"read only the first sheet, {filled[0][0]}, and not {others}"
    return filled[0][1], [note] if others else []


def _read(file: CsvFile, warnings: list[str]) -> pd.DataFrame:
    where = f"{file.path.parent.name}/{file.path.name}"
    excel = file.path.suffix.lower() in EXCEL
    table = _read_sheet(file) if excel else _read_text(file)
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


def _read_sheet(file: CsvFile) -> pd.DataFrame:
    rows = [row for row in _sheet(file.path)[0][file.skip :] if any(_text(c) for c in row)]
    return pd.DataFrame(
        {
            name: pd.Series([row[at] if _text(row[at]) else None for row in rows], dtype=object)
            for name, at in file.columns.items()
        }
    )


def _read_text(file: CsvFile) -> pd.DataFrame:
    # Unlike pandas, pyarrow rejects rows with too many values instead of cutting them short.
    names = [str(index) for index in range(file.width)]

    def read(encoding: str) -> pa.Table:
        return pacsv.read_csv(
            file.path,
            read_options=pacsv.ReadOptions(
                column_names=names, skip_rows=file.skip, encoding=encoding
            ),
            parse_options=pacsv.ParseOptions(delimiter=file.delimiter),
            convert_options=pacsv.ConvertOptions(
                include_columns=[names[index] for index in file.columns.values()],
                strings_can_be_null=True,
                decimal_point=file.decimal,
            ),
        )

    try:
        try:
            found = read(file.encoding)
            damaged = any(pa.types.is_binary(column.type) for column in found.columns)
        except UnicodeDecodeError:
            damaged = True
        if damaged:
            # Only the start was looked at before. An accent further down gives it away.
            found = read("cp1252")
    except UnicodeDecodeError:
        raise ValueError(f"{file.path.name} is not a text file") from None
    except pa.ArrowInvalid as error:
        if "Empty CSV file" in str(error):
            return pd.DataFrame(columns=list(file.columns), dtype=np.float64)
        raise ValueError(f"{file.path.name} could not be read: {error}") from error
    return pd.DataFrame(
        {
            name: (
                values
                if pa.types.is_integer(values.type) or pa.types.is_floating(values.type)
                else values.cast(pa.string())
            ).to_pandas()
            for name, values in zip(file.columns, found.columns, strict=True)
        }
    )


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
        p
        for p in folder.iterdir()
        if p.suffix.lower() in SUFFIXES and p.is_file() and not _hidden(p)
    )


def _hidden(path: Path) -> bool:
    return path.name.startswith((".", "~$"))


def _unique[T](items: Iterable[T]) -> list[T]:
    return list(dict.fromkeys(items))
