"""Edit cell types, channels and samples, and export tables."""

import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pa_csv
from pydantic import Field
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components, min_weight_full_bipartite_matching

from cytomap.analyses import plots
from cytomap.analyses.base import (
    CellTypes,
    Channels,
    Context,
    DataChoice,
    DataTable,
    FolderPath,
    ModelName,
    Options,
    Result,
    SampleIds,
    analysis,
    when,
    widget,
)
from cytomap.analyses.common import (
    FOLD_NOTE,
    average_regions,
    chosen_regions,
    members,
    new_name,
    undefined_note,
)
from cytomap.analyses.spatial import OptionalModel, add_cells
from cytomap.core.editing import (
    lasting_labels,
    merge,
    set_channel,
    set_gate,
    set_neighbourhoods,
    subset,
)
from cytomap.core.equations import evaluate, names_in
from cytomap.core.neighbourhoods import fill_missing
from cytomap.core.progress import Progress
from cytomap.core.sample import AXES, CELL_COUNT, GatePath, GateShape, Neighbourhoods, Sample, Table
from cytomap.io.csv_import import read_cells
from cytomap.io.problems import RESERVED

TYPES = "Cell types and channels"
SAMPLES = "Samples"
EXPORT = "Export"
TYPE_MARK, CHANNEL_MARK = " (cell type)", " (channel)"
"""Added to names that a cell type and a channel share."""
AVERAGE_MARK, TOTAL_MARK = " (average)", " (total)"
"""Added to a channel's name to say which is meant for neighbourhoods."""


class MergeTypesOptions(Options):
    samples: SampleIds
    cell_types: CellTypes
    inside: Annotated[
        str,
        Field(
            title="Keep only cells that are also",
            json_schema_extra=widget("cell_type", optional=True),
        ),
    ] = ""
    name: Annotated[str, Field(title="Name for the new cell type")] = "Combined"


@analysis("Combine cell types", TYPES)
def merge_types(context: Context, options: MergeTypesOptions) -> Result:
    """Make a cell type from cells that are any of several types."""
    if len(options.cell_types) < 2:
        raise ValueError("Choose at least two cell types")
    name = new_name(options.name, ())
    parent = tuple(options.inside.split("/")) if options.inside else ()
    path = (*parent, name)
    rows = []
    for sample in context.choose(options.samples):
        if path in sample.gates:
            raise ValueError(f"{sample.name} already has a cell type called {'/'.join(path)}")
        found = members(sample, options.cell_types)
        if parent:
            if parent not in sample.gates:
                raise ValueError(f"{sample.name} has no cell type called {options.inside}")
            found &= sample.gates[parent].astype(np.bool_)
        set_gate(sample, path, found)
        rows.append([sample.name, "/".join(path), int(found.sum())])
    return Result(
        tables=[DataTable("Cell types", ["Sample", "Cell type", "Cells"], rows)], changed=True
    )


class EquationOptions(Options):
    samples: SampleIds
    data: DataChoice = "cells"
    name: Annotated[str, Field(title="Name for the new channel")]
    equation: Annotated[str, Field(title="Equation", json_schema_extra=widget("equation"))]
    """Such as [CD4] / ([CD8] + 1). Put channels and cell types in square brackets."""
    replace: Annotated[bool, Field(title="Replace a channel with this name")] = False


@analysis("Make a channel from an equation", TYPES)
def equation(context: Context, options: EquationOptions) -> Result:
    """Work out a new channel from others. A cell type is 1 for its cells and 0 for the rest.

    Available functions are abs, sqrt, exp, log, log2, log10, round, floor, ceil, min, max, mean,
    median, std and sum. If a cell type and a channel are both called CD3, write [CD3 (cell type)]
    or [CD3 (channel)]. In neighbourhoods, a cell type is its number of cells, [CD3 (average)] is a
    channel's average over the cells that have a value, and [CD3] or [CD3 (total)] is its total.
    Results that are not defined, such as from dividing by zero, are left blank, and so is anything
    worked out from a blank value. Only min, max, mean, median, std and sum leave blanks out.
    """
    name = new_name(options.name, ())
    if name in (*AXES, CELL_COUNT):
        raise ValueError(f"{name} cannot be replaced, so choose another name")
    wanted = names_in(options.equation)
    made = []
    notes = []
    for sample in context.choose(options.samples):
        table = sample.table(options.data)
        if name in table.channels and not options.replace:
            raise ValueError(
                f"{sample.name} already has a channel called {name}. "
                "Choose another name, or tick Replace"
            )
        if name in table.labels or (table is not sample and name in sample.channels):
            raise ValueError(f"{sample.name} already uses the name {name}. Choose another")
        columns = {}
        for item in wanted:
            columns[item] = _values_of(sample, table, item, context.progress)
        # Whatever is worked out from the numbers of separate runs differs as they do.
        used = {str(name) for item in wanted for _, name in meanings(sample, table, item)}
        runs = {t.runs[name] for t in (sample, table) for name in used & t.runs.keys()}
        values = evaluate(options.equation, columns, len(table))
        made.append((sample, table, values, ", ".join(sorted(runs))))
    rows = []
    for sample, table, values, run in made:
        if isinstance(table, Neighbourhoods):
            table.set_own(name, values)
        else:
            notes += lost_outlines(sample, set_channel(sample, name, values))
        if run:
            table.runs[name] = run
        known = values[np.isfinite(values)]
        summary = [known.min(), np.median(known), known.max()] if len(known) else [None] * 3
        rows.append([sample.name, name, *summary, len(values) - len(known)])
    columns_shown = ["Sample", "Channel", "Lowest", "Median", "Highest", "Undefined"]
    return Result(tables=[DataTable("New channel", columns_shown, rows)], notes=notes, changed=True)


type Meaning = tuple[Literal["type"], GatePath] | tuple[Literal["average", "total"], str]


def meanings(sample: Sample, table: Table, item: str) -> list[Meaning]:
    """Everything that a name in an equation could stand for."""
    channels = {*sample.channels, *table.column_names()}
    types = {"/".join(path): path for path in sample.gates}
    found: list[Meaning] = []

    def channel(name: str, how: Literal["average", "total"]) -> None:
        if name in channels:
            own = not isinstance(table, Neighbourhoods) or name in table.own or name in AXES
            found.append(("total" if own else how, name))

    channel(item, "total")
    if item in types:
        found.append(("type", types[item]))
    if (plain := item.removesuffix(TYPE_MARK)) != item and plain in types:
        found.append(("type", types[plain]))
    if (plain := item.removesuffix(CHANNEL_MARK)) != item:
        channel(plain, "total")
    how: Literal["average", "total"]
    for mark, how in ((AVERAGE_MARK, "average"), (TOTAL_MARK, "total")):
        if isinstance(table, Neighbourhoods) and (plain := item.removesuffix(mark)) != item:
            channel(plain, how)
            if (inner := plain.removesuffix(CHANNEL_MARK)) != plain:
                channel(inner, how)
    return list(dict.fromkeys(found))


def _how_to_write(sample: Sample, table: Table, meant: Meaning) -> str:
    kind, name = meant
    plain = "/".join(name) if isinstance(name, tuple) else name
    marks = {
        "type": ("", TYPE_MARK),
        "total": ("", CHANNEL_MARK, TOTAL_MARK, CHANNEL_MARK + TOTAL_MARK),
        "average": (AVERAGE_MARK, CHANNEL_MARK + AVERAGE_MARK),
    }[kind]
    what = {"type": "cell type", "total": "channel", "average": "average of the channel"}[kind]
    for mark in marks:
        if meanings(sample, table, plain + mark) == [meant]:
            return f"write [{plain}{mark}] for the {what} {plain}"
    return f"rename the {what} {plain} to use that"


def _values_of(sample: Sample, table: Table, item: str, progress: Progress) -> np.ndarray:
    """What a name in an equation stands for in every row."""
    found = meanings(sample, table, item)
    if len(found) > 1:
        ways = " or ".join(_how_to_write(sample, table, meant) for meant in found)
        raise ValueError(f"In {sample.name}, [{item}] could mean several things: {ways}")
    if not found:
        for mark in (AVERAGE_MARK, TOTAL_MARK):
            plain = item.removesuffix(mark).removesuffix(CHANNEL_MARK)
            if item.endswith(mark) and plain in sample.channels:
                raise ValueError(f"Cells have only one value each, so write [{plain}]")
        raise ValueError(f"{sample.name} has no channel or cell type called {item}")
    [(kind, name)] = found
    if isinstance(table, Neighbourhoods):
        paths, names = ([name], []) if isinstance(name, tuple) else ([], [name])
        fill_missing(sample, table, paths, names, progress)
    if isinstance(name, tuple):
        return table.gates[name].astype(np.float64)
    if isinstance(table, Neighbourhoods):
        return table.average(name) if kind == "average" else table.total(name)
    return table.column(name)


def lost_outlines(sample: Sample, gates: list[str]) -> list[str]:
    if not gates:
        return []
    return [
        f"{sample.name}: {', '.join(gates)} kept the same cells, but can no longer be adjusted, "
        "because the values it was drawn on have changed"
    ]


class AddTypeOptions(Options):
    samples: SampleIds
    file: Annotated[str, Field(title="CSV or Excel file", json_schema_extra=widget("csv_file"))]
    name: Annotated[str, Field(title="Name for the cell type")]


@analysis("Add a cell type from a CSV file", TYPES)
def add_type(context: Context, options: AddTypeOptions) -> Result:
    """Mark the cells listed in a file as a cell type. Cells not already in the sample are added.

    Adding cells clears the sample's neighbourhoods, which would no longer match.
    The file needs a column for every channel the sample was imported with, in the same units.
    """
    name = new_name(options.name, ())
    [sample, *others] = context.choose(options.samples)
    if others:
        raise ValueError("Choose one sample: each file describes the cells of one sample")
    if (name,) in sample.gates:
        raise ValueError(f"{sample.name} already has a cell type called {name}")
    incoming, notes = read_cells(Path(options.file))
    if not {"X", "Y"} <= incoming.keys():
        raise ValueError("The file has no X and Y positions that match the sample")
    if unplaced := int((np.isnan(incoming["X"]) | np.isnan(incoming["Y"])).sum()):
        raise ValueError(f"{unplaced:,} cells in the file have no position")
    without_z = "Z" not in incoming
    depth = incoming.get("Z", np.full(len(incoming["X"]), np.nan))
    held = sample.channels["Z"]
    levels = np.unique(np.concatenate([held, depth[np.isfinite(depth)]]).round(6))
    if len(levels) == 1 and np.isfinite(held).all():  # Then every cell is there.
        depth = np.where(np.isnan(depth), held[0], depth)
    incoming["Z"] = depth
    shared = [c for c in sample.channels if c in incoming]
    # Rounding is only for comparing: what is added keeps its exact values.
    known = pd.DataFrame({c: sample.channels[c].round(6) for c in shared})
    given = pd.DataFrame({c: incoming[c].round(6) for c in shared})
    cell, guessed = match_rows(known, given)
    if unclear := int((np.isnan(depth) & ((cell < 0) | guessed)).sum()):
        raise ValueError(
            "The file has no Z positions, so CytoMAP cannot tell which cells are meant, or where "
            "to put new ones. Add a Z column to the file"
            if without_z
            else f"{unclear:,} cells in the file have no Z position, and CytoMAP cannot tell which "
            "cells of the sample they are. Fill in their Z positions"
        )
    place, fresh = cell[cell >= 0], np.flatnonzero(cell < 0)
    if uncounted := int(np.isnan(held[place]).sum()):
        raise ValueError(
            f"{uncounted:,} of these cells have no Z position in {sample.name}, so no "
            "neighbourhood would count them. Fill in Z in the files that the sample came from and "
            "import it again"
        )
    if several := int(guessed.sum()):
        notes.append(
            f"{several:,} cells in the file could each be one of several cells in the same place, "
            "or the same one as another, so which were marked was a guess. If a column of the "
            "original files tells them apart, such as a cell number, keep it when importing them"
        )
        sample.notes = [
            *sample.notes,
            f"{several:,} of the {name} cells could each be one of several cells in the same "
            "place, so which were marked was a guess",
        ]
    flags = np.zeros(len(sample), dtype=np.bool_)
    flags[place] = True
    set_gate(sample, (name,), flags)
    cleared = bool(len(fresh) and sample.neighbourhoods)
    missing = [c for c in sample.channels if c not in shared]
    if len(fresh):
        added = {c: incoming[c][fresh] for c in shared}
        add_cells(sample, added, (name,))
    result = Result(
        notes=[f"Marked {len(place):,} existing cells and added {len(fresh):,} new ones", *notes],
        changed=True,
    )
    if len(fresh) and missing:
        result.notes.append(
            f"New cells have no value for {', '.join(missing)}, not found in the file"
        )
    if cleared:
        result.notes.append(
            f"The neighbourhoods of {sample.name} were cleared, because it has new cells. "
            "Make them again to use them"
        )
    return result


def match_rows(known: pd.DataFrame, given: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Find the cell that each row of a file is, or -1 for a new one, and which were a guess.

    Every row is a cell of its own, even if it looks like another. A blank is unknown, and may have
    been filled when the sample was imported, so it does not make a cell different. As many rows as
    possible are matched, and after that, as many as possible with cells that are exactly the same.
    Cells that look the same may differ in ways that were not imported, so choosing between them is
    always a guess.
    """
    names = {c: c if c in AXES else f"channel {i}" for i, c in enumerate(known)}
    known, given = known.rename(columns=names), given.rename(columns=names)
    found, guessed = np.full(len(given), -1), np.zeros(len(given), dtype=np.bool_)
    # Something that one side never says cannot tell cells apart, or matched ones from new ones.
    says = {c: (known[c].notna().any(), given[c].notna().any()) for c in known}
    # But if the file never says how deep its cells are, they could be at any depth.
    keys = [c for c, both in says.items() if all(both) or (c == "Z" and both[0])]
    silent = [c for c in known if c not in keys]
    known, given = (
        f.assign(row=np.arange(len(f)), extra=f[silent].notna().sum(axis=1)) for f in (known, given)
    )
    more_given = any(rows and not cells for cells, rows in says.values())
    n = len(known)
    both = pd.concat([known[keys], given[keys]], ignore_index=True)
    alike = both.groupby(keys, dropna=False, sort=False).ngroup().to_numpy()
    whole = both.notna().all(axis=1).to_numpy()
    cells, rows = (
        f[["row", "extra"]].assign(alike=a)[w].sort_values("extra", kind="stable")
        for f, a, w in ((known, alike[:n], whole[:n]), (given, alike[n:], whole[n:]))
    )
    for frame in (cells, rows):
        frame["turn"] = frame.groupby("alike").cumcount()
    # Rows without a blank can take cells that are the same, since whatever else could have used
    # those can use the cells that these rows would have had instead.
    same = cells.merge(rows, on=["alike", "turn"], suffixes=("", " given"))
    found[same["row given"]] = same["row"]
    there, listed = (np.bincount(f["alike"], minlength=len(both)) for f in (cells, rows))
    unsure = (there > listed) | ((listed > there) & (there > 0) & more_given)
    guessed |= whole[n:] & unsure[alike[n:]]

    known, given = known[~known["row"].isin(same["row"])], given[found < 0]
    pairs = [known.merge(given, on=["X", "Y"], suffixes=("", " given"))]
    if "Z" in keys:
        # Looking at every depth is only for those that do not say theirs.
        blank, unplaced = known["Z"].isna(), given["Z"].isna()
        pairs = [
            known[~blank].merge(given[~unplaced], on=["X", "Y", "Z"], suffixes=("", " given")),
            known.merge(given[unplaced], on=["X", "Y"], suffixes=("", " given")),
            known[blank].merge(given[~unplaced], on=["X", "Y"], suffixes=("", " given")),
        ]
    near = pd.concat(pairs, ignore_index=True)
    agrees = np.ones(len(near), dtype=np.bool_)
    exact = (near["extra"] == 0).to_numpy() & (near["extra given"] == 0).to_numpy()
    for key in keys:
        if key in ("X", "Y"):
            continue
        a = near[key].to_numpy()
        # Matching on Z leaves only one column for it.
        b = near[f"{key} given"].fillna(near[key]) if key == "Z" else near[f"{key} given"]
        b = b.to_numpy()
        agrees &= (a == b) | np.isnan(a) | np.isnan(b)
        exact &= (a == b) | (np.isnan(a) & np.isnan(b))
    near, exact = near[agrees], exact[agrees]
    if len(near):
        cell_rows, given_rows = near["row"].to_numpy(), near["row given"].to_numpy()
        some, cell, unclear = _one_to_one(cell_rows, given_rows, exact)
        found[some], guessed[some] = cell, unclear
    return found, guessed


def _one_to_one(
    cells: np.ndarray, rows: np.ndarray, exact: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use as many of these pairs as possible, with each cell and each row once.

    Returns each row, its cell or -1, and whether that was a guess. If everything that could go
    together does, it does not matter which goes with which.
    """
    cell_names, cell = np.unique(cells, return_inverse=True)
    row_names, row = np.unique(rows, return_inverse=True)
    n, m = len(row_names), len(cell_names)
    _, part = connected_components(
        csr_array((np.ones(len(cell)), (row, n + cell)), shape=(n + m, n + m)), directed=False
    )
    found = np.full(n, -1)
    alone = (np.bincount(part[:n]) == 1)[part[row]] & (np.bincount(part[n:]) == 1)[part[n + cell]]
    found[row[alone]] = cell[alone]
    # Separate groups do not affect each other, and a few at a time are much quicker than all.
    batch = np.cumsum(np.bincount(part[:n]))[part[row]] // 1000
    order = np.argsort(batch, kind="stable")
    order = order[~alone[order]]
    for some in np.split(order, np.flatnonzero(np.diff(batch[order])) + 1):
        here, r = np.unique(row[some], return_inverse=True)
        there, c = np.unique(cell[some], return_inverse=True)
        k, free = len(here), len(there) + np.arange(len(here))
        # Leaving a row out costs more than anything that could be gained by it.
        costs = np.concatenate([np.where(exact[some], 1.0, 2.0), np.full(k, 2.0 * k + 3)])
        places = np.concatenate([r, np.arange(k)]), np.concatenate([c, free])
        links = csr_array((costs, places), shape=(k, len(there) + k))
        chosen = min_weight_full_bipartite_matching(links)[1]
        found[here] = np.append(there, np.full(k, -1))[chosen]
    left_out = np.ones(n + m, dtype=np.bool_)
    left_out[np.flatnonzero(found >= 0)] = left_out[n + found[found >= 0]] = False
    unclear = np.isin(part[:n], part[left_out])
    return row_names, np.where(found >= 0, cell_names[found], -1), unclear


class NewSampleOptions(Options):
    samples: SampleIds
    cell_types: CellTypes
    """Only cells of these types are kept."""
    name: Annotated[str, Field(title="Name for the new sample")] = "New sample"


@analysis("Make a sample from some cell types", SAMPLES)
def new_sample(context: Context, options: NewSampleOptions) -> Result:
    """Copy the cells of chosen types into a new sample. The original samples are not changed."""
    if not options.cell_types:
        raise ValueError("Choose at least one cell type")
    name = new_name(options.name, ())
    samples = context.choose(options.samples)
    parts = [subset(s, members(s, options.cell_types), name) for s in samples]
    made, notes = merge(parts, name) if len(parts) > 1 else (parts[0], [])
    if lost := {n for s in samples for n in s.labels.keys() - lasting_labels(s).keys()}:
        notes.append(
            f"Left out regions of neighbourhoods: {', '.join(sorted(lost))}. Make "
            "neighbourhoods in the new sample to find its regions"
        )
    if not len(made):
        raise ValueError("There are no cells of these types")
    context.add_samples([made])
    return Result(notes=[f"Made {made.name} with {len(made):,} cells", *notes], changed=True)


class MergeSamplesOptions(Options):
    samples: SampleIds
    name: Annotated[str, Field(title="Name for the new sample")] = "Merged"


@analysis("Merge samples", SAMPLES)
def merge_samples(context: Context, options: MergeSamplesOptions) -> Result:
    """Put the cells of several samples into a new one.

    Positions are not moved, so samples may overlap.
    """
    samples = context.choose(options.samples)
    if len(samples) < 2:
        raise ValueError("Choose at least two samples")
    merged, notes = merge(samples, new_name(options.name, ()))
    context.add_samples([merged])
    return Result(notes=[f"Made {merged.name} with {len(merged):,} cells", *notes], changed=True)


class MoveOptions(Options):
    samples: SampleIds
    angle: Annotated[float, Field(ge=-360, le=360, title="Turn anticlockwise by")] = 0
    """In degrees, about the centre of each sample."""
    x: Annotated[float, Field(title="Then add to X")] = 0
    y: Annotated[float, Field(title="Then add to Y")] = 0
    z: Annotated[float, Field(title="Then add to Z")] = 0


@analysis("Rotate or move positions", SAMPLES)
def move(context: Context, options: MoveOptions) -> Result:
    """Turn or shift samples, such as to line them up before merging.

    Neighbourhoods and surfaces are cleared, since they would no longer match. Spots, outlines and
    microscope images are not moved.
    """
    if not any((options.angle, options.x, options.y, options.z)):
        raise ValueError("Enter an angle or a distance")
    angle = np.deg2rad(options.angle)
    result = Result(changed=True)
    for sample in context.choose(options.samples):
        x, y = sample.channels["X"], sample.channels["Y"]
        if not (np.isfinite(x) & np.isfinite(y)).any():
            raise ValueError(f"{sample.name} has no cells with a position")
        middle = [(np.nanmin(v) + np.nanmax(v)) / 2 for v in (x, y)]

        def moved(
            x: np.ndarray, y: np.ndarray, middle: list[Any] = middle
        ) -> tuple[np.ndarray, np.ndarray]:
            across, up = x - middle[0], y - middle[1]
            return (
                middle[0] + across * np.cos(angle) - up * np.sin(angle) + options.x,
                middle[1] + across * np.sin(angle) + up * np.cos(angle) + options.y,
            )

        # Gates drawn on the tissue turn with it.
        shapes = {}
        for path, shape in sample.shapes.items():
            if set(shape.axes) != {"X", "Y"} or any(shape.log):
                continue
            order = 1 if shape.axes == ("X", "Y") else -1
            corners = np.array(shape.points, dtype=np.float64)[:, ::order].T
            points = np.column_stack(moved(*corners))[:, ::order]
            shapes[path] = GateShape(shape.axes, [(float(a), float(b)) for a, b in points])
        new = dict(zip("XY", moved(x, y), strict=True)) | {"Z": sample.channels["Z"] + options.z}
        lost = []
        for axis, values in new.items():
            if not np.array_equal(values, sample.channels[axis], equal_nan=True):
                lost += set_channel(sample, axis, values)
        sample.shapes |= shapes
        result.notes += lost_outlines(
            sample, [n for n in lost if tuple(n.split("/")) not in shapes]
        )
        gone = [
            kind
            for kind, held in (
                ("neighbourhoods", sample.neighbourhoods),
                ("surfaces", sample.surfaces),
            )
            if held
        ]
        if gone:
            result.notes.append(f"The {' and '.join(gone)} of {sample.name} were cleared")
        result.notes += clear_neighbourhoods(sample)
        sample.surfaces = {}
    return result


class RemoveCellsOptions(Options):
    samples: SampleIds


@analysis("Delete cells without a cell type", SAMPLES)
def remove_unclassified(context: Context, options: RemoveCellsOptions) -> Result:
    """Permanently leave out cells that do not belong to any cell type.

    Neighbourhoods are cleared, since they would no longer match.
    """
    rows, notes = [], []
    for sample in context.choose(options.samples):
        if not sample.gates:
            raise ValueError(f"{sample.name} has no cell types, so every cell would be deleted")
        kept = np.any(list(sample.gates.values()), axis=0)
        if not kept.any():
            raise ValueError(f"Every cell in {sample.name} would be deleted")
        rows.append([sample.name, int((~kept).sum()), int(kept.sum())])
        notes += clear_neighbourhoods(sample)
        smaller = subset(sample, kept, sample.name)
        sample.channels, sample.gates = smaller.channels, smaller.gates
        sample.labels, sample.origins = smaller.labels, smaller.origins
    table = DataTable("Cells", ["Sample", "Deleted", "Kept"], rows)
    return Result(tables=[table], notes=notes, changed=True)


def clear_neighbourhoods(sample: Sample) -> list[str]:
    """Returns a note if cells lost regions that they got from the neighbourhoods."""
    lost = sample.labels.keys() - lasting_labels(sample).keys()
    for scan in list(sample.neighbourhoods):
        set_neighbourhoods(sample, scan, None)
    for name in lost:
        sample.labels.pop(name, None)
    if not lost:
        return []
    return [
        f"{sample.name}: the regions {', '.join(sorted(lost))} went with the neighbourhoods that "
        "they came from"
    ]


class ExportOptions(Options):
    samples: SampleIds
    data: DataChoice = "cells"
    cell_types: CellTypes = []
    channels: Channels
    model: Annotated[OptionalModel, Field(title="Include regions from")] = ""
    regions: Annotated[str, Field(title="Only these regions")] = ""
    """Such as 1, 3-5. Blank means all rows."""
    layout: Annotated[
        Literal["One file per sample", "One file per cell type"], Field(title="Files")
    ] = "One file per sample"
    channel_values: Annotated[
        Literal["Total over the cells", "Average over the cells"],
        Field(title="Channel values", json_schema_extra=when(data=["raster", "cell"])),
    ] = "Total over the cells"
    """The column names say which. An average leaves out cells that have no value."""
    include_types: Annotated[bool, Field(title="Add a column for each cell type")] = True
    folder: FolderPath


@analysis("Export tables as CSV", EXPORT)
def export(context: Context, options: ExportOptions) -> Result:
    """Save cells or neighbourhoods for use in other software.

    For neighbourhoods, a channel is the total or the average over the cells inside, and a cell type
    is its number of cells. Blank means that no cell inside has a value.
    """
    folder = checked_folder(options.folder)
    if not options.channels and not options.cell_types:
        raise ValueError("Choose something to export")
    samples = context.choose(options.samples)
    files: list[tuple[str, pa.Table, np.ndarray]] = []
    notes = []
    model = context.model(options.model) if options.model else None
    for channel in options.channels:
        if channel.name in context.models:
            context.model(channel.name)
    for i, sample in enumerate(samples):
        context.progress(i / len(samples), f"Preparing {sample.name}")
        table = sample.table(options.data)
        paths = [tuple(c.path) for c in options.cell_types]
        names = [c.name for c in options.channels]
        notes += unchecked_notes(sample, table, names)
        if isinstance(table, Neighbourhoods):
            fill_missing(sample, table, paths, names, context.progress)
        rows = np.ones(len(table), dtype=np.bool_)
        columns: dict[str, np.ndarray] = {}

        def put(
            name: str, values: np.ndarray, mark: str = "", columns: dict[str, Any] = columns
        ) -> None:
            """Never in place of a column with the same name."""
            name = plain = f"{name}{mark}" if name in columns else name
            number = 2
            while name in columns:
                name, number = f"{plain} ({number})", number + 1
            columns[name] = values

        for name in names:
            if name not in table.column_names():
                raise ValueError(f"{sample.name} has no channel called {name}")
            if (
                isinstance(table, Neighbourhoods)
                and name in sample.channels
                and name not in AXES
                and name not in table.own
            ):
                if options.channel_values == "Average over the cells":
                    put(f"{name}{AVERAGE_MARK}", table.average(name))
                else:
                    put(f"{name}{TOTAL_MARK}", table.total(name))
            else:
                put(name, table.column(name))
        if isinstance(table, Neighbourhoods):
            rows &= table.counts > 0
            if CELL_COUNT not in names:
                put(CELL_COUNT, table.counts)
        if model:
            if model.name not in table.labels:
                raise ValueError(f"{sample.name} has not been divided using {model.name}")
            put(model.name, table.labels[model.name], " (regions)")
            if options.regions.strip():
                wanted = chosen_regions(options.regions, model, allow_outside=True)
                rows &= np.isin(table.labels[model.name], wanted)
        for path in paths:
            if path not in table.gates:
                raise ValueError(f"{sample.name} has no cell type called {'/'.join(path)}")
        if options.include_types or options.data != "cells":
            for path in paths:
                put("/".join(path), table.gates[path].astype(np.int64), TYPE_MARK)
        whole = pa.table(columns)
        if options.layout == "One file per cell type" and paths:
            for path in paths:
                name = f"{sample.name} {'_'.join(path)}"
                files.append((name, whole, rows & (table.gates[path] > 0)))
        else:
            if paths and options.data == "cells":
                rows &= members(sample, options.cell_types)
            kind = {"cells": "", "raster": " raster", "cell": " cell centred"}[options.data]
            files.append((sample.name + kind, whole, rows))
    done = []
    for i, (name, whole, rows) in enumerate(files):
        context.progress(i / len(files), f"Saving {name}")
        file = free_path(folder, name)
        pa_csv.write_csv(whole.filter(pa.array(rows)), file)
        done.append([file.name, int(rows.sum())])
    return Result(tables=[DataTable("Saved files", ["File", "Rows"], done)], notes=notes)


def unchecked_notes(sample: Sample, table: Table, names: Iterable[str]) -> list[str]:
    """Warn about flags from earlier versions, or anything added up from them."""
    own = table.own if isinstance(table, Neighbourhoods) else ()
    old = [n for n in names if n in (table.unchecked if n in own else sample.unchecked)]
    return [sample.unchecked_note(old)] if old else []


def checked_folder(folder: str) -> Path:
    if not folder.strip() or not Path(folder).is_dir():
        raise ValueError("Choose a folder to save in")
    if not os.access(folder, os.W_OK):
        raise ValueError(f"CytoMAP is not allowed to save files in {Path(folder).name}")
    return Path(folder)


def free_path(folder: Path, name: str) -> Path:
    """A file name that works on every computer and never replaces an existing file."""
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip(" .")[:150] or "Sample"
    stem = RESERVED.sub(r"\1_", stem, count=1) if RESERVED.match(stem) else stem
    path, number = folder / f"{stem}.csv", 2
    while path.exists():
        path, number = folder / f"{stem} ({number}).csv", number + 1
    return path


class PrismOptions(Options):
    samples: SampleIds
    cell_types: CellTypes
    channels: Channels
    folder: FolderPath


@analysis("Export for Prism", EXPORT)
def export_prism(context: Context, options: PrismOptions) -> Result:
    """Save channel values side by side for each cell type, ready to paste into GraphPad Prism."""
    if not options.cell_types or not options.channels:
        raise ValueError("Choose at least one cell type and one channel")
    folder = checked_folder(options.folder)
    done, notes = [], []
    for channel in options.channels:
        if channel.name in context.models:
            context.model(channel.name)
    for sample in context.choose(options.samples):
        notes += unchecked_notes(sample, sample, [c.name for c in options.channels])
        blocks, top, second = [], [], []
        for cell_type in options.cell_types:
            rows = members(sample, [cell_type])
            for i, channel in enumerate(options.channels):
                if channel.name not in sample.column_names():
                    raise ValueError(f"{sample.name} has no channel called {channel.name}")
                blocks.append(pd.Series(sample.column(channel.name)[rows]))
                top.append("/".join(cell_type.path) if i == 0 else "")
                second.append(channel.name)
        path = free_path(folder, f"{sample.name} for Prism")
        frame = pd.concat(blocks, axis=1)
        with path.open("w", encoding="utf-8", newline="") as file:
            pd.DataFrame([top, second]).to_csv(file, header=False, index=False)
            frame.to_csv(file, header=False, index=False)
        done.append([path.name, len(frame)])
    return Result(tables=[DataTable("Saved files", ["File", "Rows"], done)], notes=notes)


class GalleryOptions(Options):
    samples: SampleIds
    model: ModelName
    region: Annotated[int, Field(ge=1, title="Region number")] = 1
    cell_types: CellTypes = []
    """Drawn in colour. Other cells are grey."""
    examples: Annotated[int, Field(ge=1, le=60, title="Examples to show")] = 25


@analysis("Example neighbourhoods", "Regions")
def gallery(context: Context, options: GalleryOptions) -> Result:
    """Show the cells in some neighbourhoods from one region, from fewest cells to most."""
    model = context.model(options.model)
    if model.data == "cells":
        raise ValueError("Choose regions made from neighbourhoods")
    if options.region > model.n_clusters:
        raise ValueError(f"{model.name} has only {model.n_clusters} regions")
    title = model.names[options.region - 1]
    result = Result()
    for sample in context.choose(options.samples):
        table = sample.table(model.data)
        assert isinstance(table, Neighbourhoods)
        if model.name not in table.labels:
            result.notes.append(f"{sample.name} has not been divided using {model.name}")
            continue
        rows = np.flatnonzero((table.labels[model.name] == options.region) & (table.counts > 0))
        if not len(rows):
            result.notes.append(f"{sample.name} has no {title}")
            continue
        sizes, first = np.unique(table.counts[rows], return_index=True)
        few = np.unique(
            np.linspace(0, len(sizes) - 1, min(len(sizes), options.examples)).astype(int)
        )
        chosen = rows[first[few]]
        points, centres = sample.positions(), table.positions()
        used = table.dimensions
        per_row = round(np.sqrt(len(chosen)))
        traces: dict[str, list[np.ndarray]] = {"Other cells": []}
        types = {"/".join(c.path): members(sample, [c]) for c in options.cell_types}
        traces |= {name: [] for name in types}
        whole: dict[str, list[np.ndarray]] = {name: [] for name in traces}
        for i, row in enumerate(chosen):
            near = np.linalg.norm(points[:, :used] - centres[row, :used], axis=1) < table.radius
            shift = np.array([i % per_row, -(i // per_row)]) * 2.2 * table.radius - centres[row, :2]
            known = np.zeros(len(points), dtype=np.bool_)
            for name, flags in types.items():
                traces[name].append(points[near & flags, :2] + shift)
                whole[name].append(points[near & flags, :2])
                known |= flags
            traces["Other cells"].append(points[near & ~known, :2] + shift)
            whole["Other cells"].append(points[near & ~known, :2])
        square = {"scaleanchor": "x", "visible": False}

        def draw(
            parts: dict[str, list[np.ndarray]], heading: str, square: dict[str, object] = square
        ) -> None:
            data = []
            for i, (name, found) in enumerate(parts.items()):
                xy = np.concatenate(found)
                colour = "#c4c4c4" if i == 0 else plots.CATEGORICAL[(i - 1) % 10]
                marker = {"size": 4, "color": colour}
                data.append(plots.points(xy[:, 0], xy[:, 1], name, marker=marker))
            result.figures.append(plots.figure(heading, data, {"visible": False}, square))

        draw(traces, f"{sample.name}: neighbourhoods from {title}")
        draw(whole, f"{sample.name}: where they are")
    return result


class EnrichedOptions(Options):
    samples: SampleIds
    model: ModelName


@analysis("What each region is mostly made of", "Regions")
def enriched(context: Context, options: EnrichedOptions) -> Result:
    """List the cell type that is most over-represented, and the most numerous, in each region."""
    model = context.model(options.model)
    samples: list[Sample] = []
    for sample in context.choose(options.samples):
        in_scan = model.data == "cells" or model.data in sample.neighbourhoods
        if in_scan and model.name in sample.table(model.data).labels:
            samples.append(sample)
    if not samples:
        raise ValueError(f"None of the chosen samples have been divided using {model.name}")
    paths = [p for p in samples[0].gates if all(p in s.gates for s in samples)]
    if not paths:
        raise ValueError("These samples have no cell types in common")
    counted, labels = [], []
    for sample in samples:
        table = sample.table(model.data)
        if isinstance(table, Neighbourhoods):
            fill_missing(sample, table, paths, [], context.progress)
        counted.append(np.column_stack([table.gates[p] for p in paths]).astype(np.float64))
        labels.append(table.labels[model.name])
    averages = average_regions(counted, labels, model.n_clusters)
    region_mean, fold = averages.region.T, averages.fold.T
    rows = []
    for region, name in enumerate(model.names):
        if np.isnan(region_mean[region]).all() or np.isnan(fold[region]).all():
            continue
        top, most = int(np.nanargmax(fold[region])), int(np.nanargmax(region_mean[region]))
        rows.append(
            [
                name,
                "/".join(paths[top]),
                fold[region, top],
                "/".join(paths[most]),
                region_mean[region, most],
            ]
        )
    heading = [
        "Region",
        "Most enriched",
        "Fold over average",
        "Most numerous",
        "Average in each row",
    ]
    undefined = undefined_note("Fold change", averages.fold, ["/".join(p) for p in paths])
    return Result(tables=[DataTable("Composition", heading, rows)], notes=[FOLD_NOTE, *undefined])
