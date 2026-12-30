"""Edit cell types, channels and samples, and export tables."""

import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pa_csv
from pydantic import Field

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
)
from cytomap.analyses.spatial import OptionalModel, add_cells
from cytomap.core.editing import merge, set_channel, set_gate, subset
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
    Results that are not defined, such as from dividing by zero, are left blank.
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
        made.append((sample, table, evaluate(options.equation, columns, len(table))))
    rows = []
    for sample, table, values in made:
        if isinstance(table, Neighbourhoods):
            table.set_own(name, values)
        else:
            notes += lost_outlines(sample, set_channel(sample, name, values))
        known = values[np.isfinite(values)]
        summary = [known.min(), np.median(known), known.max()] if len(known) else [None] * 3
        rows.append([sample.name, name, *summary, len(values) - len(known)])
    columns_shown = ["Sample", "Channel", "Lowest", "Median", "Highest", "Undefined"]
    return Result(tables=[DataTable("New channel", columns_shown, rows)], notes=notes, changed=True)


def _values_of(sample: Sample, table: Table, item: str, progress: Progress) -> np.ndarray:
    """What a name in an equation stands for in every row."""
    channels = {*sample.channels, *table.column_names()}
    average = False
    for mark in (AVERAGE_MARK, TOTAL_MARK):
        plain = item.removesuffix(mark)
        plain = plain if plain in channels else plain.removesuffix(CHANNEL_MARK)
        if item.endswith(mark) and item not in channels and plain in channels:
            if not isinstance(table, Neighbourhoods):
                raise ValueError(f"Cells have only one value each, so write [{plain}]")
            item, average = plain, mark == AVERAGE_MARK
            found: str | GatePath = plain
            break
    else:
        found = find_column(sample, table, item)
    if isinstance(table, Neighbourhoods):
        paths, names = ([found], []) if isinstance(found, tuple) else ([], [found])
        fill_missing(sample, table, paths, names, progress)
    if isinstance(found, tuple):
        return table.gates[found].astype(np.float64)
    if isinstance(table, Neighbourhoods):
        return table.average(found) if average else table.total(found)
    return table.column(found)


def find_column(sample: Sample, table: Table, name: str) -> str | GatePath:
    """The channel or cell type meant by a name in an equation."""
    channels = {*sample.channels, *table.column_names()}
    types = {"/".join(path): path for path in sample.gates}
    if name in channels and name in types:
        raise ValueError(
            f"{sample.name} has both a channel and a cell type called {name}. "
            f"Write [{name}{CHANNEL_MARK}] or [{name}{TYPE_MARK}]"
        )
    if name in channels:
        return name
    if name in types:
        return types[name]
    if (plain := name.removesuffix(TYPE_MARK)) != name and plain in types:
        return types[plain]
    if (plain := name.removesuffix(CHANNEL_MARK)) != name and plain in channels:
        return plain
    raise ValueError(f"{sample.name} has no channel or cell type called {name}")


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
    shared = [c for c in sample.channels if c in incoming]
    if not {"X", "Y"} <= set(shared):
        raise ValueError("The file has no X and Y positions that match the sample")
    if unplaced := int((np.isnan(incoming["X"]) | np.isnan(incoming["Y"])).sum()):
        raise ValueError(f"{unplaced:,} cells in the file have no position")
    # Rounding is only for comparing: what is added keeps its exact values.
    keys = [f"c{i}" for i in range(len(shared))]
    known = pd.DataFrame(
        {k: sample.channels[c].round(6) for k, c in zip(keys, shared, strict=True)}
    )
    given = pd.DataFrame({k: incoming[c].round(6) for k, c in zip(keys, shared, strict=True)})
    given = given.drop_duplicates()
    pairs = known.assign(cell=known.index).merge(given.assign(row=given.index), on=keys)
    place, rows = pairs["cell"].to_numpy(), pairs["row"].to_numpy()
    fresh = np.setdiff1d(given.index.to_numpy(), rows)
    alike = pairs.assign(z=sample.channels["Z"][place]).groupby("row")
    if "Z" not in shared and (alike["z"].nunique() > 1).any():
        raise ValueError(
            "The file has no Z positions, and some of its cells are above others in the sample, so "
            "CytoMAP cannot tell which are meant. Add a Z column to the file"
        )
    if len(shared) < len(sample.channels) and (several := int((alike.size() > 1).sum())):
        notes.append(
            f"{several:,} cells in the file could each be one of several cells in the same place, "
            "and all of those were marked"
        )
    flags = np.zeros(len(sample), dtype=np.bool_)
    flags[place] = True
    set_gate(sample, (name,), flags)
    cleared = bool(len(fresh) and sample.neighbourhoods)
    missing = [c for c in sample.channels if c not in shared]
    if len(fresh):
        added = {c: incoming[c][fresh] for c in shared}
        if "Z" in missing:
            depths = np.unique(sample.channels["Z"])
            if len(depths) != 1:
                raise ValueError("The file has no Z positions, which this sample needs")
            added["Z"] = np.full(len(fresh), depths[0])
            missing.remove("Z")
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
    parts = [
        subset(s, members(s, options.cell_types), name) for s in context.choose(options.samples)
    ]
    made, notes = merge(parts, name) if len(parts) > 1 else (parts[0], [])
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
        sample.neighbourhoods, sample.surfaces = {}, {}
    return result


class RemoveCellsOptions(Options):
    samples: SampleIds


@analysis("Delete cells without a cell type", SAMPLES)
def remove_unclassified(context: Context, options: RemoveCellsOptions) -> Result:
    """Permanently leave out cells that do not belong to any cell type.

    Neighbourhoods are cleared, since they would no longer match.
    """
    rows = []
    for sample in context.choose(options.samples):
        if not sample.gates:
            raise ValueError(f"{sample.name} has no cell types, so every cell would be deleted")
        kept = np.any(list(sample.gates.values()), axis=0)
        if not kept.any():
            raise ValueError(f"Every cell in {sample.name} would be deleted")
        rows.append([sample.name, int((~kept).sum()), int(kept.sum())])
        smaller = subset(sample, kept, sample.name)
        sample.channels, sample.gates = smaller.channels, smaller.gates
        sample.labels, sample.neighbourhoods = smaller.labels, {}
    return Result(tables=[DataTable("Cells", ["Sample", "Deleted", "Kept"], rows)], changed=True)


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
    for i, sample in enumerate(samples):
        context.progress(i / len(samples), f"Preparing {sample.name}")
        table = sample.table(options.data)
        paths = [tuple(c.path) for c in options.cell_types]
        names = [c.name for c in options.channels]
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
            if isinstance(table, Neighbourhoods) and name in sample.channels and name not in AXES:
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
        if options.model:
            if options.model not in table.labels:
                raise ValueError(f"{sample.name} has not been divided using {options.model}")
            put(options.model, table.labels[options.model], " (regions)")
            if options.regions.strip():
                model = context.model(options.model)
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
    return Result(tables=[DataTable("Saved files", ["File", "Rows"], done)])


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
    done = []
    for sample in context.choose(options.samples):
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
    return Result(tables=[DataTable("Saved files", ["File", "Rows"], done)])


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
    return Result(tables=[DataTable("Composition", heading, rows)], notes=[FOLD_NOTE])
