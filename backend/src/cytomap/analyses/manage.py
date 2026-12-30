"""Edit cell types, channels and samples, and export tables."""

import re
from pathlib import Path
from typing import Annotated, Literal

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
    widget,
)
from cytomap.analyses.common import members, new_name, numbers_in
from cytomap.analyses.spatial import OptionalModel, add_cells
from cytomap.core.editing import merge, subset
from cytomap.core.equations import evaluate, names_in
from cytomap.core.neighbourhoods import fill_missing
from cytomap.core.sample import CELL_COUNT, Neighbourhoods, Sample
from cytomap.io.csv_import import read_cells

TYPES = "Cell types and channels"
SAMPLES = "Samples"
EXPORT = "Export"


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
        sample.gates[path] = found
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
    median, std and sum. In neighbourhoods, a cell type is its number of cells.
    """
    name = new_name(options.name, ())
    wanted = names_in(options.equation)
    made = []
    for sample in context.choose(options.samples):
        table = sample.table(options.data)
        if name in table.channels and not options.replace:
            raise ValueError(f"{sample.name} already has a channel called {name}")
        if isinstance(table, Neighbourhoods):
            paths = [p for p in sample.gates if "/".join(p) in wanted]
            fill_missing(sample, table, paths, wanted, context.progress)
        columns = {"/".join(p): v.astype(np.float64) for p, v in table.gates.items()}
        columns |= {c: table.column(c) for c in table.column_names()}
        if missing := [w for w in wanted if w not in columns]:
            raise ValueError(f"{sample.name} has no channel or cell type called {missing[0]}")
        made.append((sample, table, evaluate(options.equation, columns, len(table))))
    rows = []
    for sample, table, values in made:
        table.channels[name] = values
        if options.data == "cells":
            for hoods in sample.neighbourhoods.values():
                hoods.channels.pop(name, None)
        known = values[np.isfinite(values)]
        summary = [known.min(), np.median(known), known.max()] if len(known) else [None] * 3
        rows.append([sample.name, name, *summary, len(values) - len(known)])
    columns_shown = ["Sample", "Channel", "Lowest", "Median", "Highest", "Undefined"]
    return Result(tables=[DataTable("New channel", columns_shown, rows)], changed=True)


class AddTypeOptions(Options):
    samples: SampleIds
    file: Annotated[str, Field(title="CSV file", json_schema_extra=widget("csv_file"))]
    name: Annotated[str, Field(title="Name for the cell type")]


@analysis("Add a cell type from a CSV file", TYPES)
def add_type(context: Context, options: AddTypeOptions) -> Result:
    """Mark the cells listed in a file as a cell type. Cells not already in the sample are added.

    The file needs a column for every channel the sample was imported with, in the same units.
    """
    name = new_name(options.name, ())
    [sample, *others] = context.choose(options.samples)
    if others:
        raise ValueError("Choose one sample: each file describes the cells of one sample")
    if (name,) in sample.gates:
        raise ValueError(f"{sample.name} already has a cell type called {name}")
    incoming = read_cells(Path(options.file))
    shared = [c for c in sample.channels if c in incoming]
    if not {"X", "Y"} <= set(shared):
        raise ValueError("The file has no X and Y positions that match the sample")
    known = pd.DataFrame({c: sample.channels[c] for c in shared}).round(6)
    given = pd.DataFrame({c: incoming[c] for c in shared}).round(6).drop_duplicates()
    place = known.reset_index().merge(given, on=shared, how="inner")["index"].to_numpy()
    fresh = given.merge(known.drop_duplicates(), on=shared, how="left", indicator=True)
    fresh = fresh[fresh["_merge"] == "left_only"]
    flags = np.zeros(len(sample), dtype=np.bool_)
    flags[place] = True
    sample.gates[(name,)] = flags
    if len(fresh):
        add_cells(sample, {c: fresh[c].to_numpy(np.float64) for c in shared}, (name,))
    missing = [c for c in sample.channels if c not in shared]
    result = Result(
        notes=[f"Marked {len(place):,} existing cells and added {len(fresh):,} new ones"],
        changed=True,
    )
    if len(fresh) and missing:
        result.notes.append(f"New cells have 0 for {', '.join(missing)}, not found in the file")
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
    made, dropped = merge(parts, name) if len(parts) > 1 else (parts[0], [])
    if not len(made):
        raise ValueError("There are no cells of these types")
    context.add_samples([made])
    return Result(
        notes=[f"Made {made.name} with {len(made):,} cells", *_left_out(dropped)], changed=True
    )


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
    merged, dropped = merge(samples, new_name(options.name, ()))
    context.add_samples([merged])
    return Result(
        notes=[f"Made {merged.name} with {len(merged):,} cells", *_left_out(dropped)], changed=True
    )


def _left_out(channels: list[str]) -> list[str]:
    if not channels:
        return []
    return [f"Left out channels that some samples do not have: {', '.join(channels)}"]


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
    include_types: Annotated[bool, Field(title="Add a column for each cell type")] = True
    folder: FolderPath


@analysis("Export tables as CSV", EXPORT)
def export(context: Context, options: ExportOptions) -> Result:
    """Save cells or neighbourhoods for use in other software."""
    if not options.channels and not options.cell_types:
        raise ValueError("Choose something to export")
    samples = context.choose(options.samples)
    files: dict[str, tuple[pa.Table, np.ndarray]] = {}
    for i, sample in enumerate(samples):
        context.progress(i / len(samples), f"Preparing {sample.name}")
        table = sample.table(options.data)
        paths = [tuple(c.path) for c in options.cell_types]
        names = [c.name for c in options.channels]
        if isinstance(table, Neighbourhoods):
            fill_missing(sample, table, paths, names, context.progress)
        rows = np.ones(len(table), dtype=np.bool_)
        columns: dict[str, np.ndarray] = {}
        for name in names:
            if name not in table.column_names():
                raise ValueError(f"{sample.name} has no channel called {name}")
            columns[name] = table.column(name)
        if isinstance(table, Neighbourhoods):
            rows &= table.counts > 0
            columns.setdefault(CELL_COUNT, table.counts)
        if options.model:
            if options.model not in table.labels:
                raise ValueError(f"{sample.name} has not been divided using {options.model}")
            columns[options.model] = table.labels[options.model]
            if options.regions.strip():
                rows &= np.isin(table.labels[options.model], numbers_in(options.regions))
        for path in paths:
            if path not in table.gates:
                raise ValueError(f"{sample.name} has no cell type called {'/'.join(path)}")
        if options.include_types or options.data != "cells":
            columns |= {"/".join(p): table.gates[p].astype(np.int64) for p in paths}
        whole = pa.table(columns)
        if options.layout == "One file per cell type" and paths:
            for path in paths:
                name = f"{sample.name} {'_'.join(path)}"
                files[name] = whole, rows & (table.gates[path] > 0)
        else:
            if paths and options.data == "cells":
                rows &= members(sample, options.cell_types)
            kind = {"cells": "", "raster": " raster", "cell": " cell centred"}[options.data]
            files[sample.name + kind] = whole, rows
    folder = Path(options.folder)
    done = []
    for i, (name, (whole, rows)) in enumerate(files.items()):
        context.progress(i / len(files), f"Saving {name}")
        file = free_path(folder, name)
        pa_csv.write_csv(whole.filter(pa.array(rows)), file)
        done.append([file.name, int(rows.sum())])
    return Result(tables=[DataTable("Saved files", ["File", "Rows"], done)])


def free_path(folder: Path, name: str) -> Path:
    """A file name that works on every computer and never replaces an existing file."""
    if not folder.is_dir():
        raise ValueError("Choose a folder to save in")
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip(" .") or "Sample"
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
        path = free_path(Path(options.folder), f"{sample.name} for Prism")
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
    means = np.full((len(samples), len(paths), model.n_clusters), np.nan)
    for i, sample in enumerate(samples):
        table = sample.table(model.data)
        if isinstance(table, Neighbourhoods):
            fill_missing(sample, table, paths, [], context.progress)
        values = np.column_stack([table.gates[p] for p in paths]).astype(np.float64)
        for region in range(model.n_clusters):
            rows = table.labels[model.name] == region + 1
            if rows.any():
                means[i, :, region] = values[rows].mean(axis=0)
    average = pd.DataFrame(np.concatenate(means, axis=1).T)
    region_mean = (
        average.assign(region=np.tile(np.arange(model.n_clusters), len(samples)))
        .groupby("region")
        .mean()
        .to_numpy()
    )
    overall = np.nanmean(region_mean, axis=0)
    fold = region_mean / np.where(overall == 0, np.nan, overall)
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
    return Result(tables=[DataTable("Composition", heading, rows)])
