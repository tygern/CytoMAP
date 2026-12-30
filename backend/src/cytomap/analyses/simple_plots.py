"""Everyday plots of channel values."""

from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from cytomap.analyses import plots
from cytomap.analyses.base import (
    CellType,
    CellTypes,
    Channel,
    ChannelName,
    Context,
    DataChoice,
    DataTable,
    Options,
    Result,
    SampleIds,
    analysis,
    when,
)
from cytomap.analyses.common import (
    NormalisePer,
    average_label,
    blank_undefined,
    features,
    missing_types,
)
from cytomap.analyses.statistics import smooth_rows
from cytomap.core.density import density_2d
from cytomap.core.prepare import IntensityNormalisation, Normalisation
from cytomap.core.sample import DataType, Sample

SECTION = "Plots"


def _series(
    context: Context,
    samples: list[Sample],
    data: DataType,
    cell_types: list[CellType],
    names: list[str],
) -> list[tuple[str, np.ndarray]]:
    """The chosen columns for each cell type in each sample, without undefined rows.

    Neighbourhoods give the average of their cells, because totals mostly show how crowded they are.
    """
    found = []
    for sample in samples:
        own_types = [c for c in cell_types if tuple(c.path) in sample.gates]
        if cell_types and not own_types:
            continue
        prepared = features(
            [sample],
            data,
            own_types,
            [Channel(name=n) for n in names],
            Normalisation.RAW,
            IntensityNormalisation.AVERAGE,
            context,
        )
        values = prepared.values[:, len(own_types) :]
        known = np.isfinite(values).all(axis=1)
        if not cell_types:
            found.append((sample.name, values[known]))
        for i, cell_type in enumerate(own_types):
            member = known & (prepared.values[:, i] > 0)
            found.append((f"{sample.name}, {'/'.join(cell_type.path)}", values[member]))
    return found


class HistogramOptions(Options):
    samples: SampleIds
    data: DataChoice = "cells"
    cell_types: CellTypes = []
    channel: Annotated[ChannelName, Field(title="Channel")]
    bins: Annotated[int, Field(ge=2, le=2000, title="Number of bars")] = 100
    height: Annotated[
        Literal["Number of cells", "Percentage of cells", "Fraction of the tallest"],
        Field(title="Height"),
    ] = "Number of cells"
    scale: Annotated[Literal["Linear", "Log"], Field(title="Channel scale")] = "Linear"


@analysis("Histogram", SECTION)
def histogram(context: Context, options: HistogramOptions) -> Result:
    """Show how the values of a channel are spread."""
    samples = context.choose(options.samples)
    series = _series(context, samples, options.data, options.cell_types, [options.channel])
    values = [v[:, 0] for _, v in series]
    label = average_label(options.channel, options.data)
    height_label: str = options.height
    if options.data != "cells":
        height_label = height_label.replace("cells", "neighbourhoods")
    result = Result(notes=missing_types(samples, options.cell_types))
    if options.scale == "Log":
        if lost := sum(int((v <= 0).sum()) for v in values):
            result.notes.append(f"Left out {lost:,} values that are not above 0")
        values = [np.log10(v[v > 0]) for v in values]
    everything = np.concatenate(values)
    if not len(everything):
        raise ValueError("There are no values to plot")
    edges = np.histogram_bin_edges(everything, options.bins)
    middle = (edges[1:] + edges[:-1]) / 2
    if options.scale == "Log":
        middle = 10**middle
    lines, heights = [], []
    for i, ((name, _), own) in enumerate(zip(series, values, strict=True)):
        height = np.histogram(own, edges)[0].astype(float)
        if options.height == "Percentage of cells":
            height *= 100 / max(len(own), 1)
        elif options.height == "Fraction of the tallest":
            height /= max(float(height.max()), 1)
        heights.append(height)
        lines.append(plots.points(middle, height, name, plots.CATEGORICAL[i % 10], "lines"))
    axis = {
        "title": {"text": label},
        "type": "log" if options.scale == "Log" else "linear",
    }
    result.figures.append(plots.figure(options.channel, lines, axis, height_label))
    rows = np.column_stack([middle, *heights]).tolist()
    table = DataTable("Histogram", [label, *[name for name, _ in series]], rows)
    result.tables.append(table)
    return result


class TrendOptions(Options):
    samples: SampleIds
    data: DataChoice = "cells"
    cell_types: CellTypes = []
    x: Annotated[ChannelName, Field(title="Horizontal axis")]
    y: Annotated[ChannelName, Field(title="Vertical axis")]
    method: Annotated[
        Literal["Moving average", "Gaussian", "Running total"], Field(title="Line")
    ] = "Moving average"
    window: Annotated[
        int,
        Field(
            ge=2,
            title="Smooth over this many rows",
            json_schema_extra=when(method=["Moving average", "Gaussian"]),
        ),
    ] = 100


@analysis("Smoothed trend", SECTION)
def trend(context: Context, options: TrendOptions) -> Result:
    """Draw a smooth line through how one channel changes with another."""
    if options.x == options.y:
        raise ValueError("Choose two different channels")
    samples = context.choose(options.samples)
    traces = []
    result = Result(notes=missing_types(samples, options.cell_types))
    names = [options.x, options.y]
    labels = [average_label(name, options.data) for name in names]
    more: dict[str, Any] = {}
    dotted: dict[str, Any] = {}
    if options.method == "Running total":
        # A total soon outgrows the values that make it up, so they have their own axis.
        right = {"title": {"text": labels[1]}, "overlaying": "y", "side": "right"}
        more["yaxis2"] = {**right, "showgrid": False, "automargin": True}
        dotted["yaxis"] = "y2"
        labels[1] = f"Running total of {labels[1]}"
    for i, (name, values) in enumerate(
        _series(context, samples, options.data, options.cell_types, names)
    ):
        if not len(values):
            result.notes.append(f"{name}: no values")
            continue
        colour = plots.CATEGORICAL[i % 10]
        x, y = values[np.argsort(values[:, 0], kind="stable")].T
        if options.method == "Gaussian":
            line = smooth_rows(y, options.window)
        elif options.method == "Moving average":
            total = np.concatenate([[0], np.cumsum(y)])
            place = np.arange(len(y))
            low = np.maximum(place - options.window // 2, 0)
            high = np.minimum(place + (options.window - 1) // 2 + 1, len(y))
            line = (total[high] - total[low]) / (high - low)
        else:
            line = np.cumsum(y)
        few = plots.thin(len(x), 2000)
        dots = plots.points(
            x[few], y[few], name, colour, opacity=0.25, showlegend=False, hoverinfo="skip", **dotted
        )
        traces.append(dots)
        place = np.unique(np.linspace(0, len(x) - 1, min(len(x), 2000)).astype(int))
        traces.append(plots.points(x[place], line[place], name, colour, "lines"))
        rows = np.column_stack([x[place], line[place]]).tolist()
        result.tables.append(DataTable(name, labels, rows))
    result.figures.append(plots.figure(options.method, traces, *labels, **more))
    return result


class DensityOptions(Options):
    samples: SampleIds
    data: DataChoice = "cells"
    cell_types: CellTypes = []
    x: Annotated[ChannelName, Field(title="Horizontal axis")] = "X"
    y: Annotated[ChannelName, Field(title="Vertical axis")] = "Y"
    style: Annotated[
        Literal["Contours", "Smooth picture", "Number in each square"], Field(title="Style")
    ] = "Contours"


@analysis("Density map", SECTION)
def density(context: Context, options: DensityOptions) -> Result:
    """Show where in the tissue, or in a channel plot, cells are most crowded."""
    if options.x == options.y:
        raise ValueError("Choose two different channels")
    samples = context.choose(options.samples)
    result = Result(notes=missing_types(samples, options.cell_types))
    names = [options.x, options.y]
    labels = [average_label(name, options.data) for name in names]
    rows_are = "cells" if options.data == "cells" else "neighbourhoods"
    for name, values in _series(context, samples, options.data, options.cell_types, names):
        if len(values) < 10:
            result.notes.append(f"{name}: too few {rows_are}")
            continue
        scale = plots.colourscale(plots.SEQUENTIAL)
        if options.style == "Number in each square":
            grid, across, up = np.histogram2d(values[:, 0], values[:, 1], 100)
            grid, across, up = grid.T, (across[1:] + across[:-1]) / 2, (up[1:] + up[:-1]) / 2
            label = rows_are.capitalize()
        else:
            grid, across, up = density_2d(values[:, 0], values[:, 1])
            # Colour by the share of cells in less crowded places, so that detail shows throughout.
            order = np.argsort(grid, axis=None)
            rank = np.empty(grid.size)
            rank[order] = 100 * np.cumsum(grid.ravel()[order]) / grid.sum()
            grid, label = rank.reshape(grid.shape), f"% of {rows_are} in less crowded places"
        trace = {
            "type": "contour" if options.style == "Contours" else "heatmap",
            "x": across,
            "y": up,
            "z": grid,
            "colorscale": scale,
            "colorbar": {"title": {"text": label, "side": "right"}},
        }
        if options.style == "Contours":
            trace["contours"] = {"start": 10, "end": 90, "size": 10}
            trace["line"] = {"width": 0.5}
        square: dict[str, object] = {"title": {"text": labels[1]}}
        if set(names) == {"X", "Y"}:
            square["scaleanchor"] = "x"
        result.figures.append(plots.figure(name, [trace], labels[0], square))
    return result


class NormalisedMapOptions(Options):
    samples: SampleIds
    cell_types: CellTypes
    counts: Annotated[Normalisation, Field(title="Values")] = Normalisation.RAW
    normalise_per: NormalisePer = "Sample"


@analysis("Cells per neighbourhood", SECTION)
def cells_per_neighbourhood(context: Context, options: NormalisedMapOptions) -> Result:
    """Picture how many cells of each type are around each point of a raster scan.

    Thick samples show the average of the neighbourhoods above each other.
    """
    if not options.cell_types:
        raise ValueError("Choose at least one cell type")
    samples = context.choose(options.samples)
    counts = options.counts
    if counts == Normalisation.COMPOSITION_AND_DENSITY:
        counts = Normalisation.COMPOSITION
    data = features(
        samples,
        "raster",
        options.cell_types,
        [],
        counts,
        IntensityNormalisation.SUM,
        context,
        options.normalise_per,
    )
    result = Result()
    blank_undefined(
        data,
        options.cell_types,
        [],
        counts,
        IntensityNormalisation.SUM,
        options.normalise_per,
        samples,
        result.notes,
    )
    for i, sample in enumerate(samples):
        table = sample.table("raster")
        across, column = np.unique(table.channels["X"], return_inverse=True)
        up, row = np.unique(table.channels["Y"], return_inverse=True)
        values = data.values[data.sample_of_row == i]
        deep = len(np.unique(table.channels["Z"])) > 1
        label = f"{counts} (average over depth)" if deep else str(counts)
        for t, name in enumerate(data.names):
            place = row * len(across) + column
            known = np.isfinite(values[:, t])
            total = np.bincount(place[known], values[known, t], len(up) * len(across))
            number = np.bincount(place[known], minlength=len(total))
            grid = np.where(number > 0, total / np.maximum(number, 1), np.nan)
            grid = grid.reshape(len(up), len(across))
            trace = {
                "type": "heatmap",
                "x": across,
                "y": up,
                "z": grid,
                "colorscale": plots.colourscale(plots.SEQUENTIAL),
                "colorbar": {"title": {"text": label, "side": "right"}},
            }
            square = {"title": {"text": "Y"}, "scaleanchor": "x"}
            result.figures.append(plots.figure(f"{sample.name}: {name}", [trace], "X", square))
    return result
