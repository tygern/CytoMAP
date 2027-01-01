"""Compare cell types, channels and samples."""

import re
import warnings
from functools import lru_cache
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field
from scipy import stats
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.signal import fftconvolve
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

from cytomap.analyses import plots
from cytomap.analyses.base import (
    CellType,
    CellTypes,
    Channel,
    ChannelName,
    Channels,
    Context,
    DataChoice,
    DataTable,
    Figure,
    GroupedCellTypes,
    ModelName,
    Options,
    Result,
    SampleIds,
    WeightedCellTypes,
    WeightedChannels,
    analysis,
    when,
    widget,
)
from cytomap.analyses.common import (
    ASSIGNED,
    COVERAGE,
    Layout,
    NormalisePer,
    RegionGroups,
    SampleHandling,
    Scale,
    average_label,
    blank_undefined,
    can_log,
    cell_type_groups,
    chosen_regions,
    coverage,
    coverage_note,
    features,
    find_regions,
    log,
    members,
    missing_types,
    region_groups,
    region_names,
    rows_with,
    sample_groups,
    value_label,
)
from cytomap.analyses.spatial import OptionalModel, add_differences
from cytomap.core.model import Model
from cytomap.core.prepare import IntensityNormalisation, Normalisation, Prepared, unvarying
from cytomap.core.sample import DataType, Sample
from cytomap.core.surfaces import tissue_size

SECTION = "Statistics"
VIOLIN_LIMIT = 20_000
NARROW = 50
POINTS = 2000
"""The most positions along a pseudospace line that are shown."""
"""Tissue less wide than this many micrometres was probably measured in millimetres."""
EXACT_ROWS = 9
"""Every order of this many rows can be tried: 362,880 of them. MATLAB has a similar limit."""
CellValues = Annotated[IntensityNormalisation, Field(title="Channel values")]


class CellularityOptions(Options):
    samples: SampleIds
    cell_types: CellTypes
    show: Annotated[Literal["Number of cells", "Percentage of cells"], Field(title="Values")] = (
        "Number of cells"
    )
    percent_of: Annotated[
        Literal["Chosen cell types", "All cells", "Parent cell type"],
        Field(title="Percentage of", json_schema_extra=when(show="Percentage of cells")),
    ] = "Chosen cell types"
    divide_by: Annotated[
        Literal["Nothing", "Median of samples", "Mean of samples", "Imaged area or volume"],
        Field(title="Divide by"),
    ] = "Nothing"
    heatmap: Annotated[bool, Field(title="Heatmap")] = True
    boxes: Annotated[bool, Field(title="Box plot")] = False
    stacked: Annotated[bool, Field(title="Stacked bars")] = False
    by_group: Annotated[bool, Field(title="Box plots by sample group")] = False


@analysis("Cellularity", SECTION)
def cellularity(context: Context, options: CellularityOptions) -> Result:
    """Compare how many cells of each type there are in each sample."""
    if not options.cell_types:
        raise ValueError("Choose at least one cell type")
    samples = sorted(context.choose(options.samples), key=lambda s: s.group)
    names = ["/".join(c.path) for c in options.cell_types]
    counts = np.empty((len(samples), len(names)))
    whole = np.ones_like(counts)
    notes = missing_types(samples, options.cell_types)
    several = 0
    for s, sample in enumerate(samples):
        flags = _flags(sample, options.cell_types)
        several += int((np.sum([f for f in flags if f is not None], axis=0) > 1).sum())
        counts[s] = [np.nan if flag is None else flag.sum() for flag in flags]
        if options.percent_of == "Chosen cell types":
            present = [flag for flag in flags if flag is not None]
            whole[s] = np.any(present, axis=0).sum() if present else np.nan
        elif options.percent_of == "All cells":
            whole[s] = len(sample)
        else:
            whole[s] = [
                sample.gates[path].sum()
                if (path := tuple(c.path[:-1])) in sample.gates
                else len(sample)
                for c in options.cell_types
            ]
    label: str = options.show
    values = counts
    if options.show == "Percentage of cells":
        values = 100 * counts / np.where(whole == 0, np.nan, whole)
    result = Result(notes=notes)
    columns = ["Sample", "Group", *names]
    if options.divide_by == "Imaged area or volume":
        sizes, flat = [], set()
        for s, sample in enumerate(samples):
            context.progress(s / len(samples), f"Measuring {sample.name}")
            points = sample.positions()
            points = points[np.isfinite(points).all(axis=1)]
            if not len(points):
                raise ValueError(f"{sample.name} has no cells with a position")
            dimensions = 3 if np.ptp(points[:, 2]) > 0 else 2
            flat.add(dimensions)
            size = tissue_size(points[:, :dimensions])
            sizes.append(size * (sample.microns / 1000) ** dimensions)
            width = float(np.ptp(points[:, :2], axis=0).max())
            if sample.microns == 1 and width < NARROW:
                notes.append(
                    f"{sample.name} is only {width:.3g} wide, and was measured as if its positions "
                    "are in micrometres. If they are in millimetres, set its scale to 1000 "
                    "micrometres in each unit, or its size and these values will be wrong"
                )
        if len(flat) > 1:
            raise ValueError("Some samples are 2D and others 3D, so their sizes cannot be compared")
        unit = "mm³" if flat == {3} else "mm²"
        values = values / np.array(sizes)[:, None]
        label += f" per {unit}"
        result.tables.append(
            DataTable(
                "Imaged size",
                ["Sample", f"Size ({unit})"],
                [[s.name, size] for s, size in zip(samples, sizes, strict=True)],
            )
        )
    elif options.divide_by != "Nothing":
        middle = np.nanmedian if options.divide_by.startswith("Median") else np.nanmean
        average = middle(values, axis=0)
        values = values / np.where(average == 0, np.nan, average)
        label += f" ÷ {options.divide_by.lower()}"

    axis = {**plots.ticks(names), "tickangle": 45}
    sample_names = [s.name for s in samples]
    if options.heatmap:
        figure = plots.heatmap(
            label, log(values.T), sample_names, names, label="log(value)", show_values=False
        )
        trace = figure["data"][0]
        trace["text"] = [["" if np.isnan(v) else f"{v:.4g}" for v in row] for row in values.T]
        trace["texttemplate"] = "%{text}"
        trace["hovertemplate"] = "%{customdata}: %{text}<extra></extra>"
        result.figures.append(figure)
    if options.boxes:
        traces = []
        if len(samples) > 1:
            traces += [plots.box(values[:, t], t, "") for t in range(len(names))]
        traces += [
            plots.points(
                list(range(len(names))),
                values[s],
                sample.name,
                marker={"symbol": plots.MARKERS[(sample.group - 1) % len(plots.MARKERS)]},
            )
            for s, sample in enumerate(samples)
        ]
        result.figures.append(plots.figure(label, traces, axis, label))
    if options.stacked:
        bars = [
            {
                "type": "bar",
                "x": sample_names,
                "y": values[:, t],
                "name": name,
                "marker": {"color": plots.CATEGORICAL[t % len(plots.CATEGORICAL)]},
            }
            for t, name in enumerate(names)
        ]
        # Only parts of one whole can be stacked.
        apart = []
        if several:
            apart.append(f"{several:,} cells are of more than one of these types")
        if (
            options.show == "Percentage of cells"
            and options.percent_of == "Parent cell type"
            and len({tuple(c.path[:-1]) for c in options.cell_types}) > 1
        ):
            apart.append("the percentages are of different parents")
        if options.divide_by in ("Median of samples", "Mean of samples"):
            apart.append("each type was divided by its own average")
        if apart:
            result.notes.append(
                f"Drew the bars side by side, not stacked, because {' and '.join(apart)}. Together "
                "they do not add up to a total"
            )
        mode = "group" if apart else "stack"
        result.figures.append(plots.figure(label, bars, "", label, barmode=mode))
    if options.by_group:
        groups = np.array([s.group for s in samples])
        for t, name in enumerate(names):
            result.figures.append(by_group(name, values[:, t], groups, sample_names, label))
    rows = [[s.name, s.group, *values[i].tolist()] for i, s in enumerate(samples)]
    result.tables.insert(0, DataTable(label, columns, rows))
    return result


def _flags(sample: Sample, cell_types: list[CellType]) -> list[np.ndarray | None]:
    """Which cells are of each type, or None if this sample does not have it."""
    return [members(sample, [c]) if tuple(c.path) in sample.gates else None for c in cell_types]


def by_group(
    title: str, values: np.ndarray, groups: np.ndarray, names: list[str], label: str
) -> Figure:
    """One point per sample, with a box for each group that has several."""
    numbers = np.unique(groups)
    place = np.searchsorted(numbers, groups)
    traces = [
        plots.box(values[groups == g], i, "")
        for i, g in enumerate(numbers)
        if (groups == g).sum() > 1
    ]
    traces += [
        plots.points([p], [v], n, marker={"size": 9})
        for p, v, n in zip(place.tolist(), values, names, strict=True)
    ]
    axis = {**plots.ticks([str(g) for g in numbers]), "title": {"text": "Sample group"}}
    axis["range"] = [-0.7, len(numbers) - 0.3]
    return plots.figure(title, traces, axis, {"title": {"text": label}, "rangemode": "tozero"})


class CompareOptions(Options):
    samples: SampleIds
    data: DataChoice = "cells"
    cell_types: GroupedCellTypes
    channels: WeightedChannels
    values: CellValues = IntensityNormalisation.SUM
    normalise_per: NormalisePer = "Sample"
    show: Annotated[
        Literal["Average of each sample", "Every cell, as violins", "Every cell, as boxes"],
        Field(title="Plot"),
    ] = "Every cell, as boxes"


@analysis("Compare channels between cell types", SECTION)
def compare(context: Context, options: CompareOptions) -> Result:
    """Draw box or violin plots of channel intensity for each cell type."""
    samples = context.choose(options.samples)
    groups = cell_type_groups(options.cell_types)
    if not groups or not options.channels:
        raise ValueError("Choose at least one cell type and one channel")
    columns = [c.name for c in options.channels]
    rows, masks = _members(context, samples, options.data, groups)
    result = Result(notes=missing_types(samples, options.cell_types))
    data = _channel_values(context, samples, rows, options, result.notes)
    owner = data.sample_of_row
    names = [name for name, _ in groups]
    axis = {**plots.ticks(names), "tickangle": 45}
    summary = []
    for c, channel in enumerate(columns):
        traces = []
        for g, member in enumerate(masks):
            column, sample_of_row = data.values[member, c], owner[member]
            averages = np.array(
                [_mean(column[sample_of_row == s]) for s in range(len(samples))], dtype=float
            )
            colour = plots.CATEGORICAL[g % len(plots.CATEGORICAL)]
            if options.show == "Average of each sample":
                if len(samples) > 1:
                    traces.append(plots.box(averages, g, names[g], colour))
                traces += [
                    plots.points(
                        [g], [average], s.name, plots.CATEGORICAL[i % 10], showlegend=g == 0
                    )
                    for i, (s, average) in enumerate(zip(samples, averages, strict=True))
                ]
            elif options.show == "Every cell, as boxes":
                traces.append(plots.box(column, g, names[g], colour))
            else:
                known = column[np.isfinite(column)]
                # The outline can come from some of the rows, but the box describes all of them.
                traces.append(
                    {
                        "type": "violin",
                        "x0": g,
                        "y": known[plots.thin(len(known), VIOLIN_LIMIT)],
                        "name": names[g],
                        "points": False,
                        "hoverinfo": "skip",
                        "spanmode": "hard",
                        "line": {"color": colour},
                    }
                )
                traces.append({**plots.box(column, g, names[g], "#444444"), "width": 0.1})
            for i, sample in enumerate(samples):
                own = column[sample_of_row == i]
                own = own[np.isfinite(own)]
                quarter = plots.quartiles(own) if len(own) else [None] * 3
                summary.append(
                    [channel, names[g], sample.name, sample.group, len(own), averages[i], *quarter]
                )
        label = value_label(channel, options.values, options.data)
        result.figures.append(plots.figure(channel, traces, axis, label))
    heading = ["Channel", "Cell type", "Sample", "Group", "Rows", "Mean", "25%", "Median", "75%"]
    result.tables.append(DataTable("Summary", heading, summary))
    result.notes.append(plots.QUARTILE_NOTE)
    return result


def _members(
    context: Context,
    samples: list[Sample],
    data: DataType,
    groups: list[tuple[str, list[CellType]]],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The rows to use in each sample, and which of those are in each group."""
    each = [rows_with(context, samples, data, types) for _, types in groups]
    rows = [np.any(flags, axis=0) for flags in zip(*each, strict=True)]
    masks = [np.concatenate([f[r] for f, r in zip(flags, rows, strict=True)]) for flags in each]
    return rows, masks


def _channel_values(
    context: Context,
    samples: list[Sample],
    rows: list[np.ndarray],
    options: "CompareOptions | BinnedOptions",
    notes: list[str],
) -> Prepared:
    """Normalised over every chosen row together, so that cell types can be compared."""
    data = features(
        samples,
        options.data,
        [],
        options.channels,
        Normalisation.RAW,
        options.values,
        context,
        options.normalise_per,
        rows=rows,
    )
    raw, per = Normalisation.RAW, options.normalise_per
    blank_undefined(data, [], options.channels, raw, options.values, per, samples, notes)
    return data


def _mean(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else float("nan")


class CellHeatmapOptions(Options):
    samples: SampleIds
    model: Annotated[OptionalModel, Field(title="Compare clusters or regions of")] = ""
    """Leave blank to compare cell types."""
    cell_types: CellTypes = []
    channels: Channels
    values: CellValues = IntensityNormalisation.SUM
    normalise_per: NormalisePer = "Sample"
    layout: Layout = "One per sample"
    scale: Scale = "Linear"


@analysis("Channel heatmap", SECTION)
def cell_heatmap(context: Context, options: CellHeatmapOptions) -> Result:
    """Show the average intensity of each channel in each cell type, cluster or region."""
    if not options.channels:
        raise ValueError("Choose at least one channel")
    samples = context.choose(options.samples)
    if not options.model and not options.cell_types:
        raise ValueError("Choose cell types to compare, or a set of clusters or regions")
    result = Result()
    if options.model:
        model = context.model(options.model)
        samples, result.notes = _divided(samples, model)
    result.notes += missing_types(samples, options.cell_types)
    data = features(
        samples,
        "cells",
        options.cell_types,
        options.channels,
        Normalisation.RAW,
        options.values,
        context,
        options.normalise_per,
        drop_empty=bool(options.cell_types),
        allow_missing=True,
    )
    blank_undefined(
        data,
        options.cell_types,
        options.channels,
        Normalisation.RAW,
        options.values,
        options.normalise_per,
        samples,
        result.notes,
    )
    values = data.values[:, len(options.cell_types) :]
    logged = options.scale == "Log" and can_log([str(options.values)], result.notes)
    if logged:
        if lost := int((values <= 0).sum()):
            result.notes.append(
                f"Averages of logarithms leave out {lost:,} values that are not above 0"
            )
        values = log(values)
    if options.model:
        labels = np.concatenate(
            [
                s.labels[model.name][data.row_in_sample[data.sample_of_row == i]]
                for i, s in enumerate(samples)
            ]
        )
        if not labels.any():
            raise ValueError(f"None of these cells have been divided using {model.name}")
        flags = np.column_stack([labels == r for r in range(1, model.n_clusters + 1)])
        names = model.names
    else:
        flags = data.values[:, : len(options.cell_types)] > 0
        names = ["/".join(c.path) for c in options.cell_types]
    columns = [c.name for c in options.channels]
    # Cells of other types, or outside every region, are not part of the total.
    share = "% of cells in these" if options.model else "% of the chosen cells"
    how = "All samples together" if options.layout == "All samples together" else "Each sample"
    for title, indices in sample_groups(samples, how):
        rows = np.isin(data.sample_of_row, indices)
        total = max(int(flags[rows].any(axis=1).sum()), 1)
        means = np.array(
            [[_mean(values[rows & flag, c]) for c in range(len(columns))] for flag in flags.T]
        )
        percent = 100 * flags[rows].sum(axis=0) / int(total)
        centred = options.values == IntensityNormalisation.STANDARDISED
        label = f"log({options.values})" if logged else str(options.values)
        rows_named = [f"{name} ({p:.1f}%)" for name, p in zip(names, percent, strict=True)]
        result.figures.append(
            plots.heatmap(
                title,
                means,
                columns,
                rows_named,
                label=label,
                centre=0 if centred else None,
                y=share,
            )
        )
        table = np.column_stack([percent, means])
        result.tables.append(plots.matrix_table(title, table, [share, *columns], names))
    return result


def _divided(samples: list[Sample], model: Model) -> tuple[list[Sample], list[str]]:
    """Samples whose cells have been divided using the model, and a note about the others."""
    found = [s for s in samples if model.name in s.labels]
    if not found:
        raise ValueError(f"None of the chosen samples have been divided using {model.name}")
    skipped = [s.name for s in samples if model.name not in s.labels]
    return found, [f"Left out samples without {model.name}: {', '.join(skipped)}"] * bool(skipped)


class BinnedOptions(Options):
    samples: SampleIds
    data: DataChoice = "cells"
    cell_types: GroupedCellTypes
    x: Annotated[ChannelName, Field(title="Along")]
    """Such as the distance to a surface."""
    channels: WeightedChannels = []
    count_cells: Annotated[bool, Field(title="Also plot the number of cells")] = True
    fit: Annotated[
        bool,
        Field(
            title="Fit two peaks to the number of cells", json_schema_extra=when(count_cells=True)
        ),
    ] = False
    values: CellValues = IntensityNormalisation.SUM
    normalise_per: NormalisePer = "Sample"
    start: Annotated[float, Field(title="From")] = 0
    stop: Annotated[float, Field(title="To")] = 100
    bins: Annotated[int, Field(ge=2, le=1000, title="Number of bins")] = 20
    show_cells: Annotated[bool, Field(title="Draw individual cells")] = True


@analysis("Values along a channel or distance", SECTION)
def binned(context: Context, options: BinnedOptions) -> Result:
    """Average channels in steps along another, such as intensity against distance."""
    if options.stop <= options.start:
        raise ValueError("The end must be more than the start")
    if not options.channels and not options.count_cells:
        raise ValueError("Choose something to plot")
    samples = context.choose(options.samples)
    edges = np.linspace(options.start, options.stop, options.bins + 1)
    middle = (edges[:-1] + edges[1:]) / 2
    figures: dict[str, list[dict[str, Any]]] = {c.name: [] for c in options.channels}
    counted: list[dict[str, Any]] = []
    rows, fits = [], list[list[Any]]()
    series = 0
    groups = cell_type_groups(options.cell_types) or [("All cells", [])]
    chosen, masks = _members(context, samples, options.data, groups)
    result = Result(notes=missing_types(samples, options.cell_types))
    if options.channels:
        values = _channel_values(context, samples, chosen, options, result.notes).values
    # A position is for one cell, so neighbourhoods use the average of theirs.
    along = features(
        samples,
        options.data,
        [],
        [Channel(name=options.x)],
        Normalisation.RAW,
        IntensityNormalisation.AVERAGE,
        context,
        rows=chosen,
    )
    for (group, _), member in zip(groups, masks, strict=True):
        for s, sample in enumerate(samples):
            colour = plots.CATEGORICAL[series % len(plots.CATEGORICAL)]
            series += 1
            name = f"{group}, {sample.name}"
            own = member & (along.sample_of_row == s)
            x = along.values[own, 0]
            place = np.where(
                x == options.stop, options.bins - 1, np.searchsorted(edges, x, "right") - 1
            )
            used = (place >= 0) & (place < options.bins)
            count = np.bincount(place[used], minlength=options.bins)
            means = []
            for c, channel in enumerate(options.channels):
                y = values[own, c]
                good = used & np.isfinite(y)
                n = np.bincount(place[good], minlength=options.bins)
                total = np.bincount(place[good], y[good], options.bins)
                mean = np.where(n, total / np.maximum(n, 1), np.nan)
                means.append(mean)
                if options.show_cells:
                    few = np.flatnonzero(used)
                    few = few[plots.thin(len(few), 1000)]
                    figures[channel.name].append(
                        plots.points(
                            x[few],
                            y[few],
                            name,
                            colour,
                            opacity=0.25,
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )
                figures[channel.name].append(
                    plots.points(middle, mean, name, colour, "lines+markers")
                )
            counted.append(plots.points(middle, count, name, colour, "lines+markers"))
            if options.fit:
                fitted = _two_peaks(middle, count.astype(float))
                if fitted is None:
                    fits.append([name, *[None] * 7])
                else:
                    settings, quality = fitted
                    fits.append([name, *settings, quality])
                    smooth = np.linspace(middle[0], middle[-1], 400)
                    first = (
                        settings[1]
                        * smooth
                        * np.exp(-(((smooth - settings[0]) / settings[2]) ** 2))
                    )
                    second = settings[3] * np.exp(-(((smooth - settings[4]) / settings[5]) ** 2))
                    for part, dash in ((first + second, "solid"), (first, "dot"), (second, "dash")):
                        line = {"color": colour, "dash": dash}
                        counted.append(
                            plots.points(
                                smooth, part, name, mode="lines", line=line, showlegend=False
                            )
                        )
            for b in range(options.bins):
                rows.append([group, sample.name, middle[b], int(count[b]), *[m[b] for m in means]])
    x_label = average_label(options.x, options.data)
    for channel_name, traces in figures.items():
        label = value_label(channel_name, options.values, options.data)
        result.figures.append(plots.figure(channel_name, traces, x_label, label))
    if options.count_cells:
        what = "cells" if options.data == "cells" else "neighbourhoods"
        result.figures.append(
            plots.figure(f"Number of {what}", counted, x_label, f"Number of {what}")
        )
    begin = ["Cell type", "Sample", options.x, "Number"]
    heading = begin + [f"{name} (average)" if name in begin else name for name in figures]
    result.tables.append(DataTable("Bins", heading, rows))
    if options.fit:
        heading = ["Series", "p0", "p1", "p2", "p3", "p4", "p5", "R²"]
        result.tables.append(
            DataTable("Fit: p1·x·exp(-((x-p0)/p2)²) + p3·exp(-((x-p4)/p5)²)", heading, fits)
        )
    return result


def _two_peaks(x: np.ndarray, y: np.ndarray) -> tuple[list[float], float] | None:
    if len(x) < 7 or not y.any():
        return None

    def curve(x: np.ndarray, *p: float) -> np.ndarray:
        rise = p[1] * x * np.exp(-(((x - p[0]) / p[2]) ** 2))
        return rise + p[3] * np.exp(-(((x - p[4]) / p[5]) ** 2))

    top, at, width = y.max(), x[y.argmax()], float(np.ptp(x)) / 10
    # The tallest could be either peak. The first start is MATLAB's only one, which takes it to be
    # the first peak, and usually goes wrong if it is the second.
    starts = [
        [0.8 * at, top, 5, 0.9 * top, 1.5 * at, 50],
        [0.8 * at, top / max(abs(at), 1e-9), width, 0.5 * top, 2 * at, width],
        [at / 3, top / max(abs(at), 1e-9), width, top, at, width],
    ]
    found, left = None, np.inf
    for start in starts:
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                fitted = curve_fit(curve, x, y, start, maxfev=10_000)[0]
                off = float(((y - curve(x, *fitted)) ** 2).sum())
        except (RuntimeError, ValueError):
            continue
        if off < left:
            found, left = fitted, off
    if found is None:
        return None
    spread = ((y - y.mean()) ** 2).sum()
    return found.tolist(), float(1 - left / spread) if spread else 1.0


class TreeOptions(Options):
    samples: SampleIds
    cell_types: GroupedCellTypes
    channels: Channels
    normalise_per: NormalisePer = "Sample"
    depth: Annotated[int, Field(ge=1, le=30, title="Most questions in a row")] = 6


@analysis("Which channels separate cell types", SECTION)
def tree(context: Context, options: TreeOptions) -> Result:
    """Fit a decision tree that tells cell types apart, and show which channels it relied on.

    Cells of several chosen types are treated as the last of them.
    """
    groups = cell_type_groups(options.cell_types)
    if len(groups) < 2 or not options.channels:
        raise ValueError("Choose at least two cell types, and one channel")
    samples = context.choose(options.samples)
    paths = dict.fromkeys(tuple(c.path) for _, types in groups for c in types)
    flat = [CellType(path=list(path)) for path in paths]
    place = {path: i for i, path in enumerate(paths)}
    data = features(
        samples,
        "cells",
        flat,
        options.channels,
        Normalisation.RAW,
        IntensityNormalisation.STANDARDISED,
        context,
        options.normalise_per,
        drop_empty=True,
        allow_missing=True,
    )
    flags, values = data.values[:, : len(flat)], data.values[:, len(flat) :]
    kind = np.empty(len(values), dtype=np.int64)
    for number, (_, types) in enumerate(groups):
        kind[flags[:, [place[tuple(c.path)] for c in types]].any(axis=1)] = number
    usable = np.isfinite(values).all(axis=1)
    values, kind = values[usable], kind[usable]
    counts = np.bincount(kind, minlength=len(groups))
    if (counts > 0).sum() < 2:
        raise ValueError("These cell types are the same cells, so there is nothing to separate")
    context.progress(0.3, "Fitting the tree")
    classifier = DecisionTreeClassifier(
        min_samples_split=10, max_depth=options.depth, random_state=1
    )
    fitted = classifier.fit(values, kind)
    branches = max(int((fitted.tree_.children_left >= 0).sum()), 1)
    importance = fitted.tree_.compute_feature_importances(normalize=False) / branches
    names = [c.name for c in options.channels]
    result = Result(notes=missing_types(samples, options.cell_types))
    axis = {**plots.ticks(names), "autorange": "reversed"}
    bars = [{"type": "bar", "orientation": "h", "x": importance, "y": list(range(len(names)))}]
    result.figures.append(plots.figure("Importance of each channel", bars, "Importance", axis))
    titles = [name for name, _ in groups]
    result.figures.append(_tree_figure(fitted, names, titles))
    result.tables.append(
        DataTable(
            "Importance", ["Channel", "Importance"], list(zip(names, importance, strict=True))
        )
    )
    folds = min(10, int(counts[counts > 0].min()))
    if folds >= 2:
        context.progress(0.6, "Testing the tree on cells it has not seen")
        accuracy = cross_val_score(classifier, values, kind, cv=int(folds)).mean()
        usual = float(counts.max() / counts.sum())
        result.notes.append(
            f"The tree is right for {accuracy:.1%} of cells it has not seen. Always answering "
            f"{titles[int(counts.argmax())]} would be right for {usual:.1%}"
        )
    return result


def _tree_figure(classifier: DecisionTreeClassifier, names: list[str], titles: list[str]) -> Figure:
    """Draw the first few levels, which matter most and still fit on a screen."""
    nodes = classifier.tree_
    lines: list[dict[str, Any]] = []
    x, y, text, hover, colours = [], [], [], [], []

    def draw(node: int, left: float, right: float, depth: int) -> float:
        middle = (left + right) / 2
        kind = int(classifier.classes_[nodes.value[node][0].argmax()])
        ends = nodes.children_left[node] < 0
        x.append(middle)
        y.append(-depth)
        colours.append(plots.CATEGORICAL[kind % len(plots.CATEGORICAL)])
        if ends or depth == 4:
            text.append(titles[kind])
        else:
            text.append(f"{names[nodes.feature[node]]} ≤ {nodes.threshold[node]:.2f}?")
        share = nodes.value[node][0].max()
        hover.append(f"{nodes.n_node_samples[node]:,} cells, {share:.0%} {titles[kind]}")
        if not ends and depth < 4:
            for child, low, high, answer in (
                (nodes.children_left[node], left, middle, "yes"),
                (nodes.children_right[node], middle, right, "no"),
            ):
                at = draw(int(child), low, high, depth + 1)
                line = {"color": "#bbbbbb"}
                lines.append(
                    plots.points(
                        [middle, (middle + at) / 2, at],
                        [-depth, -depth - 0.5, -depth - 1],
                        answer,
                        mode="lines+text",
                        text=["", answer, ""],
                        line=line,
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )
        return middle

    draw(0, 0.0, 1.0, 0)
    dots = plots.points(
        x,
        y,
        "",
        mode="markers+text",
        text=text,
        textposition="top center",
        customdata=hover,
        hovertemplate="%{customdata}<extra></extra>",
        marker={"size": 14, "color": colours},
        showlegend=False,
    )
    return plots.figure(
        "Decision tree: values are standard deviations from the mean",
        [*lines, dots],
        {"visible": False},
        {"visible": False},
    )


class RegionCellsOptions(Options):
    samples: SampleIds
    model: ModelName
    regions: Annotated[str, Field(title="Regions to count together")] = ""
    """Such as 1, 3-5. Blank means all of them, and 0 means cells outside every region."""
    cell_types: CellTypes
    show: Annotated[
        Literal["Number of cells", "Percentage of each cell type"], Field(title="Values")
    ] = "Percentage of each cell type"
    scale: Scale = "Linear"


@analysis("Cells in regions, by sample group", SECTION)
def cells_in_regions(context: Context, options: RegionCellsOptions) -> Result:
    """Compare how many cells of each type are found in the chosen regions."""
    if not options.cell_types:
        raise ValueError("Choose at least one cell type")
    model = context.model(options.model)
    samples, notes = _divided(context.choose(options.samples), model)
    notes += missing_types(samples, options.cell_types)
    wanted = chosen_regions(options.regions, model, allow_outside=True)
    title = region_names(wanted, model)
    groups = np.array([s.group for s in samples])
    result = Result(notes=notes)
    rows = []
    for cell_type in options.cell_types:
        name = "/".join(cell_type.path)
        flags = [_flags(s, [cell_type])[0] for s in samples]
        total = np.array([np.nan if f is None else f.sum() for f in flags], dtype=float)
        found = np.array(
            [
                np.nan if f is None else (f & np.isin(s.labels[model.name], wanted)).sum()
                for f, s in zip(flags, samples, strict=True)
            ],
            dtype=float,
        )
        percent = 100 * found / np.where(total == 0, np.nan, total)
        values = found if options.show == "Number of cells" else percent
        figure = by_group(
            f"{name} in {title}", values, groups, [s.name for s in samples], options.show
        )
        if options.scale == "Log":
            figure["layout"]["yaxis"] = {"title": {"text": options.show}, "type": "log"}
        result.figures.append(figure)
        for i, s in enumerate(samples):
            rows.append([s.name, s.group, name, total[i], found[i], percent[i]])
    heading = ["Sample", "Group", "Cell type", "Cells", "In these regions", "% in these regions"]
    result.tables.append(DataTable("Cells in regions", heading, rows))
    return result


class PrevalenceOptions(Options):
    samples: SampleIds
    model: ModelName
    regions: Annotated[str, Field(title="Regions")] = ""
    """Such as 1, 3-5. Blank means all of them."""
    divide_by: Annotated[str, Field(title="Divide by these regions")] = ""
    """Compares the ratio of two sets of regions. Leave blank to skip."""
    separately: Annotated[bool, Field(title="Also plot each region separately")] = True


@analysis("Region prevalence against sample values", SECTION)
def prevalence(context: Context, options: PrevalenceOptions) -> Result:
    """Compare how common regions are with each sample's group and value, such as tumour growth.

    Set each sample's group and value in the sample table. Each sample counts once. p-values
    are not corrected for making several comparisons.
    """
    found = find_regions(context, options.samples, options.model)
    model = found.model
    wanted = chosen_regions(options.regions, model)
    inside = np.array(
        [
            np.bincount(labels, minlength=model.n_clusters + 1)[1 : model.n_clusters + 1]
            for labels in found.labels
        ]
    )
    assigned = inside.sum(axis=1).astype(float)
    assigned[assigned == 0] = np.nan
    share = 100 * inside / assigned[:, None]
    groups = np.array([s.group for s in found.samples])
    value = np.array(
        [np.nan if s.annotation is None else s.annotation for s in found.samples], dtype=float
    )
    names = [s.name for s in found.samples]

    def add_up(regions: list[int]) -> np.ndarray:
        # Adding counts, not percentages, so that rounding cannot make equal samples differ.
        return np.asarray(inside[:, [r - 1 for r in regions]].sum(axis=1))

    def percent(regions: list[int]) -> np.ndarray:
        return np.asarray(100 * add_up(regions) / assigned)

    compared = []
    if options.separately and len(wanted) > 1:
        compared += [(model.names[r - 1], percent([r]), ASSIGNED) for r in wanted]
    together = region_names(wanted, model)
    compared.append((together, percent(wanted), ASSIGNED))
    if options.divide_by.strip():
        below = chosen_regions(options.divide_by, model)
        bottom = add_up(below)
        title = region_names(below, model)
        compared.append((title, percent(below), ASSIGNED))
        ratio = add_up(wanted) / np.where(bottom == 0, np.nan, bottom)
        compared.append((f"({together}) ÷ ({title})", ratio, "Ratio"))

    result = Result(notes=found.notes)
    result.notes.append(coverage_note(found))
    rows = []
    if none := [n for n, s in zip(names, share, strict=True) if np.isnan(s).all()]:
        result.notes.append(f"No rows are in any region in {', '.join(none)}, so left out")
    valued = np.isfinite(value)
    if without := [n for n, v in zip(names, valued, strict=True) if not v]:
        result.notes.append(
            f"Left out of the correlations, because they have no value: {', '.join(without)}"
        )
    if valued.any() and np.ptp(value[valued]) == 0:
        result.notes.append("Every sample has the same value, so there is nothing to correlate")
    for title, values, label in compared:
        result.figures.append(by_group(title, values, groups, names, label))
        if undefined := int((~np.isfinite(values) & np.isfinite(share).all(axis=1)).sum()):
            result.notes.append(
                f"{title}: left out {undefined} samples that have none of the regions to divide by"
            )
        known = np.isfinite(values) & valued
        r = p = np.nan
        if known.sum() > 2 and not unvarying(np.column_stack([value, values])[known]).any():
            r, p = stats.pearsonr(value[known], values[known])
            slope, start = np.polyfit(value[known], values[known], 1)
            ends = np.array([value[known].min(), value[known].max()])
            dots = plots.points(
                value,
                values,
                "Samples",
                "#24588c",
                "markers+text",
                text=names,
                textposition="top center",
            )
            line = plots.points(ends, slope * ends + start, "Fit", "#d55e00", "lines")
            heading = f"{title}: R = {r:.2f}, R² = {r**2:.2f}, p = {p:.3g}"
            result.figures.append(plots.figure(heading, [dots, line], "Sample value", label))
        rows.append([title, int(known.sum()), r, r**2, p])
    result.tables.append(DataTable("Correlation", ["Regions", "Samples", "R", "R²", "p"], rows))
    result.tables.append(
        DataTable(
            f"Prevalence ({ASSIGNED})",
            ["Sample", "Group", "Value", *model.names, *COVERAGE],
            [
                [n, g, v, *s, *c]
                for n, g, v, s, c in zip(
                    names, groups, value.tolist(), share.tolist(), coverage(found), strict=True
                )
            ],
        )
    )
    return result


class CorrelationOptions(Options):
    samples: SampleIds
    model: ModelName
    regions: RegionGroups = ""
    cell_types: CellTypes = []
    channels: Channels = []
    counts: Annotated[Normalisation, Field(title="Cell type values")] = Normalisation.RAW
    intensities: Annotated[IntensityNormalisation, Field(title="Channel values")] = (
        IntensityNormalisation.STANDARDISED
    )
    normalise_per: NormalisePer = "Sample"
    handling: SampleHandling = "Each sample"
    method: Annotated[
        Literal[
            "Pearson",
            "Spearman",
            "Kendall",
            "Covariance",
            "Cross products",
            "Average in each region",
            "Fold change weighted average",
            "Pair plots",
        ],
        Field(title="Calculation"),
    ] = "Pearson"
    transform: Annotated[Literal["None", "Log"], Field(title="Transform values first")] = "None"
    middle: Annotated[
        float, Field(gt=0, le=1, title="Keep rows within this confidence interval")
    ] = 1
    """1 keeps every row. Lower values leave out unusual rows, assuming a normal distribution."""


@analysis("Correlation", SECTION)
def correlation(context: Context, options: CorrelationOptions) -> Result:
    """Find which cell types and channels are found together in neighbourhoods.

    p-values treat each row, not each sample, as a separate observation, and are not corrected for
    making several comparisons. They cannot show that a difference would be seen in other samples.
    """
    found = find_regions(context, options.samples, options.model)
    data = features(
        found.samples,
        found.model.data,
        options.cell_types,
        options.channels,
        options.counts,
        options.intensities,
        context,
        options.normalise_per,
    )
    labels = np.concatenate(found.labels)
    result = Result(notes=found.notes)
    blank_undefined(
        data,
        options.cell_types,
        options.channels,
        options.counts,
        options.intensities,
        options.normalise_per,
        found.samples,
        result.notes,
    )
    values = log(data.values) if options.transform == "Log" else data.values
    groups = region_groups(options.regions, found.model)
    handled = sample_groups(found.samples, options.handling)
    centred = options.method not in ("Average in each region", "Pair plots")
    matrices: dict[tuple[str, str], np.ndarray] = {}
    for n, (sample_name, indices) in enumerate(handled):
        own = np.isin(data.sample_of_row, indices)
        for region_name, regions in groups:
            context.progress(n / len(handled), f"Comparing values in {sample_name}")
            title = f"{sample_name}, {region_name}"
            chosen = own & np.isin(labels, regions)
            # Something blank in all of these rows cannot be compared, but the rest still can.
            shown = np.isfinite(values[chosen]).any(axis=0)
            usable = np.isfinite(values[:, shown]).all(axis=1)
            rows = chosen & usable
            if left := int((chosen & ~usable).sum()):
                result.notes.append(f"{title}: left out {left:,} rows with undefined values")
            if options.middle < 1 and rows.any():
                # What is usual depends on the rows compared, not on the rest of the tissue.
                before = int(rows.sum())
                rows = _within_interval(values[:, shown], rows, options.middle)
                after = int(rows.sum())
                result.notes.append(
                    f"{title}: kept {after:,} of {before:,} rows, and left out "
                    f"{before - after:,} outside the confidence interval"
                )
            if rows.sum() < 3 or not shown.any():
                result.notes.append(f"{title}: too few rows")
                continue
            names = [name for name, one in zip(data.names, shown, strict=True) if one]
            if options.method == "Pair plots":
                result.figures.append(
                    _pairs(title, values[rows][:, shown], labels[rows], names, found.model)
                )
                continue
            matrix, chance, row_names, exact = _relate(
                values[rows][:, shown],
                labels[rows],
                regions,
                names,
                options.method,
                found.model.names,
            )
            if not shown.all():
                matrix = _with_blanks(matrix, shown, centred)
                chance = None if chance is None else _with_blanks(chance, shown, centred)
                row_names = data.names if centred else row_names
            matrices[sample_name, region_name] = matrix
            correlations = chance is not None
            figure = plots.heatmap(
                f"{title}: {options.method}",
                matrix,
                data.names,
                row_names,
                centre=0 if centred else None,
                limits=(-1, 1) if correlations else None,
                label=options.method,
            )
            result.figures.append(figure)
            heading = f"{title}: {options.method}"
            result.tables.append(plots.matrix_table(heading, matrix, data.names, row_names))
            if chance is not None:
                heading = f"{title}: p-values"
                if options.method != "Pearson":
                    heading += " (exact)" if exact else " (approximate)"
                result.figures.append(
                    plots.heatmap(
                        heading,
                        chance,
                        data.names,
                        row_names,
                        limits=(0, 1),
                        label="p",
                    )
                )
                result.tables.append(plots.matrix_table(heading, chance, data.names, row_names))
    if centred:
        add_differences(result, matrices, data.names, data.names, options.method)
    if options.method in ("Pearson", "Spearman", "Kendall"):
        why = (
            "Cells of the same sample are not independent"
            if found.model.data == "cells"
            else "Neighbourhoods overlap, so they are not independent"
        )
        result.notes.append(
            f"{why}. p-values treat every one as separate, so they are too small. They are not "
            "corrected for making several comparisons"
        )
        if options.method == "Pearson":
            result.notes.append(
                "Pearson's p-values assume normally distributed values, and cannot be relied on "
                "for a few rows. Spearman and Kendall have exact ones for small groups"
            )
        else:
            also = ", or 33 without ties" if options.method == "Kendall" else ""
            result.notes.append(
                f"p-values are exact for up to {EXACT_ROWS} rows{also}. For more rows they are an "
                "approximation, which is close unless there are few rows or many ties"
            )
    return result


def _with_blanks(matrix: np.ndarray, shown: np.ndarray, square: bool) -> np.ndarray:
    """Put back the columns that were left out, and the rows too if they are the same things."""
    full = np.full((len(shown) if square else len(matrix), len(shown)), np.nan)
    full[np.ix_(shown if square else np.ones(len(matrix), np.bool_), shown)] = matrix
    return full


def _within_interval(values: np.ndarray, rows: np.ndarray, level: float) -> np.ndarray:
    """Which of these rows are inside an ellipse fitted to them."""
    chosen = values[rows]
    varied = ~unvarying(chosen)
    if len(chosen) < 2 or not varied.any():
        return rows
    centred = chosen[:, varied] - chosen[:, varied].mean(axis=0)
    centred /= centred.std(axis=0, ddof=1)
    size, axes = np.linalg.eigh(np.atleast_2d(np.cov(centred, rowvar=False)))
    # A column that repeats others adds no direction, so it must not widen the ellipse either.
    real = size > 1e-9 * size.max()
    distance = ((centred @ axes[:, real]) ** 2 / size[real]).sum(axis=1)
    kept = rows.copy()
    kept[rows] = distance <= stats.chi2.ppf(level, real.sum())
    return kept


@lru_cache(maxsize=2)
def _orders(n: int) -> np.ndarray:
    """Every order that ``n`` rows can be in."""
    orders = np.zeros((1, 1), dtype=np.int8)
    for size in range(1, n):
        # Put the next row in each possible place among those before it.
        orders = np.concatenate([np.insert(orders, at, size, axis=1) for at in range(size + 1)])
    return orders


def _exact_chance(x: np.ndarray, method: str) -> np.ndarray:
    """Share of all possible orders of the rows that agree at least as strongly, either way.

    Ties are kept as they are. Everything is a whole number, so equal strengths compare as equal.
    """
    n, k = x.shape
    orders = _orders(n)
    first, second = np.triu_indices(n, 1)
    if method == "Spearman":
        scores = 2 * stats.rankdata(x, axis=0)
        scores = n * scores - scores.sum(axis=0)
    else:
        scores = np.sign(x[first] - x[second])
    chance = np.empty((k, k))
    for i in range(k):
        if method == "Spearman":
            moved = scores[:, i][orders]
        else:
            signs = np.sign(x[:, i, None] - x[None, :, i])
            moved = signs[orders[:, first], orders[:, second]]
        strength = np.abs(moved @ scores)
        chance[i] = (strength >= np.abs(scores[:, i] @ scores)).mean(axis=0)
    chance[unvarying(x)] = np.nan
    chance[:, unvarying(x)] = np.nan
    return chance


def _relate(
    x: np.ndarray,
    labels: np.ndarray,
    regions: list[int],
    names: list[str],
    method: str,
    region_names: list[str],
) -> tuple[np.ndarray, np.ndarray | None, list[str], bool]:
    """The numbers to show, their p-values, a name for each row, and if the p-values are exact."""
    n, k = x.shape
    exact = n <= EXACT_ROWS
    if method == "Covariance":
        return np.atleast_2d(np.cov(x, rowvar=False)), None, names, False
    if method == "Cross products":
        return x.T @ x / n, None, names, False
    if method == "Fold change weighted average":
        mean = x.mean(axis=0)
        scale = np.where(np.abs(mean) < 1e-9, np.nan, mean)[:, None]
        return np.atleast_2d(np.cov(x, rowvar=False, bias=True)) / scale, None, names, False
    if method == "Average in each region":
        rows, titles = [x.mean(axis=0)], ["All chosen regions"]
        for region in regions:
            if (labels == region).any():
                rows.append(x[labels == region].mean(axis=0) - rows[0])
                name = region_names[region - 1] if region else "Outside every region"
                titles.append(f"{name}: difference")
        return np.array(rows), None, titles, False
    if method == "Kendall":
        matrix, chance = np.eye(k), np.zeros((k, k))
        untied = all(len(np.unique(column)) == n for column in x.T)
        exact = exact or (untied and n <= 33)
        for i in range(k):
            for j in range(i):
                r, p = stats.kendalltau(
                    x[:, i], x[:, j], method="exact" if untied and exact else "asymptotic"
                )
                matrix[i, j] = matrix[j, i] = r
                chance[i, j] = chance[j, i] = p
    else:
        ranked = stats.rankdata(x, axis=0) if method == "Spearman" else x
        centred = ranked - ranked.mean(axis=0)
        size = np.sqrt((centred**2).sum(axis=0))
        size[unvarying(x)] = np.nan
        matrix = np.clip(centred.T @ centred / np.outer(size, size), -1, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.abs(matrix) * np.sqrt((n - 2) / (1 - matrix**2))
        chance = 2 * stats.t.sf(t, n - 2)
    if method != "Pearson" and n <= EXACT_ROWS:
        chance = _exact_chance(x, method)
    np.fill_diagonal(chance, np.nan)
    return matrix, chance, names, exact and method != "Pearson"


def _pairs(title: str, x: np.ndarray, labels: np.ndarray, names: list[str], model: Model) -> Figure:
    k = len(names)
    if k > 8:
        raise ValueError("Pair plots can show at most 8 cell types and channels")
    few = plots.thin(len(x), max(200, min(1500, 12_000 // max(x.shape[1] ** 2, 1))))
    data = []
    layout: dict[str, object] = {}
    regions = [int(r) for r in np.unique(labels)]
    for row in range(k):
        for column in range(k):
            number = row * k + column + 1
            suffix = "" if number == 1 else str(number)
            xa, ya = f"x{suffix}", f"y{suffix}"
            layout[f"xaxis{suffix}"] = {
                "domain": [column / k + 0.02, (column + 1) / k - 0.01],
                "anchor": ya,
                "showticklabels": row == k - 1,
                "title": {"text": names[column] if row == k - 1 else ""},
            }
            layout[f"yaxis{suffix}"] = {
                "domain": [1 - (row + 1) / k + 0.02, 1 - row / k - 0.01],
                "anchor": xa,
                "showticklabels": column == 0,
                "title": {"text": names[row] if column == 0 else ""},
            }
            edges = np.linspace(x[:, column].min(), x[:, column].max() + 1e-12, 20)
            for region in regions:
                name = model.names[region - 1] if region else "Outside every region"
                colour = model.colours[region - 1] if region else "#bbbbbb"
                more: dict[str, Any] = {
                    "xaxis": xa,
                    "yaxis": ya,
                    "showlegend": number == 1,
                    "legendgroup": name,
                }
                if row == column:
                    count = np.histogram(x[labels == region, column], edges)[0]
                    share = count / max(int(count.sum()), 1)
                    middle = (edges[1:] + edges[:-1]) / 2
                    data.append(plots.points(middle, share, name, colour, "lines", **more))
                else:
                    own = few[labels[few] == region]
                    marker = {"size": 3, "color": colour}
                    data.append(
                        plots.points(x[own, column], x[own, row], name, marker=marker, **more)
                    )
    return {"data": data, "layout": {"title": {"text": title}, **layout}}


class PseudospaceOptions(Options):
    samples: SampleIds
    data: DataChoice = "raster"
    cell_types: CellTypes = []
    channels: Channels = []
    sort_types: Annotated[WeightedCellTypes, Field(title="Arrange by cell types")] = []
    sort_channels: Annotated[WeightedChannels, Field(title="Arrange by channels")] = []
    """Rows are arranged by the total of these. Negative weights put high values on the left."""
    counts: Annotated[
        Normalisation,
        Field(title="Cell type values", json_schema_extra=when(data=["raster", "cell"])),
    ] = Normalisation.COMPOSITION
    intensities: Annotated[IntensityNormalisation, Field(title="Channel values")] = (
        IntensityNormalisation.AVERAGE
    )
    normalise_per: NormalisePer = "Sample"
    layout: Layout = "One per sample"
    scale: Scale = "Linear"
    log_order: Annotated[
        bool, Field(title="Arrange by logarithms too", json_schema_extra=when(scale="Log"))
    ] = False
    smoothing: Annotated[int, Field(ge=1, title="Smooth over this many rows")] = 5000
    sort_steps: Annotated[
        str, Field(title="Arranging steps", json_schema_extra=widget("text", placeholder="1, 1, 2"))
    ] = ""
    """One number for each value to arrange by, cell types first. Values with the same number are
    added together. Later steps matter most, and earlier ones separate ties. Blank adds them all."""
    smooth_each: Annotated[
        str,
        Field(
            title="Smoothing for each line",
            json_schema_extra=widget("text", placeholder="5000, 500"),
        ),
    ] = ""
    """One number of rows for each line, cell types first. Blank uses the number above for all."""


def _one_each(text: str, count: int, what: str) -> list[int] | None:
    parts = text.replace(",", " ").split()
    if not parts:
        return None
    if len(parts) != count or not all(re.fullmatch("[0-9]{1,9}", p) and int(p) for p in parts):
        raise ValueError(f"{what}: write {count} whole numbers above 0, one for each value")
    return [int(p) for p in parts]


@analysis("Pseudospace", "Regions")
def pseudospace(context: Context, options: PseudospaceOptions) -> Result:
    """Arrange neighbourhoods in order of some cell types, to see how others change."""
    if not options.cell_types and not options.channels:
        raise ValueError("Choose something to plot")
    if not options.sort_types and not options.sort_channels:
        raise ValueError("Choose what to arrange by")
    samples = context.choose(options.samples)
    counts = Normalisation.RAW if options.data == "cells" else options.counts
    if counts == Normalisation.COMPOSITION_AND_DENSITY:
        counts = Normalisation.COMPOSITION

    def load(
        types: list[CellType],
        channels: list[Channel],
        counts: Normalisation = counts,
        intensities: IntensityNormalisation = options.intensities,
    ) -> Prepared:
        return features(
            samples,
            options.data,
            types,
            channels,
            counts,
            intensities,
            context,
            options.normalise_per,
            rows=filled,
        )

    # Cells that are not of a type, or measure 0, belong on the line. Only empty places do not.
    filled = rows_with(context, samples, options.data, [])
    shown = load(options.cell_types, options.channels)
    weights = np.array(
        [t.weight for t in options.sort_types] + [c.weight for c in options.sort_channels]
    )
    order = load(
        [t.model_copy(update={"weight": 1}) for t in options.sort_types],
        [c.model_copy(update={"weight": 1}) for c in options.sort_channels],
    )
    steps = np.array(_one_each(options.sort_steps, len(weights), "Arranging steps") or [1])
    steps = np.broadcast_to(steps, len(weights))
    windows = _one_each(options.smooth_each, len(shown.names), "Smoothing for each line")
    windows = windows or [options.smoothing] * len(shown.names)
    what = "cells" if options.data == "cells" else "neighbourhoods"
    result = Result()
    blank_undefined(
        shown,
        options.cell_types,
        options.channels,
        counts,
        options.intensities,
        options.normalise_per,
        samples,
        result.notes,
    )
    kinds = [str(counts)] * bool(options.cell_types)
    kinds += [str(options.intensities)] * bool(options.channels)
    blank_undefined(
        order,
        options.sort_types,
        options.sort_channels,
        counts,
        options.intensities,
        options.normalise_per,
        samples,
        result.notes,
    )
    result.notes[:] = dict.fromkeys(result.notes)  # The same one can be plotted and arranged by.
    logged = options.scale == "Log" and can_log(kinds, result.notes)
    if logged and (shown.values < 0).any():
        logged = False
        result.notes.append("Some values are below 0, so the log scale was not used")
    kinds = [str(counts)] * bool(options.sort_types)
    kinds += [str(options.intensities)] * bool(options.sort_channels)
    log_order = options.scale == "Log" and options.log_order
    if log_order and ((order.values < 0).any() or not can_log(kinds, [])):
        log_order = False
        result.notes.append(
            "The values to arrange by can be below 0, or are only ever yes or no, so logarithms "
            "were not used to arrange them"
        )
    how = "All samples together" if options.layout == "All samples together" else "Each sample"
    for title, indices in sample_groups(samples, how):
        rows = np.isin(shown.sample_of_row, indices)
        by = order.values
        if log_order:
            by = _log_with_zeros(by, rows)
        known = np.isfinite(by).all(axis=1)
        if empty := sum(int((~filled[i]).sum()) for i in indices):
            result.notes.append(f"{title}: left out {empty:,} {what} without any cells")
        if blank := int((rows & ~known).sum()):
            result.notes.append(f"{title}: left out {blank:,} {what} without a value to arrange by")
        rows = rows & known
        if not rows.any():
            continue
        values, by = shown.values[rows], by[rows] * weights
        if logged:
            values = np.log1p(values)  # Blanks stay blank.
        for step in np.unique(steps):
            place = np.argsort(by[:, steps == step].sum(axis=1), kind="stable")
            values, by = values[place], by[place]
        smooth = np.column_stack(
            [smooth_rows(c, window) for c, window in zip(values.T, windows, strict=True)]
        )
        top = np.where(np.isfinite(smooth), smooth, -np.inf).max(axis=0)
        smooth = smooth / np.where((top > 0) & np.isfinite(top), top, np.nan)
        place = np.arange(1, len(smooth) + 1)
        few = np.unique(np.linspace(0, len(smooth) - 1, min(len(smooth), POINTS)).astype(int))
        lines = [
            plots.points(place[few], smooth[few, i], name, plots.CATEGORICAL[i % 10], "lines")
            for i, name in enumerate(shown.names)
        ]
        result.figures.append(plots.figure(title, lines, "Pseudospace", "Fraction of maximum"))
        table = np.column_stack([place[few], smooth[few]]).tolist()
        result.tables.append(DataTable(title, ["Position", *shown.names], table))
    if not result.figures:
        raise ValueError(f"No {what} have both a value to plot and a value to arrange by")
    return result


def _log_with_zeros(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Natural log, putting zero and below just under the smallest value in these rows."""
    logged = log(values)
    lowest = np.where(rows[:, None] & np.isfinite(logged), logged, np.inf).min(axis=0)
    lowest = np.where(np.isfinite(lowest), lowest, 0) - 1
    return np.where(np.isnan(values), np.nan, np.where(values > 0, logged, lowest))


def smooth_rows(values: np.ndarray, window: int) -> np.ndarray:
    """Average each value with those around it, giving most weight to the closest.

    Blank where nothing around it has a value.
    """
    if window < 2:
        return values
    before, after = window // 2, (window - 1) // 2
    offsets = np.arange(-before, after + 1)
    kernel = np.exp(-0.5 * (offsets / (window / 5)) ** 2)
    known = np.isfinite(values)
    # Reversed, because convolution runs the kernel backwards.
    total = fftconvolve(np.where(known, values, 0), kernel[::-1])
    weight = fftconvolve(known.astype(float), kernel[::-1])
    rows = slice(after, after + len(values))
    # Counted exactly, because rounding leaves a trace of far away values in both of the above.
    ends = np.concatenate([[0], np.cumsum(known)])
    place = np.arange(len(values))
    near = ends[np.minimum(place + after + 1, len(values))] - ends[np.maximum(place - before, 0)]
    supported = near > 0
    return np.asarray(
        np.where(supported, total[rows] / np.where(supported, weight[rows], 1), np.nan)
    )
