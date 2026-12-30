"""Compare cell types, channels and samples."""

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
)
from cytomap.analyses.common import (
    Layout,
    NormalisePer,
    RegionGroups,
    SampleHandling,
    Scale,
    cell_type_groups,
    features,
    find_regions,
    log,
    members,
    numbers_in,
    region_groups,
    sample_groups,
)
from cytomap.analyses.spatial import OptionalModel, add_differences
from cytomap.core.model import Model
from cytomap.core.prepare import IntensityNormalisation, Normalisation, Prepared
from cytomap.core.sample import DataType, Sample
from cytomap.core.surfaces import tissue_size

SECTION = "Statistics"
VIOLIN_LIMIT = 20_000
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
    for s, sample in enumerate(samples):
        flags = [members(sample, [c]) for c in options.cell_types]
        counts[s] = [flag.sum() for flag in flags]
        if options.percent_of == "Chosen cell types":
            whole[s] = np.any(flags, axis=0).sum()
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
    result = Result()
    columns = ["Sample", "Group", *names]
    if options.divide_by == "Imaged area or volume":
        sizes = []
        for s, sample in enumerate(samples):
            context.progress(s / len(samples), f"Measuring {sample.name}")
            points = sample.positions()
            points = points[np.isfinite(points).all(axis=1)]
            dimensions = 3 if np.ptp(points[:, 2]) > 0 else 2
            sizes.append(tissue_size(points[:, :dimensions]) / 1000**dimensions)
        flat = {3 if np.ptp(s.channels["Z"]) > 0 else 2 for s in samples}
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
        trace["text"] = [[f"{v:.4g}" for v in row] for row in values.T]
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
        result.figures.append(plots.figure(label, bars, "", label, barmode="stack"))
    if options.by_group:
        groups = np.array([s.group for s in samples])
        for t, name in enumerate(names):
            result.figures.append(by_group(name, values[:, t], groups, sample_names, label))
    rows = [[s.name, s.group, *values[i].tolist()] for i, s in enumerate(samples)]
    result.tables.insert(0, DataTable(label, columns, rows))
    return result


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
    found = []
    for i, (_, types) in enumerate(groups):
        context.progress(i / len(groups))
        found.append(_channel_values(context, samples, options.data, types, options))
    result = Result()
    names = [name for name, _ in groups]
    axis = {**plots.ticks(names), "tickangle": 45}
    summary = []
    for c, channel in enumerate(columns):
        traces = []
        for g, (values, sample_of_row) in enumerate(found):
            column = values[:, c]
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
                traces.append(
                    {
                        "type": "violin",
                        "x0": g,
                        "y": known[plots.thin(len(known), VIOLIN_LIMIT)],
                        "name": names[g],
                        "box": {"visible": True},
                        "meanline": {"visible": True},
                        "points": False,
                        "spanmode": "hard",
                        "line": {"color": colour},
                    }
                )
            for i, sample in enumerate(samples):
                rows = column[sample_of_row == i]
                rows = rows[np.isfinite(rows)]
                quarter = np.quantile(rows, [0.25, 0.5, 0.75]).tolist() if len(rows) else [None] * 3
                summary.append(
                    [channel, names[g], sample.name, sample.group, len(rows), averages[i], *quarter]
                )
        label = str(options.values) if options.values != IntensityNormalisation.SUM else channel
        result.figures.append(plots.figure(channel, traces, axis, label))
    heading = ["Channel", "Cell type", "Sample", "Group", "Rows", "Mean", "25%", "Median", "75%"]
    result.tables.append(DataTable("Summary", heading, summary))
    return result


def _channel_values(
    context: Context,
    samples: list[Sample],
    data: DataType,
    types: list[CellType],
    options: "CompareOptions | BinnedOptions",
) -> tuple[np.ndarray, np.ndarray]:
    raw = Normalisation.RAW
    prepared = features(
        samples,
        data,
        types,
        options.channels,
        raw,
        options.values,
        context,
        options.normalise_per,
        drop_empty=True,
    )
    keep = np.ones(len(prepared.values), dtype=np.bool_)
    if data != "cells" and types:
        keep = prepared.values[:, : len(types)].any(axis=1)
    return prepared.values[keep, len(types) :], prepared.sample_of_row[keep]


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
    )
    values = data.values[:, len(options.cell_types) :]
    if options.scale == "Log":
        values = log(values)
    result = Result()
    if options.model:
        model = context.model(options.model)
        labels = np.concatenate(
            [
                s.labels.get(model.name, np.zeros(len(s), dtype=np.int32))[
                    data.row_in_sample[data.sample_of_row == i]
                ]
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
    how = "All samples together" if options.layout == "All samples together" else "Each sample"
    for title, indices in sample_groups(samples, how):
        rows = np.isin(data.sample_of_row, indices)
        total = max(int(flags[rows].any(axis=1).sum()), 1)
        means = np.array(
            [[_mean(values[rows & flag, c]) for c in range(len(columns))] for flag in flags.T]
        )
        percent = 100 * flags[rows].sum(axis=0) / int(total)
        centred = options.values == IntensityNormalisation.STANDARDISED
        label = f"log({options.values})" if options.scale == "Log" else str(options.values)
        rows_named = [f"{name} ({p:.1f}%)" for name, p in zip(names, percent, strict=True)]
        result.figures.append(
            plots.heatmap(
                title, means, columns, rows_named, label=label, centre=0 if centred else None
            )
        )
        table = np.column_stack([percent, means])
        result.tables.append(plots.matrix_table(title, table, ["% of cells", *columns], names))
    return result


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
    for g, (group, types) in enumerate(groups):
        context.progress(g / len(groups))
        if options.channels:
            values, owner = _channel_values(context, samples, options.data, types, options)
        x_all, x_owner = _along(context, samples, options, types)
        for s, sample in enumerate(samples):
            colour = plots.CATEGORICAL[series % len(plots.CATEGORICAL)]
            series += 1
            name = f"{group}, {sample.name}"
            x = x_all[x_owner == s]
            place = np.where(
                x == options.stop, options.bins - 1, np.searchsorted(edges, x, "right") - 1
            )
            used = (place >= 0) & (place < options.bins)
            count = np.bincount(place[used], minlength=options.bins)
            means = []
            for c, channel in enumerate(options.channels):
                y = values[owner == s, c]
                good = used & np.isfinite(y)
                n = np.bincount(place[good], minlength=options.bins)
                total = np.bincount(place[good], y[good], options.bins)
                mean = np.where(n, total / np.maximum(n, 1), np.nan)
                means.append(mean)
                if options.show_cells:
                    few = np.flatnonzero(used)
                    few = few[plots.thin(len(few))]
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
                        | {"type": "scattergl"}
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
    result = Result()
    for channel_name, traces in figures.items():
        result.figures.append(plots.figure(channel_name, traces, options.x, channel_name))
    if options.count_cells:
        what = "cells" if options.data == "cells" else "neighbourhoods"
        result.figures.append(
            plots.figure(f"Number of {what}", counted, options.x, f"Number of {what}")
        )
    heading = ["Cell type", "Sample", options.x, "Number", *figures]
    result.tables.append(DataTable("Bins", heading, rows))
    if options.fit:
        heading = ["Series", "p0", "p1", "p2", "p3", "p4", "p5", "R²"]
        result.tables.append(
            DataTable("Fit: p1·x·exp(-((x-p0)/p2)²) + p3·exp(-((x-p4)/p5)²)", heading, fits)
        )
    return result


def _along(
    context: Context, samples: list[Sample], options: BinnedOptions, types: list[CellType]
) -> tuple[np.ndarray, np.ndarray]:
    """Positions along the chosen channel, for the same rows as ``_channel_values`` gives."""
    parts, owner = [], []
    for i, sample in enumerate(samples):
        data = features(
            [sample],
            options.data,
            types,
            [*options.channels, Channel(name=options.x)],
            Normalisation.RAW,
            IntensityNormalisation.SUM,
            context,
            drop_empty=False,
        )
        values = data.values
        flags, channels = values[:, : len(types)], values[:, len(types) : -1]
        keep = flags.any(axis=1) if types else np.ones(len(values), dtype=np.bool_)
        if not types and options.channels:
            keep = (channels != 0).any(axis=1)
        parts.append(values[keep, -1])
        owner.append(np.full(keep.sum(), i))
    return np.concatenate(parts), np.concatenate(owner)


def _two_peaks(x: np.ndarray, y: np.ndarray) -> tuple[list[float], float] | None:
    if len(x) < 7 or not y.any():
        return None

    def curve(x: np.ndarray, *p: float) -> np.ndarray:
        rise = p[1] * x * np.exp(-(((x - p[0]) / p[2]) ** 2))
        return rise + p[3] * np.exp(-(((x - p[4]) / p[5]) ** 2))

    top, at = y.max(), x[y.argmax()]
    try:
        with np.errstate(all="ignore"):
            start = [0.8 * at, top, 5, 0.9 * top, 1.5 * at, 50]
            found = curve_fit(curve, x, y, start, maxfev=10_000)[0]
            left = ((y - curve(x, *found)) ** 2).sum()
    except (RuntimeError, OptimizeWarning, ValueError):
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
    flat = [c for _, types in groups for c in types]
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
    )
    flags, values = data.values[:, : len(flat)], data.values[:, len(flat) :]
    kind = np.empty(len(values), dtype=np.int64)
    column = 0
    for number, (_, types) in enumerate(groups):
        kind[flags[:, column : column + len(types)].any(axis=1)] = number
        column += len(types)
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
    result = Result()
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
        question = f"{names[nodes.feature[node]]} ≤ {nodes.threshold[node]:.2f}?"
        text.append(titles[kind] if ends or depth == 4 else question)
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
    """Such as 1, 3-5. Blank means all of them."""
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
    samples = [s for s in context.choose(options.samples) if model.name in s.labels]
    if not samples:
        raise ValueError(f"None of the chosen samples have been divided using {model.name}")
    wanted = numbers_in(options.regions) or list(range(1, model.n_clusters + 1))
    title = ", ".join(model.names[r - 1] for r in wanted if 0 < r <= model.n_clusters)
    groups = np.array([s.group for s in samples])
    result = Result()
    rows = []
    for cell_type in options.cell_types:
        name = "/".join(cell_type.path)
        flags = [members(s, [cell_type]) for s in samples]
        total = np.array([f.sum() for f in flags])
        found = np.array(
            [
                (f & np.isin(s.labels[model.name], wanted)).sum()
                for f, s in zip(flags, samples, strict=True)
            ]
        )
        percent = 100 * found / np.where(total == 0, np.nan, total)
        values = found.astype(float) if options.show == "Number of cells" else percent
        figure = by_group(
            f"{name} in {title}", values, groups, [s.name for s in samples], options.show
        )
        if options.scale == "Log":
            figure["layout"]["yaxis"] = {"title": {"text": options.show}, "type": "log"}
        result.figures.append(figure)
        for i, s in enumerate(samples):
            rows.append([s.name, s.group, name, int(total[i]), int(found[i]), percent[i]])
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

    Set each sample's group and value in the sample table. p-values are not corrected for making
    several comparisons.
    """
    found = find_regions(context, options.samples, options.model)
    model = found.model
    wanted = numbers_in(options.regions) or list(range(1, model.n_clusters + 1))
    share = np.array(
        [
            100
            * np.bincount(labels, minlength=model.n_clusters + 1)[1 : model.n_clusters + 1]
            / max(int((labels > 0).sum()), 1)
            for labels in found.labels
        ]
    )
    groups = np.array([s.group for s in found.samples])
    value = np.array([s.annotation for s in found.samples])
    names = [s.name for s in found.samples]

    def add_up(regions: list[int]) -> np.ndarray:
        if bad := [r for r in regions if not 1 <= r <= model.n_clusters]:
            raise ValueError(f"{model.name} has no region {bad[0]}")
        return share[:, [r - 1 for r in regions]].sum(axis=1)

    compared = []
    if options.separately and len(wanted) > 1:
        compared += [(model.names[r - 1], add_up([r]), "% of rows") for r in wanted]
    together = ", ".join(model.names[r - 1] for r in wanted)
    compared.append((together, add_up(wanted), "% of rows"))
    if below := numbers_in(options.divide_by):
        bottom = add_up(below)
        title = ", ".join(model.names[r - 1] for r in below)
        compared.append((title, bottom, "% of rows"))
        ratio = add_up(wanted) / np.where(bottom == 0, np.nan, bottom)
        compared.append((f"({together}) ÷ ({title})", ratio, "Ratio"))

    result = Result(notes=found.notes)
    rows = []
    varied = len(np.unique(value)) > 1
    if not varied:
        result.notes.append("Every sample has the same value, so there is nothing to correlate")
    for title, values, label in compared:
        result.figures.append(by_group(title, values, groups, names, label))
        known = np.isfinite(values)
        if missing := (~known).sum():
            result.notes.append(f"{title}: left out {missing} samples where the ratio is undefined")
        r = p = np.nan
        if varied and known.sum() > 2 and np.ptp(values[known]) > 0:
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
            "Prevalence (%)",
            ["Sample", "Group", "Value", *model.names],
            [
                [n, g, v, *s]
                for n, g, v, s in zip(names, groups, value, share.tolist(), strict=True)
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
    """Find which cell types and channels are found together in neighbourhoods."""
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
    values = log(data.values) if options.transform == "Log" else data.values
    result = Result(notes=found.notes)
    usable = np.isfinite(values).all(axis=1)
    groups = region_groups(options.regions, found.model)
    handled = sample_groups(found.samples, options.handling)
    centred = options.method not in ("Average in each region", "Pair plots")
    matrices: dict[tuple[str, str], np.ndarray] = {}
    for n, (sample_name, indices) in enumerate(handled):
        own = np.isin(data.sample_of_row, indices)
        kept = own & usable
        if options.middle < 1:
            kept = _within_interval(values, kept, options.middle)
        if left := int((own & ~usable).sum()):
            result.notes.append(f"{sample_name}: left out {left:,} rows with undefined values")
        for region_name, regions in groups:
            context.progress(n / len(handled), f"Comparing values in {sample_name}")
            rows = kept & np.isin(labels, regions)
            title = f"{sample_name}, {region_name}"
            if rows.sum() < 3:
                result.notes.append(f"{title}: too few rows")
                continue
            if options.method == "Pair plots":
                result.figures.append(
                    _pairs(title, values[rows], labels[rows], data.names, found.model)
                )
                continue
            matrix, chance, row_names = _relate(
                values[rows], labels[rows], regions, data.names, options.method, found.model.names
            )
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
                result.figures.append(
                    plots.heatmap(
                        f"{title}: p-values",
                        chance,
                        data.names,
                        row_names,
                        limits=(0, 1),
                        label="p",
                    )
                )
                heading = f"{title}: p-values"
                result.tables.append(plots.matrix_table(heading, chance, data.names, row_names))
    if centred:
        add_differences(result, matrices, data.names, data.names, options.method)
    if options.method in ("Pearson", "Spearman", "Kendall"):
        result.notes.append(
            "Neighbourhoods overlap, so they are not independent and p-values are too small"
        )
    return result


def _within_interval(values: np.ndarray, rows: np.ndarray, level: float) -> np.ndarray:
    chosen = values[rows]
    varied = np.ptp(chosen, axis=0) > 0 if len(chosen) else np.zeros(values.shape[1], np.bool_)
    if not varied.any():
        return rows
    centred = chosen[:, varied] - chosen[:, varied].mean(axis=0)
    inverse = np.linalg.pinv(np.atleast_2d(np.cov(centred, rowvar=False)))
    distance = np.einsum("ij,jk,ik->i", centred, inverse, centred)
    kept = rows.copy()
    kept[rows] = distance <= stats.chi2.ppf(level, varied.sum())
    return kept


def _relate(
    x: np.ndarray,
    labels: np.ndarray,
    regions: list[int],
    names: list[str],
    method: str,
    region_names: list[str],
) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    n, k = x.shape
    if method == "Covariance":
        return np.atleast_2d(np.cov(x, rowvar=False)), None, names
    if method == "Cross products":
        return x.T @ x / n, None, names
    if method == "Fold change weighted average":
        mean = x.mean(axis=0)
        scale = np.where(np.abs(mean) < 1e-9, np.nan, mean)[:, None]
        return np.atleast_2d(np.cov(x, rowvar=False, bias=True)) / scale, None, names
    if method == "Average in each region":
        rows, titles = [x.mean(axis=0)], ["All chosen regions"]
        for region in regions:
            if (labels == region).any():
                rows.append(x[labels == region].mean(axis=0) - rows[0])
                name = region_names[region - 1] if region else "Outside"
                titles.append(f"{name}: difference")
        return np.array(rows), None, titles
    if method == "Kendall":
        matrix, chance = np.eye(k), np.zeros((k, k))
        for i in range(k):
            for j in range(i):
                r, p = stats.kendalltau(x[:, i], x[:, j])
                matrix[i, j] = matrix[j, i] = r
                chance[i, j] = chance[j, i] = p
    else:
        ranked = stats.rankdata(x, axis=0) if method == "Spearman" else x
        centred = ranked - ranked.mean(axis=0)
        size = np.sqrt((centred**2).sum(axis=0))
        size[size < 1e-12] = np.nan
        matrix = np.clip(centred.T @ centred / np.outer(size, size), -1, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.abs(matrix) * np.sqrt((n - 2) / (1 - matrix**2))
        chance = 2 * stats.t.sf(t, n - 2)
    np.fill_diagonal(chance, np.nan)
    return matrix, chance, names


def _pairs(title: str, x: np.ndarray, labels: np.ndarray, names: list[str], model: Model) -> Figure:
    k = len(names)
    if k > 8:
        raise ValueError("Pair plots can show at most 8 cell types and channels")
    few = plots.thin(len(x), 1500)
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
                name = model.names[region - 1] if region else "Outside"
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
                        | {"type": "scattergl"}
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
    smoothing: Annotated[int, Field(ge=1, title="Smooth over this many rows")] = 5000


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

    def load(types: list[CellType], channels: list[Channel]) -> Prepared:
        return features(
            samples,
            options.data,
            types,
            channels,
            counts,
            options.intensities,
            context,
            options.normalise_per,
        )

    shown = load(options.cell_types, options.channels)
    order = load(options.sort_types, options.sort_channels)
    result = Result()
    how = "All samples together" if options.layout == "All samples together" else "Each sample"
    for title, indices in sample_groups(samples, how):
        rows = np.isin(shown.sample_of_row, indices)
        values, score = shown.values[rows], order.values[rows].sum(axis=1)
        kept = (np.nan_to_num(values) > 0.01).any(axis=1)
        if not kept.any():
            result.notes.append(f"{title}: every value is close to 0")
            continue
        values, score = values[kept], score[kept]
        if options.scale == "Log":
            values = np.where(values > 0, np.log1p(values), 0)
        values = values[np.argsort(score, kind="stable")]
        smooth = np.column_stack([smooth_rows(c, options.smoothing) for c in values.T])
        smooth = smooth / np.where((top := np.nanmax(smooth, axis=0)) > 0, top, np.nan)
        place = np.arange(1, len(smooth) + 1)
        few = np.unique(np.linspace(0, len(smooth) - 1, min(len(smooth), 2000)).astype(int))
        lines = [
            plots.points(place[few], smooth[few, i], name, plots.CATEGORICAL[i % 10], "lines")
            for i, name in enumerate(shown.names)
        ]
        result.figures.append(plots.figure(title, lines, "Pseudospace", "Fraction of maximum"))
        table = np.column_stack([place[few], smooth[few]]).tolist()
        result.tables.append(DataTable(title, ["Position", *shown.names], table))
    return result


def smooth_rows(values: np.ndarray, window: int) -> np.ndarray:
    """Average each value with those around it, giving most weight to the closest."""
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
    return np.asarray(total[rows] / np.maximum(weight[rows], 1e-12))
