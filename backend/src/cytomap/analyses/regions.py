"""Describe the regions that a model found."""

from typing import Annotated

import numpy as np
from pydantic import Field
from scipy.spatial import cKDTree

from cytomap.analyses import plots
from cytomap.analyses.base import (
    CellTypes,
    Channels,
    Context,
    DataTable,
    Figure,
    ModelName,
    Options,
    Result,
    SampleIds,
    analysis,
)
from cytomap.analyses.common import (
    ASSIGNED,
    COVERAGE,
    FOLD_NOTE,
    Layout,
    NormalisePer,
    OrderedText,
    Regions,
    Scale,
    average_regions,
    blank_undefined,
    can_log,
    coverage,
    coverage_note,
    features,
    find_regions,
    log,
    order_numbers,
    undefined_note,
)
from cytomap.core.prepare import IntensityNormalisation, Normalisation
from cytomap.core.sample import Neighbourhoods

WIDEST = 3000


class HeatmapOptions(Options):
    samples: SampleIds
    model: ModelName
    cell_types: CellTypes = []
    channels: Channels = []
    counts: Annotated[Normalisation, Field(title="Cell type values")] = Normalisation.COMPOSITION
    intensities: Annotated[IntensityNormalisation, Field(title="Channel values")] = (
        IntensityNormalisation.MAXIMUM
    )
    normalise_per: NormalisePer = "Sample"
    layout: Layout = "One per sample"
    scale: Scale = "Log"
    region_order: Annotated[OrderedText, Field(title="Region order")] = ""
    """Region numbers from left to right. Leave blank for numerical order."""
    row_order: Annotated[OrderedText, Field(title="Row order")] = ""
    """Numbers of the cell types, then channels, from top to bottom. Leave blank for the order they
    were chosen in."""
    even_regions: Annotated[bool, Field(title="Make regions equally wide")] = False


@analysis("Region heatmap", "Regions")
def heatmap(context: Context, options: HeatmapOptions) -> Result:
    """Show every neighbourhood as one column, arranged by region."""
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
    # Only the settings that something was chosen for describe what is drawn.
    kinds = [str(options.counts)] * bool(options.cell_types)
    kinds += [str(options.intensities)] * bool(options.channels)
    logged = options.scale == "Log" and can_log(kinds, result.notes)
    if logged and (below := int((data.values < 0).sum())):
        result.notes.append(f"{below:,} values below 0 are blank, because they have no logarithm")
    values = log(data.values) if logged else data.values
    groups = [(s.name, data.sample_of_row == i) for i, s in enumerate(found.samples)]
    if options.layout == "All samples together":
        groups = [("All samples", np.ones(len(values), dtype=np.bool_))]

    order = order_numbers(options.region_order, range(1, found.model.n_clusters + 1))
    listed = order_numbers(options.row_order, range(1, len(data.names) + 1))
    down = [i - 1 for i in listed]
    values, names = values[:, down], [data.names[i] for i in down]
    label = " or ".join(dict.fromkeys(kinds))
    label = f"log({label})" if logged else label
    for name, rows in groups:
        blocks = [np.flatnonzero(rows & (labels == region)) for region in order]
        blocks = [block for block in blocks if len(block)]
        if not blocks:
            continue
        if options.even_regions:
            width = min(len(block) for block in blocks)
            blocks = [b[np.linspace(0, len(b) - 1, width).astype(int)] for b in blocks]
        chosen = np.concatenate(blocks)
        if len(chosen) > WIDEST:
            result.notes.append(f"{name}: drew {WIDEST:,} of {len(chosen):,} rows, evenly spaced")
            chosen = chosen[np.linspace(0, len(chosen) - 1, WIDEST).astype(int)]
        result.figures.append(
            _strip_heatmap(name, values[chosen], labels[chosen], names, found, label)
        )
    return result


def _strip_heatmap(
    title: str, values: np.ndarray, labels: np.ndarray, names: list[str], found: Regions, label: str
) -> Figure:
    centred = Normalisation.STANDARDISED in label
    limits = None
    if label.startswith("log("):
        finite = values[np.isfinite(values)]
        limits = (max(-6.0, finite.min()), finite.max()) if finite.size else (-6.0, 0.0)
    figure = plots.heatmap(
        title,
        values.T,
        [""] * len(values),
        names,
        label=label,
        centre=0 if centred else None,
        limits=limits,
        show_values=False,
    )
    figure["data"][0].pop("customdata")
    figure["data"][0]["hovertemplate"] = "%{z:.4g}<extra></extra>"
    n = found.model.n_clusters
    scale = [
        [edge, colour]
        for i, colour in enumerate(found.model.colours)
        for edge in (i / n, (i + 1) / n)
    ]
    strip = {
        "type": "heatmap",
        "z": [labels],
        "yaxis": "y2",
        "colorscale": scale,
        "zmin": 0.5,
        "zmax": n + 0.5,
        "showscale": False,
        "hovertemplate": "Region %{z}<extra></extra>",
    }
    figure["data"].append(strip)
    figure["layout"]["xaxis"] = {"showticklabels": False, "title": {"text": "Rows by region"}}
    figure["layout"]["yaxis"]["domain"] = [0, 0.93]
    figure["layout"]["yaxis2"] = {"domain": [0.95, 1], "showticklabels": False}
    return figure


class InteractionOptions(Options):
    samples: SampleIds
    model: ModelName
    threshold: Annotated[float, Field(ge=0, le=100, title="Smallest shared border to draw (%)")] = (
        0.5
    )
    include_unassigned: Annotated[bool, Field(title="Include rows outside every region")] = False


@analysis("Region interactions", "Regions")
def interactions(context: Context, options: InteractionOptions) -> Result:
    """Measure how much of each region's surroundings belongs to each other region."""
    found = find_regions(context, options.samples, options.model)
    result = Result(notes=found.notes)
    first = 0 if options.include_unassigned else 1
    ids = list(range(first, found.model.n_clusters + 1))
    names = [found.model.names[i - 1] if i else "Outside every region" for i in ids]
    colours = [found.model.colours[i - 1] if i else "#dddddd" for i in ids]
    for number, (sample, table, labels) in enumerate(
        zip(found.samples, found.tables, found.labels, strict=True)
    ):
        context.progress(number / len(found.samples), f"Comparing regions in {sample.name}")
        if not isinstance(table, Neighbourhoods):
            raise ValueError("Region interactions need a model made from neighbourhoods")
        shares, alone = border_shares(table, labels, ids)
        percent = 100 * shares
        result.figures.append(
            plots.heatmap(
                f"{sample.name}: surroundings of each region",
                percent,
                names,
                names,
                label="% of surroundings",
                x="Region",
                y="Neighbouring region",
            )
        )
        sizes = np.array([np.sum(labels == i) for i in ids])
        result.figures.append(
            _network(sample.name, shares, sizes, names, colours, options.threshold)
        )
        if alone.any():
            result.notes.append(
                f"{sample.name}: left out {alone.sum():,} of {sizes.sum():,} neighbourhoods with "
                f"no other in a region within {table.radius:g}"
            )
        result.tables.append(
            plots.matrix_table(f"{sample.name} (%)", percent, names, names, "Neighbour")
        )
        rows = [
            [name, int(size), int(size - lone), int(lone)]
            for name, size, lone in zip(names, sizes, alone, strict=True)
        ]
        heading = ["Region", "Neighbourhoods", "Used, with others nearby", "Isolated, left out"]
        result.tables.append(DataTable(f"{sample.name}: neighbourhoods used", heading, rows))
    return result


def border_shares(
    table: Neighbourhoods, labels: np.ndarray, ids: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Average share of each region's nearby neighbourhoods that are in each region.

    Columns are regions and rows are their neighbours. Neighbourhoods with no others nearby have no
    surroundings to share out, so they are left out and counted for each region.
    """
    index = np.full(int(max(labels.max(initial=0), max(ids))) + 1, -1)
    index[ids] = range(len(ids))
    region = index[labels]
    used = region >= 0
    # Whole-depth columns are all at one arbitrary depth, so only X and Y say how close they are.
    points, region = table.positions()[used, : table.dimensions], region[used]
    tree = cKDTree(points)
    reach = table.radius * (1 + 1e-9)
    totals = np.zeros((len(ids), len(ids)))
    alone = np.zeros(len(points), dtype=np.bool_)
    for start in range(0, len(points), 2000):
        rows = slice(start, start + 2000)
        pairs = cKDTree(points[rows]).sparse_distance_matrix(tree, reach, output_type="ndarray")
        i, j = pairs["i"], pairs["j"]
        apart = i + start != j
        i, j = i[apart], j[apart]
        n = len(points[rows])
        near = np.bincount(i * len(ids) + region[j], minlength=n * len(ids)).reshape(n, -1)
        share = near / np.maximum(near.sum(axis=1, keepdims=True), 1)
        alone[rows] = near.sum(axis=1) == 0
        np.add.at(totals.T, region[rows], share)
    supported = np.bincount(region[~alone], minlength=len(ids))
    shares = totals / np.where(supported == 0, np.nan, supported)
    return shares, np.bincount(region[alone], minlength=len(ids))


def _network(
    title: str,
    shares: np.ndarray,
    sizes: np.ndarray,
    names: list[str],
    colours: list[str],
    threshold: float,
) -> Figure:
    # A border is shared, so use the larger of the two directions.
    known = np.nan_to_num(shares)
    links = np.maximum(known, known.T)
    np.fill_diagonal(links, 0)
    links[links < threshold / 100] = 0
    place = _spring_layout(links)
    data = []
    widest = links.max(initial=0) or 1
    for i, j in zip(*np.nonzero(np.triu(links)), strict=True):
        data.append(
            plots.points(
                place[[i, j], 0],
                place[[i, j], 1],
                f"{names[i]} and {names[j]}: {100 * links[i, j]:.1f}%",
                mode="lines",
                line={"width": 0.5 + 9 * links[i, j] / widest, "color": "#cccccc"},
                hoverinfo="name",
                showlegend=False,
            )
        )
    data.append(
        plots.points(
            place[:, 0],
            place[:, 1],
            "Regions",
            mode="markers+text",
            text=names,
            textposition="top center",
            customdata=sizes,
            hovertemplate="%{text}: %{customdata} rows<extra></extra>",
            marker={"size": 8 + 45 * np.sqrt(sizes / max(sizes.max(), 1)), "color": colours},
            showlegend=False,
        )
    )
    hidden = {"visible": False}
    return plots.figure(f"{title}: shared borders", data, hidden, {**hidden, "scaleanchor": "x"})


def _spring_layout(links: np.ndarray, steps: int = 300) -> np.ndarray:
    n = len(links)
    angle = 2 * np.pi * np.arange(n) / max(n, 1)
    place = np.column_stack([np.cos(angle), np.sin(angle)])
    if n < 2:
        return place
    pull = links / (links.max() or 1)
    ideal = 1 / np.sqrt(n)
    for step in range(steps):
        gap = place[:, None] - place[None]
        distance = np.maximum(np.linalg.norm(gap, axis=2), 1e-3)
        force = ideal**2 / distance**2 - pull * distance / ideal
        # A slight pull to the middle keeps unconnected regions in view.
        move = (gap * force[:, :, None]).sum(axis=1) - 0.3 * place
        length = np.maximum(np.linalg.norm(move, axis=1, keepdims=True), 1e-9)
        place = place + move / length * np.minimum(length, 0.1 * (1 - step / steps))
    return place


class StatisticsOptions(Options):
    samples: SampleIds
    model: ModelName
    cell_types: CellTypes = []
    channels: Channels = []
    counts: Annotated[Normalisation, Field(title="Cell type values")] = Normalisation.RAW
    intensities: Annotated[IntensityNormalisation, Field(title="Channel values")] = (
        IntensityNormalisation.AVERAGE
    )
    region_composition: bool = True
    difference_from_mean: bool = True
    fold_change: Annotated[bool, Field(title="Fold change from mean")] = True
    fraction_of_maximum: bool = True
    prevalence: Annotated[bool, Field(title="Region prevalence")] = True


@analysis("Region statistics", "Regions")
def statistics(context: Context, options: StatisticsOptions) -> Result:
    """Compare what each region contains, and how common it is in each sample."""
    found = find_regions(context, options.samples, options.model)
    model, n = found.model, found.model.n_clusters
    data = features(
        found.samples,
        model.data,
        options.cell_types,
        options.channels,
        options.counts,
        options.intensities,
        context,
    )
    result = Result(notes=found.notes)
    blank_undefined(
        data,
        options.cell_types,
        options.channels,
        options.counts,
        options.intensities,
        "Sample",
        found.samples,
        result.notes,
    )
    share = np.full((len(found.samples), n), np.nan)
    for s, labels in enumerate(found.labels):
        if labels.any():
            inside = np.bincount(labels, minlength=n + 1)[1 : n + 1]
            share[s] = 100 * inside / inside.sum()
    averages = average_regions(
        [data.values[data.sample_of_row == s] for s in range(len(found.samples))], found.labels, n
    )
    means, region_mean, fold = averages.each, averages.region, averages.fold
    overall = averages.overall[:, None]
    if options.fold_change:
        result.notes.append(FOLD_NOTE)
        result.notes += undefined_note("Fold change", fold, data.names)
    if options.fraction_of_maximum:
        result.notes += undefined_note("Fraction of maximum", averages.fraction, data.names)

    row_name = "cell" if model.data == "cells" else "neighbourhood"
    along = list(range(len(data.names)))
    axis = {**plots.ticks(data.names), "tickangle": 45}
    if options.region_composition:
        for region in range(n):
            traces = []
            if len(found.samples) > 1:
                traces += [plots.box(means[:, f, region], f, "") for f in along]
            for s, sample in enumerate(found.samples):
                marker = {"symbol": plots.MARKERS[s % len(plots.MARKERS)], "size": 8}
                traces.append(plots.points(along, means[s, :, region], sample.name, marker=marker))
            traces.append(
                plots.points(
                    along, region_mean[:, region], "Mean", model.colours[region], "lines+markers"
                )
            )
            result.figures.append(
                plots.figure(model.names[region], traces, axis, f"Mean per {row_name}")
            )
    for wanted, title, values, centre in (
        (options.difference_from_mean, "Difference from mean", region_mean - overall, 0),
        (options.fold_change, "Fold change from mean", fold, 1),
        (
            options.fraction_of_maximum,
            "Fraction of maximum",
            averages.fraction,
            None,
        ),
    ):
        if not wanted:
            continue
        lines = [
            plots.points(along, values[:, r], model.names[r], model.colours[r], "lines+markers")
            for r in range(n)
        ]
        result.figures.append(plots.figure(title, lines, axis, title))
        result.figures.append(plots.heatmap(title, values, model.names, data.names, centre=centre))
        result.tables.append(plots.matrix_table(title, values, model.names, data.names))
    if options.prevalence:
        traces = []
        if len(found.samples) > 1:
            traces += [plots.box(share[:, r], r, "", model.colours[r]) for r in range(n)]
        traces += [
            plots.points(list(range(n)), share[s], sample.name)
            for s, sample in enumerate(found.samples)
        ]
        result.figures.append(
            plots.figure("Region prevalence", traces, plots.ticks(model.names), ASSIGNED)
        )
        result.figures.append(
            plots.figure(
                "Prevalence in each sample",
                [
                    {
                        "type": "bar",
                        "x": [s.name for s in found.samples],
                        "y": share[:, r],
                        "name": model.names[r],
                        "marker": {"color": model.colours[r]},
                    }
                    for r in range(n)
                ],
                "",
                ASSIGNED,
                barmode="stack",
            )
        )
        result.tables.append(
            DataTable(
                f"Prevalence ({ASSIGNED})",
                ["Sample", *model.names, *COVERAGE],
                [
                    [sample.name, *own.tolist(), *rows]
                    for sample, own, rows in zip(found.samples, share, coverage(found), strict=True)
                ],
            )
        )
        result.notes.append(coverage_note(found))
    result.tables.append(
        DataTable(
            "Mean of each region in each sample",
            ["Sample", "Region", *data.names],
            [
                [sample.name, model.names[r], *means[s, :, r].tolist()]
                for s, sample in enumerate(found.samples)
                for r in range(n)
            ],
        )
    )
    return result
