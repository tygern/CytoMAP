"""Make neighbourhoods, and divide cells or neighbourhoods into regions."""

from collections.abc import Iterable
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, Field

from cytomap.analyses import plots
from cytomap.analyses.base import (
    CellTypes,
    ChannelName,
    Context,
    DataChoice,
    DataTable,
    Figure,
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
    NormalisePer,
    features,
    members,
    new_name,
    numbers_in,
    region_groups,
    settings_used,
)
from cytomap.analyses.spatial import distinct, make_cell_type
from cytomap.core import clustering
from cytomap.core.clustering import Algorithm, Criterion
from cytomap.core.editing import set_neighbourhoods
from cytomap.core.equations import evaluate, names_in
from cytomap.core.model import Model
from cytomap.core.neighbourhoods import (
    Compatibility,
    cell_centred,
    cells_beyond,
    raster_scan,
    thickness_of,
)
from cytomap.core.prepare import (
    IntensityNormalisation,
    Normalisation,
    Prepared,
    Scaling,
    needs_scaling,
)
from cytomap.core.provenance import (
    check_measured,
    content_of,
    mark_outdated,
    measured_in,
    record,
    remember,
    set_regions,
)
from cytomap.core.sample import Input, Neighbourhoods, Sample, Table

SECTION = "Neighbourhoods and regions"
Radius = Annotated[float, Field(gt=0, title="Radius")]
Calculation = Annotated[Compatibility, Field(title="Calculation")]


class NeighbourhoodOptions(Options):
    samples: SampleIds
    method: Annotated[
        Literal["Raster scan (evenly spaced)", "Centred on cells"], Field(title="Positions")
    ] = "Raster scan (evenly spaced)"
    centres: Annotated[
        CellTypes,
        Field(title="Cells at the centres", json_schema_extra=when(method="Centred on cells")),
    ] = []
    """Leave empty to use every cell."""
    radius: Radius = 50
    """In the units of the cell positions, usually micrometres."""
    shape: Annotated[
        Literal["Same for every sample", "Columns through the whole thickness", "Spheres"],
        Field(title="Shape", json_schema_extra=when(calculation="Corrected")),
    ] = "Same for every sample"
    """Spheres suit tissue that is thicker than the radius. The first choice uses them only if every
    chosen sample is that thick, so that samples can be compared."""
    calculation: Calculation = "Corrected"
    """The MATLAB choices repeat results from the older version, including its known faults."""


@analysis("Make neighbourhoods", SECTION)
def neighbourhoods(context: Context, options: NeighbourhoodOptions) -> Result:
    """Count the cells of each type around many points in the tissue."""
    samples = context.choose(options.samples)
    raster = options.method != "Centred on cells"
    corrected = options.calculation == "Corrected"
    thickness = [thickness_of(sample) for sample in samples]
    thick = [depth >= options.radius for depth in thickness]
    spheres = {"Spheres": True, "Same for every sample": all(thick)}.get(options.shape, False)
    chosen = spheres if corrected else None
    result = Result(changed=True)
    if corrected and options.shape == "Same for every sample" and any(thick) and not all(thick):
        result.notes.append(
            f"The samples are {min(thickness):,.4g} to {max(thickness):,.4g} thick, so columns "
            "through the whole thickness were used for all of them"
        )
    if corrected and spheres and min(thickness) < 2 * options.radius:
        result.notes.append(
            "Many spheres reach outside this thin tissue. Use “Density inside the tissue” rather "
            "than “Density” for them"
        )
    rows = []
    made: list[tuple[Sample, Neighbourhoods]] = []
    for i, sample in enumerate(samples):

        def progress(fraction: float, message: str = "", done: int = i) -> None:
            context.progress((done + fraction) / len(samples), message)

        if raster:
            table = raster_scan(
                sample,
                options.radius,
                progress,
                options.calculation,
                chosen,
            )
        else:
            gates = [tuple(c.path) for c in options.centres]
            members(sample, options.centres)
            table = cell_centred(
                sample,
                gates,
                options.radius,
                progress,
                options.calculation,
                chosen,
            )
            table.centres = {
                used: content_of(sample, used)
                for used in (Input("cells", "gate", path) for path in gates)
            }
        made.append((sample, table))
        used = table.counts > 0
        average = table.counts[used].mean() if used.any() else 0
        rows.append([sample.name, len(table), int(used.sum()), float(average)])
    replaced = False
    for sample, table in made:
        replaced |= set_neighbourhoods(sample, "raster" if raster else "cell", table)
    columns = ["Sample", "Neighbourhoods", "Containing cells", "Average cells in each"]
    result.tables.append(DataTable("Neighbourhoods", columns, rows))
    if replaced:
        result.notes.append("Earlier neighbourhoods of this kind, and their regions, were replaced")
    result.notes += mark_outdated(context.samples.values(), context.models)
    return result


class ClusterOptions(Options):
    name: Annotated[str, Field(title="Name for the result")] = "Regions"
    samples: SampleIds
    data: DataChoice = "raster"
    cell_types: WeightedCellTypes = []
    """For individual cells, these choose which cells to use, and only channels are compared."""
    channels: WeightedChannels = []
    counts: Annotated[
        Normalisation,
        Field(title="Cell type values", json_schema_extra=when(data=["raster", "cell"])),
    ] = Normalisation.COMPOSITION
    intensities: Annotated[IntensityNormalisation, Field(title="Channel values")] = (
        IntensityNormalisation.MAXIMUM
    )
    normalise_per: NormalisePer = "Sample"
    algorithm: Annotated[Algorithm, Field(title="Method")] = Algorithm.SOM
    number: Annotated[
        Criterion,
        Field(
            title="How many regions",
            json_schema_extra=when(
                algorithm=["Self-organising map", "k-means", "Gaussian mixture"]
            ),
        ),
    ] = Criterion.DAVIES_BOULDIN
    n_clusters: Annotated[
        int,
        Field(
            ge=1, le=200, title="Number of regions", json_schema_extra=when(number="Choose myself")
        ),
    ] = 5
    reach: Annotated[
        float,
        Field(ge=0, title="Furthest neighbour", json_schema_extra=when(algorithm="DBSCAN")),
    ] = 0
    """0 chooses a distance that suits the data."""
    min_points: Annotated[
        int,
        Field(ge=1, title="Fewest neighbours", json_schema_extra=when(algorithm="DBSCAN")),
    ] = 10
    within_model: Annotated[
        str, Field(title="Only within", json_schema_extra=widget("model", optional=True))
    ] = ""
    """Divide up some of the regions found earlier."""
    within_regions: Annotated[str, Field(title="Regions to use")] = ""
    """Such as 1, 3-5. Blank means all of them."""
    order_by: Annotated[
        Literal["Total of all values", "Largest value", "One cell type or channel", "An equation"],
        Field(title="Number regions by"),
    ] = "Total of all values"
    order_name: Annotated[
        str, Field(title="Which one", json_schema_extra=when(order_by="One cell type or channel"))
    ] = ""
    order_equation: Annotated[
        str,
        Field(
            title="Equation", json_schema_extra=widget("equation") | when(order_by="An equation")
        ),
    ] = ""
    """Such as [CD4] / ([CD8] + 1), using the cell types and channels chosen above."""
    replace: Annotated[bool, Field(title="Replace an earlier result with this name")] = False


def _values(
    context: Context,
    samples: list[Sample],
    options: ClusterOptions,
    scaling: Scaling | None = None,
) -> tuple[Prepared, np.ndarray]:
    """The values to compare, and which rows have all of them."""
    if options.data == "cells" and not options.channels:
        raise ValueError("Choose at least one channel to compare individual cells")
    for sample in samples:
        table = sample.table(options.data)
        if options.data != "cells" and isinstance(table, Neighbourhoods) and table.outdated:
            raise ValueError(sample.scan_note(options.data))
    counts = Normalisation.RAW if options.data == "cells" else options.counts
    data = features(
        samples,
        options.data,
        options.cell_types,
        options.channels,
        counts,
        options.intensities,
        context,
        options.normalise_per,
        drop_empty=True,
        scaling=scaling,
    )
    if options.data == "cells":
        data.values = data.values[:, len(options.cell_types) :]
    usable = np.isfinite(data.values).all(axis=1)
    if options.within_model:
        model = context.model(options.within_model)
        [(_, wanted)] = region_groups(options.within_regions.replace("|", ","), model)
        for i, sample in enumerate(samples):
            labels = sample.table(options.data).labels
            if model.name not in labels:
                raise ValueError(f"{sample.name} has not been divided using {model.name}")
            rows = data.sample_of_row == i
            usable[rows] &= np.isin(labels[model.name][data.row_in_sample[rows]], wanted)
    if not usable.any():
        raise ValueError("There is nothing to analyse: every row is empty")
    return data, usable


@analysis("Find regions or clusters", SECTION)
def cluster(context: Context, options: ClusterOptions) -> Result:
    """Group similar neighbourhoods into regions, or similar cells into clusters."""
    name = new_name(options.name, context.models, options.replace)
    if name in (options.within_model, *(channel.name for channel in options.channels)):
        raise ValueError("Give the new regions a different name from the ones they are found from")
    samples = context.choose(options.samples)
    check_name(name, samples)
    settings = settings_used(options, {"samples", "name", "replace"})
    measured = measured_in(samples[0], options.data, settings)
    notes = check_measured(f"{samples[0].name} has", measured, samples, options.data, settings)
    data, usable = _values(context, samples, options)
    values = data.values[usable]
    result = Result(changed=True, notes=notes)

    if options.algorithm == Algorithm.DBSCAN:
        reach = options.reach or clustering.suggest_reach(values, options.min_points)
        found = clustering.dbscan(values, reach, options.min_points, context.progress)
        if not options.reach:
            result.notes.append(
                f"Used {reach:.3g} as the furthest neighbour. If there are too few regions, try a "
                "smaller distance"
            )
    else:
        k = options.n_clusters
        if options.number != Criterion.MANUAL:
            k, tried, scores = clustering.choose_number(
                values, options.algorithm, options.number, progress=context.progress
            )
            line = plots.points(tried, scores, str(options.number), "#24588c", "lines+markers")
            title = f"{options.number}: best with {k}"
            result.figures.append(
                plots.figure(title, [line], "Number of regions", str(options.number))
            )
            if len(values) > clustering.SAMPLE_FOR_CRITERIA:
                result.notes.append(
                    f"The number of regions was chosen using {clustering.SAMPLE_FOR_CRITERIA:,} "
                    f"of {len(values):,} rows"
                )
        context.progress(0.95, "Dividing into regions")
        found = clustering.fit(values, options.algorithm, k)

    score = _order_score(context, samples, options, data)[usable]
    average = np.array(
        [
            np.nanmean(own) if np.isfinite(own := score[found.labels == i]).any() else np.inf
            for i in range(found.n_clusters)
        ]
    )
    if unknown := int((~np.isfinite(average)).sum()):
        result.notes.append(
            f"{unknown} of the regions had no value to number them by, so they come last"
        )
    found = found.reordered(np.argsort(average, kind="stable"))
    if note := clustering.empty_note(found.labels, found.n_clusters):
        result.notes.append(note)
    model = Model(
        name,
        str(options.algorithm),
        options.data,
        settings | {"samples": [sample.name for sample in samples]},
        found.n_clusters,
        found.centres,
        found.mixture,
        data.scaling,
        samples[0].neighbourhoods[options.data].flat
        if options.data != "cells" and _uses_density(options)
        else None,
    )
    model.measures, model.runs, model.mode = measured
    remember(model, samples, context.models)
    labels = np.zeros(len(data.values), dtype=np.int32)
    labels[usable] = found.labels + 1
    forget_regions(context, name)
    _store(context, model, samples, data, labels, result)
    return result


def _uses_density(options: ClusterOptions) -> bool:
    counts = {Normalisation.DENSITY, Normalisation.CORRECTED_DENSITY}
    intensities = {IntensityNormalisation.DENSITY, IntensityNormalisation.CORRECTED_DENSITY}
    return bool(
        (options.cell_types and options.counts in counts)
        or (options.channels and options.intensities in intensities)
    )


def check_name(name: str, samples: Iterable[Sample]) -> None:
    for sample in samples:
        for table in (sample, *sample.neighbourhoods.values()):
            if name in table.channels:
                raise ValueError(f"{sample.name} has a channel called {name}. Choose another name")


def forget_regions(context: Context, name: str) -> None:
    """Clear earlier regions of this name everywhere, so that old and new are never mixed."""
    for sample in context.samples.values():
        for table in (sample, *sample.neighbourhoods.values()):
            table.labels.pop(name, None)


def _order_score(
    context: Context, samples: list[Sample], options: ClusterOptions, data: Prepared
) -> np.ndarray:
    raw = features(
        samples,
        options.data,
        options.cell_types,
        options.channels,
        Normalisation.RAW,
        IntensityNormalisation.SUM,
        context,
        rows=[
            np.isin(np.arange(len(sample.table(options.data))), data.row_in_sample[own])
            for i, sample in enumerate(samples)
            for own in [data.sample_of_row == i]
        ],
    )
    if options.order_by == "Total of all values":
        return raw.values.sum(axis=1)
    if options.order_by == "Largest value":
        return raw.values.max(axis=1)
    if options.order_by == "An equation":
        columns = dict(zip(raw.names, raw.values.T, strict=True))
        if missing := [n for n in names_in(options.order_equation) if n not in columns]:
            raise ValueError(f"Choose {missing[0]} above to use it in the equation")
        return evaluate(options.order_equation, columns, len(raw.values))
    return raw.values[:, raw.find(options.order_name)]


def _store(
    context: Context,
    model: Model,
    samples: list[Sample],
    data: Prepared,
    labels: np.ndarray,
    result: Result,
) -> None:
    rows = []
    for i, sample in enumerate(samples):
        table = sample.table(model.data)
        own = data.scatter(i, labels, len(table)).astype(np.int32)
        set_regions(sample, model, own)
        beyond = cells_beyond(sample, sample.neighbourhoods["cell"]) if model.data == "cell" else 0
        if beyond:
            result.notes.append(
                f"{sample.name}: {beyond:,} cells are not in any neighbourhood, so they have no "
                "region"
            )
        counts = np.bincount(own, minlength=model.n_clusters + 1)
        rows.append([sample.name, *counts[1:].tolist(), int(counts[0])])
        result.figures.append(region_map(sample.name, table, own, model))
    context.models[model.name] = model
    result.notes += mark_outdated(context.samples.values(), context.models)
    result.tables.append(DataTable("Rows in each region", ["Sample", *model.names, "None"], rows))


def region_map(title: str, table: Table, labels: np.ndarray, model: Model) -> Figure:
    """A picture of the regions seen from above."""
    x, y = table.channels["X"], table.channels["Y"]
    square = {"title": {"text": "Y"}, "scaleanchor": "x"}
    if model.data == "raster":
        across, i = np.unique(x, return_inverse=True)
        up, j = np.unique(y, return_inverse=True)
        depth = table.channels["Z"]
        middle = np.unique(depth)[len(np.unique(depth)) // 2]
        rows = (depth == middle) & (labels > 0)
        grid = np.full((len(up), len(across)), np.nan)
        grid[j[rows], i[rows]] = labels[rows]
        n = model.n_clusters
        scale = [
            [edge, colour]
            for r, colour in enumerate(model.colours)
            for edge in (r / n, (r + 1) / n)
        ]
        trace = {
            "type": "heatmap",
            "x": across,
            "y": up,
            "z": grid,
            "zmin": 0.5,
            "zmax": n + 0.5,
            "colorscale": scale,
            "colorbar": {
                "tickvals": list(range(1, n + 1)),
                "ticktext": model.names,
            },
            "hovertemplate": "Region %{z}<extra></extra>",
        }
        return plots.figure(title, [trace], "X", square)
    traces = []
    shown = plots.thin(len(table), 10_000)
    for region in range(1, model.n_clusters + 1):
        rows = shown[labels[shown] == region]
        traces.append(
            plots.points(
                x[rows],
                y[rows],
                model.names[region - 1],
                marker={"size": 3, "color": model.colours[region - 1]},
                hoverinfo="name",
            )
        )
    layout = {"legend": {"itemsizing": "constant"}}
    return plots.figure(title, traces, "X", square, **layout)


class ApplyOptions(Options):
    model: ModelName
    samples: SampleIds


@analysis("Use earlier regions on other samples", SECTION)
def apply_model(context: Context, options: ApplyOptions) -> Result:
    """Divide more samples into the same regions, with the settings used to find them."""
    model = context.model(options.model)
    if model.centres is None and model.mixture is None:
        clustering.predict(model, np.empty((0, 0)))
    if model.outdated:
        raise ValueError(
            f"{model.name} cannot be used on more samples, because {model.outdated}. Find the "
            "regions again first"
        )
    samples = context.choose(options.samples)
    settings = {k: v for k, v in model.options.items() if k != "samples"}
    used = ClusterOptions.model_validate(settings | {"samples": options.samples})
    together = used.normalise_per == "Dataset"
    counts = used.counts if used.cell_types and used.data != "cells" else None
    intensities = used.intensities if used.channels else None
    if together and model.scaling is None and needs_scaling(counts, intensities):
        raise ValueError(
            f"{model.name} was made by an earlier version, which did not keep how it normalised "
            "the samples together. Find the regions again to use them on more samples"
        )
    if used.data != "cells" and model.flat is not None:
        for sample in samples:
            table = sample.neighbourhoods.get(used.data)
            if table is not None and table.flat != model.flat:
                kinds = ("areas", "volumes") if model.flat else ("volumes", "areas")
                raise ValueError(
                    f"{model.name} was found from densities of {kinds[0]}, but those of "
                    f"{sample.name} are for {kinds[1]}. Find regions in samples of one kind"
                )
    for sample in samples:
        for old, here in model.renamed.get(sample.id, {}).items():
            raise ValueError(
                f"{model.name} uses {'/'.join(old.name)}, which is now called "
                f"{'/'.join(here.name)} in {sample.name}. Give it the same name in every sample "
                "first"
            )
    measured = model.measures, model.runs, model.mode
    first = f"{model.name} was found from"
    notes = check_measured(first, measured, samples, model.data, model.options)
    data, usable = _values(context, samples, used, model.scaling if together else None)
    labels = np.zeros(len(data.values), dtype=np.int32)
    labels[usable] = clustering.predict(model, data.values[usable])
    result = Result(changed=True, notes=notes)
    if together:
        result.notes.append("Values were normalised as they were for the original samples")
    _store(context, model, samples, data, labels, result)
    return result


class RegionGroup(BaseModel):
    name: str
    regions: str
    colour: str


class AnnotateOptions(Options):
    model: ModelName
    name: Annotated[str, Field(title="Name for the result")] = ""
    groups: Annotated[
        list[RegionGroup], Field(title="Regions", json_schema_extra=widget("region_groups"))
    ]
    names: Annotated[list[str], Field(json_schema_extra={"hidden": True})] = []
    """The names of the regions when they were chosen, to notice if they have changed since."""
    replace: Annotated[bool, Field(title="Replace an earlier result with this name")] = False


@analysis("Name, colour and combine regions", SECTION)
def annotate(context: Context, options: AnnotateOptions) -> Result:
    """Give regions names and colours, change their order, or join several into one.

    Regions that are left out become unassigned.
    """
    old = context.model(options.model)
    _check_names(old, options.names)
    name = new_name(options.name, context.models, options.replace)
    if not options.groups:
        raise ValueError("Keep at least one region")
    becomes = np.zeros(old.n_clusters + 1, dtype=np.int32)
    for number, group in enumerate(options.groups, 1):
        regions = numbers_in(group.regions)
        if bad := [r for r in regions if not 1 <= r <= old.n_clusters]:
            raise ValueError(f"{old.name} has no region {bad[0]}")
        becomes[regions] = number
    history: dict[str, object] = {"groups": [g.model_dump() for g in options.groups]}
    if name != old.name:  # Otherwise they still come from whatever they did before.
        history["made_from"] = old.name
    new = Model(
        name,
        old.algorithm,
        old.data,
        old.options | history,
        len(options.groups),
        colours=[g.colour for g in options.groups],
        names=[g.name.strip() or f"Region {i}" for i, g in enumerate(options.groups, 1)],
        flat=old.flat,
        outdated=old.outdated,
        trained_on=old.trained_on,
        trained_from=old.trained_from,
        renamed=old.renamed,
        came_from=old.came_from | {old.name: old.signature},
        measures=old.measures,
        runs=old.runs,
        mode=old.mode,
    )
    check_name(name, context.samples.values())
    result = Result(changed=True)
    order = np.argsort(becomes[1:])
    fitted = old.centres is not None or old.mixture is not None
    in_order = np.array_equal(becomes, np.arange(old.n_clusters + 1))
    if in_order or (fitted and np.array_equal(becomes[1:][order], np.arange(len(new.names)) + 1)):
        # The same regions, perhaps with other numbers.
        new.centres = None if old.centres is None else old.centres[order]
        new.mixture = old.mixture and {k: v[order] for k, v in old.mixture.items()}
        new.scaling, new.options, new.came_from = old.scaling, old.options, old.came_from
    elif fitted:
        result.notes.append(
            f"{name} cannot be used on more samples, because regions were joined or left out. To "
            "do that, use the regions on every sample first, or find them again"
        )
    samples = context.samples.values()
    tables = [table for s in samples for table in (s, *s.neighbourhoods.values())]
    renamed = [
        (table, becomes[table.labels[old.name]].astype(np.int32))
        for table in tables
        if old.name in table.labels
    ]
    # What they came from still matters, even if that has been removed since.
    inputs = [(s, s if old.data == "cells" else s.neighbourhoods.get(old.data)) for s in samples]
    known = [(s, table.origins.get(old.name)) for s, table in inputs if table is not None]
    if name != old.name:
        forget_regions(context, name)
    for table, labels in renamed:
        table.labels[name] = labels
    for sample, before in known:
        record(sample, new, before)
    for sample in context.samples.values():
        source = sample if new.data == "cells" else sample.neighbourhoods.get(new.data)
        if source is not None and name in source.labels:
            result.figures.append(region_map(sample.name, source, source.labels[name], new))
    context.models[name] = new
    result.notes += mark_outdated(context.samples.values(), context.models)
    return result


class CombineOptions(Options):
    models: Annotated[
        list[str], Field(title="Results to combine", json_schema_extra=widget("models"))
    ]
    name: Annotated[str, Field(title="Name for the result")] = "Combined regions"


@analysis("Combine two or more sets of regions", SECTION)
def combine(context: Context, options: CombineOptions) -> Result:
    """Make a region for every combination, such as inside both of two outlines."""
    if len(options.models) < 2:
        raise ValueError("Choose at least two results to combine")
    name = new_name(options.name, context.models)
    check_name(name, context.samples.values())
    models = [context.model(m) for m in options.models]
    if len({m.data for m in models}) > 1:
        raise ValueError("These describe different kinds of rows, so they cannot be combined")
    data = models[0].data
    tables = [
        (s, s if data == "cells" else s.neighbourhoods[data])
        for s in context.samples.values()
        if (data == "cells" or data in s.neighbourhoods)
        and all(m.name in s.table(data).labels for m in models)
    ]
    if not tables:
        raise ValueError("No sample has all of these regions")
    codes = [np.column_stack([t.labels[m.name] for m in models]) for _, t in tables]
    kinds = np.unique(np.concatenate(codes), axis=0)
    kinds = kinds[kinds.any(axis=1)]
    if len(kinds) > 200:
        raise ValueError(f"That would make {len(kinds)} regions, which is too many")
    names = [
        " + ".join(m.names[c - 1] for m, c in zip(models, kind, strict=True) if c) for kind in kinds
    ]
    if len(set(names)) < len(names):  # Different results often have a "Region 1".
        names = [
            " + ".join(f"{m.name} {m.names[c - 1]}" for m, c in zip(models, kind, strict=True) if c)
            for kind in kinds
        ]
    names = distinct(names)
    new = Model(name, "Combined", data, {"made_from": options.models}, len(kinds), names=names)
    remember(new, [], context.models)
    result = Result(changed=True)
    for (sample, table), code in zip(tables, codes, strict=True):
        match = (code[:, None] == kinds[None]).all(axis=2)
        labels = np.where(match.any(axis=1), match.argmax(axis=1) + 1, 0).astype(np.int32)
        set_regions(sample, new, labels)
        result.figures.append(region_map(sample.name, table, labels, new))
    context.models[name] = new
    result.notes += mark_outdated(context.samples.values(), context.models)
    return result


class ClusterTypesOptions(Options):
    model: ModelName
    groups: Annotated[
        list[RegionGroup],
        Field(title="Cell types to make", json_schema_extra=widget("region_groups")),
    ]
    names: Annotated[list[str], Field(json_schema_extra={"hidden": True})] = []
    """The names of the regions when they were chosen, to notice if they have changed since."""
    replace: Annotated[bool, Field(title="Replace cell types with these names")] = False


@analysis("Make cell types from clusters or regions", "Cell types and channels")
def cell_types_from_clusters(context: Context, options: ClusterTypesOptions) -> Result:
    """Turn the cells in each cluster or region into a cell type."""
    model = context.model(options.model)
    _check_names(model, options.names)
    _different_names([group.name for group in options.groups])
    if any(not group.regions.strip() for group in options.groups):
        raise ValueError("Say which regions each cell type is made from")
    groups = [region_groups(g.regions.replace("|", ","), model)[0][1] for g in options.groups]
    rows = []
    for sample in context.samples.values():
        if model.name not in sample.labels:
            continue
        for group, numbers in zip(options.groups, groups, strict=True):
            label = group.name.strip()
            found = np.isin(sample.labels[model.name], numbers)
            make_cell_type(sample, (label,), found, options.replace)
            rows.append([sample.name, label, int(found.sum())])
    if not rows:
        raise ValueError(f"No cells have been divided using {model.name}")
    table = DataTable("Cell types", ["Sample", "Cell type", "Cells"], rows)
    return Result(tables=[table], changed=True)


def _check_names(model: Model, seen: list[str]) -> None:
    if seen and seen != model.names:
        raise ValueError(
            f"The regions of {model.name} have changed since you chose them. Check which is which "
            "and run this again"
        )


def _different_names(names: list[str]) -> None:
    names = [name.strip() for name in names]
    if not names or not all(names):
        raise ValueError("Give each cell type a name")
    if len(set(names)) < len(names):
        raise ValueError("Give each cell type a different name")


class ValueGroup(BaseModel):
    name: str
    values: str


class ChannelTypesOptions(Options):
    samples: SampleIds
    channel: Annotated[ChannelName, Field(title="Channel")]
    groups: Annotated[
        list[ValueGroup],
        Field(title="Cell types to make", json_schema_extra=widget("value_groups")),
    ]
    """Values such as 1, 4 or a range such as 2 to 5."""
    replace: Annotated[bool, Field(title="Replace cell types with these names")] = False


@analysis("Make cell types from channel values", "Cell types and channels")
def cell_types_from_values(context: Context, options: ChannelTypesOptions) -> Result:
    """Make cell types from classes that other software saved as a channel."""
    _different_names([group.name for group in options.groups])
    rows = []
    for sample in context.choose(options.samples):
        values = (
            sample.column(options.channel) if options.channel in sample.column_names() else None
        )
        if values is None:
            raise ValueError(f"{sample.name} has no channel called {options.channel}")
        for group in options.groups:
            label = group.name.strip()
            found = np.zeros(len(sample), dtype=np.bool_)
            for part in group.values.split(","):
                low, _, high = part.partition(" to ")
                try:
                    found |= (values >= float(low)) & (values <= float(high or low))
                except ValueError:
                    raise ValueError(f"Write values such as 1, 4 or 2 to 5, not {part!r}") from None
            make_cell_type(sample, (label,), found, options.replace)
            rows.append([sample.name, label, int(found.sum())])
    table = DataTable("Cell types", ["Sample", "Cell type", "Cells"], rows)
    return Result(tables=[table], changed=True)


def model_settings(model: Model) -> DataTable:
    rows = [[key.replace("_", " ").capitalize(), str(v)] for key, v in model.options.items()]
    return DataTable(model.name, ["Setting", "Value"], rows)
