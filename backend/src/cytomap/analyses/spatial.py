"""Measure where cells are compared with each other, and with drawings, regions and surfaces."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field
from scipy.spatial import cKDTree

from cytomap.analyses import plots
from cytomap.analyses.base import (
    CellType,
    CellTypes,
    ChannelName,
    Context,
    DataTable,
    DrawingNames,
    Figure,
    Options,
    Result,
    SampleIds,
    SurfaceName,
    SurfaceNames,
    analysis,
    when,
    widget,
)
from cytomap.analyses.common import (
    RegionGroups,
    SampleHandling,
    members,
    new_name,
    region_groups,
    sample_groups,
)
from cytomap.core import distances as measure
from cytomap.core import surfaces
from cytomap.core.editing import inside_shape, set_channel, set_gate, set_neighbourhoods
from cytomap.core.provenance import carry_over
from cytomap.core.sample import GatePath, Neighbourhoods, Sample, Surface

SECTION = "Distances and patterns"
OptionalModel = Annotated[str, Field(json_schema_extra=widget("model", optional=True))]
OptionalSurface = Annotated[str, Field(json_schema_extra=widget("surface", optional=True))]


class DistanceOptions(Options):
    samples: SampleIds
    cell_types: CellTypes = []
    drawings: DrawingNames = []
    surfaces: SurfaceNames = []
    regions_from: Annotated[OptionalModel, Field(title="Regions from")] = ""
    density: Annotated[bool, Field(title="Also count nearby cells")] = False
    radius: Annotated[
        float, Field(gt=0, title="Count cells within", json_schema_extra=when(density=True))
    ] = 50


@analysis("Measure distances", SECTION)
def distances(context: Context, options: DistanceOptions) -> Result:
    """Find how far every cell is from other cells, drawings, surfaces and regions.

    Each distance becomes a channel. Distances to outlines and surfaces are positive inside and
    negative outside. A cell's distance to its own type is to the nearest other cell. Neighbourhoods
    average these distances.
    """
    if not (options.cell_types or options.drawings or options.surfaces or options.regions_from):
        raise ValueError("Choose something to measure the distance to")
    samples = context.choose(options.samples)
    result = Result(changed=True)
    rows = []
    for number, sample in enumerate(samples):
        context.progress(number / len(samples), f"Measuring distances in {sample.name}")
        found: dict[str, np.ndarray] = {}
        points = sample.positions()
        for cell_type in options.cell_types:
            member = members(sample, [cell_type])
            label = "/".join(cell_type.path)
            found[f"Distance to {label}"] = measure.to_other_members(points, member)
            if not member.any():
                result.notes.append(f"{sample.name} has no {label} cells, so distances are blank")
            if options.density:
                name = f"{label} within {options.radius:g}"
                found[name] = measure.count_within(points, member, options.radius)
        for name in options.drawings:
            if name not in context.drawings:
                raise ValueError(f"There is no drawing called {name}")
            drawing = context.drawings[name]
            if drawing.kind == "spots":
                spots = np.array(drawing.parts[0], dtype=np.float64)
                used = spots.shape[1]  # They have a Z only if one was typed.
                distance = measure.to_nearest(points[:, :used], spots[:, :used])
            else:
                outlines = [np.array(part, dtype=np.float64)[:, :2] for part in drawing.parts]
                distance = measure.to_polygons(points[:, :2], outlines)
            found[f"Distance to {name} ({drawing.kind})"] = distance
        for name in options.surfaces:
            if name not in sample.surfaces:
                result.notes.append(f"{sample.name} has no surface called {name}")
                continue
            shape = sample.surfaces[name]
            found[f"Distance to {name} (surface)"] = surfaces.signed_distance(
                shape, on_axes(sample, shape)
            )
        if options.regions_from:
            model = context.model(options.regions_from)
            divided = model.data == "cells" or model.data in sample.neighbourhoods
            if divided and model.name in (table := sample.table(model.data)).labels:
                # Neighbourhoods through the whole thickness are at every depth.
                used = table.dimensions if isinstance(table, Neighbourhoods) else 3
                for region, title in enumerate(distinct(model.names), 1):
                    centres = table.positions()[table.labels[model.name] == region]
                    found[f"Distance to {title} ({model.name})"] = measure.to_nearest(
                        points[:, :used], centres[:, :used]
                    )
            else:
                result.notes.append(
                    f"{sample.name} has not been divided using {model.name}, so distances to "
                    "its regions were not measured"
                )
        for name, values in found.items():
            note_detached(result, sample, name, set_channel(sample, name, values))
            known = values[np.isfinite(values)]
            middle = float(np.median(known)) if len(known) else None
            rows.append([sample.name, name, middle])
    result.tables.append(DataTable("New channels", ["Sample", "Channel", "Median"], rows))
    return result


def distinct(names: Sequence[str]) -> list[str]:
    """Add a number to any names that are used more than once, making sure that it is unused."""
    names, taken, result = list(names), set(names), []
    for number, name in enumerate(names, 1):
        made = name
        if names.count(name) > 1:
            while made in taken:
                made, number = f"{name} ({number})", number + 1  # noqa: PLW2901
            taken.add(made)
        result.append(made)
    return result


def note_detached(result: Result, sample: Sample, channel: str, gates: list[str]) -> None:
    if gates:
        result.notes.append(
            f"{sample.name}: {', '.join(gates)} kept their cells, but were drawn on the earlier "
            f"{channel}, so they can no longer be adjusted"
        )


def on_axes(sample: Sample, surface: Surface) -> np.ndarray:
    if missing := [axis for axis in surface.axes if axis not in sample.channels]:
        raise ValueError(f"{sample.name} has no channel called {missing[0]}")
    return np.column_stack([sample.channels[axis] for axis in surface.axes])


SURFACES = "Surfaces and random cells"
Alpha = Annotated[float, Field(gt=0, title="Radius")]


class SurfaceShape(Options):
    radius: Alpha = 100
    """Smaller values follow the cells more closely. Larger values bridge wider gaps."""
    smallest_region: Annotated[float, Field(ge=0, title="Leave out pieces smaller than")] = 50
    largest_hole: Annotated[float, Field(ge=0, title="Fill holes up to")] = 50
    use_depth: Annotated[bool, Field(title="Make a 3D surface")] = False
    """Areas and volumes are in square or cubic units of the cell positions."""


class SurfaceOptions(SurfaceShape):
    samples: SampleIds
    cell_types: CellTypes = []
    """Leave empty to use every cell."""
    name: Annotated[str, Field(title="Name for the surface")] = "Tissue"
    x: Annotated[ChannelName, Field(title="Across")] = "X"
    y: Annotated[ChannelName, Field(title="Up")] = "Y"
    z: Annotated[ChannelName, Field(title="Depth", json_schema_extra=when(use_depth=True))] = "Z"
    """Choose other channels to wrap cells on another plot, such as UMAP 1 and UMAP 2."""


def _surface_table(rows: list[list[object]]) -> DataTable:
    columns = ["Sample", "Surface", "Area or volume", "Outline or outside area", "2D or 3D"]
    return DataTable("Surfaces", columns, rows)


def _describe(sample: Sample, name: str) -> list[object]:
    surface = sample.surfaces[name]
    return [sample.name, name, surface.size, surface.edge, f"{len(surface.axes)}D"]


@analysis("Make a surface around cells", SURFACES)
def surface(context: Context, options: SurfaceOptions) -> Result:
    """Wrap a surface around cells, such as the edge of the tissue or of a follicle."""
    name = new_name(options.name, ())
    samples = context.choose(options.samples)
    made = []
    for i, sample in enumerate(samples):
        context.progress(i / len(samples), f"Wrapping {sample.name}")
        axes = _chosen_axes(sample, options.x, options.y, options.z if options.use_depth else None)
        points = np.column_stack([sample.channels[a] for a in axes])
        points = points[members(sample, options.cell_types)]
        source = ", ".join("/".join(c.path) for c in options.cell_types) or "All cells"
        made.append(_wrap(sample, points, options, source, axes))
    for sample, shape in zip(samples, made, strict=True):
        sample.surfaces[name] = shape
    rows = [_describe(sample, name) for sample in samples]
    return Result(tables=[_surface_table(rows)], changed=True)


def _chosen_axes(sample: Sample, x: str, y: str, z: str | None) -> tuple[str, ...]:
    axes = tuple(axis for axis in (x, y, z) if axis is not None)
    if len(set(axes)) < len(axes):
        raise ValueError("Choose a different channel for each direction")
    if missing := [axis for axis in axes if axis not in sample.channels]:
        raise ValueError(f"{sample.name} has no channel called {missing[0]}")
    # A flat sample cannot have a solid surface.
    if z is not None and not np.nanmax(sample.channels[z]) > np.nanmin(sample.channels[z]):
        return axes[:2]
    return axes


def _wrap(
    sample: Sample,
    points: np.ndarray,
    options: SurfaceShape,
    source: str,
    axes: tuple[str, ...],
) -> Surface:
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError(f"{sample.name} has no cells to wrap")
    try:
        return surfaces.alpha_shape(
            points,
            options.radius,
            options.smallest_region,
            options.largest_hole,
            axes=axes,
            source=source,
        )
    except ValueError as error:
        raise ValueError(f"{sample.name}: {error}") from None


class RegionSurfaceOptions(SurfaceShape):
    samples: SampleIds
    model: Annotated[str, Field(title="Regions from", json_schema_extra=widget("model"))]


@analysis("Make surfaces around regions", SURFACES)
def region_surfaces(context: Context, options: RegionSurfaceOptions) -> Result:
    """Wrap a surface around each region. Twice the neighbourhood radius is a good radius."""
    model = context.model(options.model)
    result = Result(changed=True)
    rows = []
    samples = context.choose(options.samples)
    for i, sample in enumerate(samples):
        context.progress(i / len(samples), f"Wrapping regions in {sample.name}")
        table = sample.table(model.data)
        if model.name not in table.labels:
            result.notes.append(f"{sample.name} has not been divided using {model.name}")
            continue
        # Surfaces from an earlier version of these regions would be out of date.
        for name in [n for n in sample.surfaces if n.startswith(f"{model.name}: ")]:
            del sample.surfaces[name]
        deep = options.use_depth
        if deep and isinstance(table, Neighbourhoods) and table.dimensions == 2:
            deep = False
            result.notes.append(
                f"{sample.name}: these neighbourhoods go through the whole thickness, so the "
                "surfaces are 2D"
            )
        axes = _chosen_axes(sample, "X", "Y", "Z" if deep else None)
        for region, title in enumerate(distinct(model.names), 1):
            name = f"{model.name}: {title}"
            points = table.positions()[table.labels[model.name] == region, : len(axes)]
            try:
                sample.surfaces[name] = _wrap(sample, points, options, name, axes)
            except ValueError:
                result.notes.append(f"{sample.name}: {title} is too small or spread out to wrap")
                continue
            rows.append(_describe(sample, name))
    result.tables.append(_surface_table(rows))
    return result


Side = Annotated[Literal["Inside", "Outside"], Field(title="Keep cells")]


class InsideOptions(Options):
    samples: SampleIds
    surface: Annotated[SurfaceName, Field(title="Surface")]
    side: Side = "Inside"
    parents: Annotated[CellTypes, Field(title="Split these cell types")] = []
    """Leave empty to use every cell."""
    name: Annotated[str, Field(title="Name for the new cell type")] = "Inside surface"
    replace: Annotated[bool, Field(title="Replace a cell type with this name")] = False


@analysis("Make a cell type from a surface", SURFACES)
def inside_surface(context: Context, options: InsideOptions) -> Result:
    """Find which cells are inside or outside a surface."""
    name = new_name(options.name, ())
    rows = []
    for sample in _with_surface(context, options.samples, options.surface):
        shape = sample.surfaces[options.surface]
        points = on_axes(sample, shape)
        found = surfaces.inside(shape, points)
        if options.side == "Outside":
            found = ~found & np.isfinite(points).all(axis=1)
        parents: list[CellType | None] = [*options.parents] or [None]
        for parent in parents:
            within = found if parent is None else found & members(sample, [parent])
            path = (*(parent.path if parent else ()), name)
            make_cell_type(sample, path, within, options.replace)
            rows.append([sample.name, "/".join(path), int(within.sum())])
    table = DataTable("Cell types", ["Sample", "Cell type", "Cells"], rows)
    return Result(tables=[table], changed=True)


def _with_surface(context: Context, ids: list[int], name: str) -> list[Sample]:
    samples = context.choose(ids)
    if missing := [s.name for s in samples if name not in s.surfaces]:
        raise ValueError(f"There is no surface called {name} in {', '.join(missing)}")
    return samples


class SubsurfaceOptions(Options):
    samples: SampleIds
    surface: Annotated[SurfaceName, Field(title="Surface to cut")]
    side: Annotated[Literal["Inside", "Outside"], Field(title="Keep the part")] = "Inside"
    other: Annotated[SurfaceName, Field(title="Of this other surface")]
    name: Annotated[str, Field(title="Name for the new surface")] = "Part"


@analysis("Cut one surface with another", SURFACES)
def subsurface(context: Context, options: SubsurfaceOptions) -> Result:
    """Make a surface from the part of one that is inside or outside another."""
    name = new_name(options.name, ())
    rows = []
    for sample in _with_surface(context, options.samples, options.surface):
        if options.other not in sample.surfaces:
            raise ValueError(f"{sample.name} has no surface called {options.other}")
        shape, other = sample.surfaces[options.surface], sample.surfaces[options.other]
        if shape.axes != other.axes:
            raise ValueError("Both surfaces must be drawn on the same channels")
        cells = on_axes(sample, shape)
        try:
            made = surfaces.cut(shape, other, options.side == "Inside", cells)
        except ValueError as error:
            raise ValueError(f"{sample.name}: {error}") from None
        made.source = f"{options.surface} {options.side.lower()} {options.other}"
        sample.surfaces[name] = made
        rows.append(_describe(sample, name))
    return Result(tables=[_surface_table(rows)], changed=True)


class SurfaceSizes(Options):
    samples: SampleIds


@analysis("List surface sizes", SURFACES)
def surface_sizes(context: Context, options: SurfaceSizes) -> Result:
    """Show the area or volume of every surface."""
    samples = context.choose(options.samples)
    return Result(tables=[_surface_table([_describe(s, n) for s in samples for n in s.surfaces])])


class RandomOptions(Options):
    samples: SampleIds
    number: Annotated[int, Field(ge=1, le=5_000_000, title="Number of cells in each sample")] = (
        10_000
    )
    surface: Annotated[OptionalSurface, Field(title="Only inside this surface")] = ""
    limits: Annotated[
        str, Field(title="Limits", json_schema_extra=widget("text", placeholder="0, 100, 0, 100"))
    ] = ""
    """Lowest and highest across, up and, if needed, depth. Blank covers each whole sample."""
    x: Annotated[ChannelName, Field(title="Across")] = "X"
    y: Annotated[ChannelName, Field(title="Up")] = "Y"
    z: Annotated[ChannelName, Field(title="Depth")] = "Z"
    name: Annotated[str, Field(title="Name for the new cell type")] = "Random cells"
    seed: Annotated[int, Field(ge=0, title="Random seed")] = 0


@analysis("Add random cells", SURFACES)
def random_cells(context: Context, options: RandomOptions) -> Result:
    """Scatter made-up cells evenly, to compare with where the real cells are.

    They are added to the sample, so they also count towards "all cells". Every other value is
    blank, so measure distances again to include them. Without a surface they fill a rectangle,
    including any empty space around the tissue.
    """
    name = new_name(options.name, ())
    try:
        given = [float(part) for part in options.limits.replace(",", " ").split()]
    except ValueError:
        raise ValueError("Write the limits as numbers, such as 0, 100, 0, 100") from None
    if len(given) not in (0, 4, 6):
        raise ValueError("Give four limits for X and Y, or six to include Z")
    samples = context.choose(options.samples)
    if options.surface:
        _with_surface(context, options.samples, options.surface)
    for sample in samples:
        if (name,) in sample.gates:
            raise ValueError(f"{sample.name} already has a cell type called {name}")
    cleared = any(sample.neighbourhoods for sample in samples)
    for number, sample in enumerate(samples):
        random = np.random.default_rng([options.seed, number])
        axes = (options.x, options.y, options.z)
        if len(set(axes)) < 3 or not set(axes) <= set(sample.channels):
            raise ValueError(f"Choose three different channels that {sample.name} has")
        points = np.column_stack([sample.channels[axis] for axis in axes])
        low, high = np.nanmin(points, axis=0), np.nanmax(points, axis=0)
        for i in range(len(given) // 2):
            low[i], high[i] = given[2 * i], given[2 * i + 1]
        placed = np.empty((0, 3))
        for _ in range(1000):
            context.progress(number / len(samples), f"Placing cells in {sample.name}")
            more = random.uniform(low, high, (max(options.number, 1000), 3))
            if options.surface:
                shape = sample.surfaces[options.surface]
                if not set(shape.axes) <= set(axes):
                    raise ValueError("That surface was drawn on other channels")
                more = more[surfaces.inside(shape, more[:, [axes.index(a) for a in shape.axes]])]
            placed = np.vstack([placed, more])[: options.number]
            if len(placed) == options.number:
                break
        else:
            raise ValueError(f"The surface in {sample.name} is too small to fill")
        add_cells(sample, {axis: placed[:, i] for i, axis in enumerate(axes)}, (name,))
    result = Result(changed=True)
    if cleared:
        result.notes.append(CLEARED)
    return result


CLEARED = "Neighbourhoods and their regions were cleared. Make them again to include the new cells"


def add_cells(sample: Sample, channels: dict[str, np.ndarray], gate: tuple[str, ...]) -> None:
    """Add rows belonging to one cell type. Anything not given is blank.

    Neighbourhoods are cleared, since their totals would not include the new cells.
    """
    old, extra = len(sample), len(next(iter(channels.values())))
    # Dictionaries of columns are changed below, but not the columns in them.
    before = replace(
        sample,
        channels=dict(sample.channels),
        gates=dict(sample.gates),
        labels=dict(sample.labels),
    )
    for name, values in sample.channels.items():
        sample.channels[name] = np.concatenate([values, channels.get(name, np.full(extra, np.nan))])
    for path, member in sample.gates.items():
        sample.gates[path] = np.concatenate([member, np.zeros(extra, dtype=np.bool_)]) > 0
    for name, labels in sample.labels.items():
        sample.labels[name] = np.concatenate([labels, np.zeros(extra, dtype=labels.dtype)])
    new = np.zeros(old + extra, dtype=np.bool_)
    new[old:] = True
    if gate in sample.gates:
        new |= sample.gates[gate].astype(np.bool_)
    sample.gates[gate] = new
    # Drawn cell types include any new cells inside their outlines.
    for path in sorted(sample.shapes, key=len):
        if path == gate:
            continue
        inside = inside_shape(sample, sample.shapes[path])
        parent = path[:-1]
        while parent and parent not in sample.gates:
            parent = parent[:-1]
        if parent:
            inside &= sample.gates[parent]
        sample.gates[path][old:] = inside[old:]
    carry_over(sample, before)
    # Afterwards, so that regions within those of the neighbourhoods are out of date without them.
    for scan in list(sample.neighbourhoods):
        set_neighbourhoods(sample, scan, None)


def make_cell_type(sample: Sample, path: GatePath, member: np.ndarray, replace: bool) -> None:
    if path in sample.gates and not replace:
        raise ValueError(
            f"{sample.name} already has a cell type called {'/'.join(path)}. "
            "Choose another name, or tick Replace"
        )
    set_gate(sample, path, member)


class NearestOptions(Options):
    samples: SampleIds
    handling: SampleHandling = "Each sample"
    cell_types: CellTypes
    """Only cells of these types are used, as the centres and as the neighbours."""
    model: Annotated[OptionalModel, Field(title="Only within regions of")] = ""
    regions: RegionGroups = ""
    neighbours: Literal["Nearest cells", "All cells within a distance"] = "Nearest cells"
    count: Annotated[
        int,
        Field(ge=1, title="Number of cells", json_schema_extra=when(neighbours="Nearest cells")),
    ] = 10
    distance: Annotated[
        float,
        Field(
            gt=0, title="Distance", json_schema_extra=when(neighbours="All cells within a distance")
        ),
    ] = 50
    include_itself: Annotated[bool, Field(title="Count each cell as its own neighbour")] = False
    """As the MATLAB version did."""
    scale: Annotated[Literal["Fold change - 1", "Log2 fold change"], Field(title="Show")] = (
        "Fold change - 1"
    )
    save: Annotated[bool, Field(title="Save each cell's neighbours as channels")] = False


@analysis("Nearest neighbours", SECTION)
def nearest_neighbours(context: Context, options: NearestOptions) -> Result:
    """Find which cell types are found next to each other more or less often than expected.

    Rows are the cells at the centre and columns are their neighbours. Expected values assume that
    neighbours are a random selection of the other chosen cells in the same sample, allowing for the
    cell itself if that is counted. There is no significance test.
    """
    types = options.cell_types
    if not types:
        raise ValueError("Choose at least one cell type")
    names = ["/".join(c.path) for c in types]
    samples = context.choose(options.samples)
    if options.model:
        groups = region_groups(options.regions, context.model(options.model))
    else:
        groups = [("", [])]
    result = Result(changed=options.save)
    saved = [np.full((len(s), len(types)), np.nan) for s in samples]
    folds: dict[tuple[str, str], np.ndarray] = {}
    handled = sample_groups(samples, options.handling)
    for sample_name, indices in handled:
        for region_name, regions in groups:
            shares, flags, chances = [], [], []
            for i in indices:
                sample = samples[i]
                context.progress(i / len(samples), f"Finding neighbours in {sample.name}")
                member = np.column_stack([members(sample, [c]) for c in types])
                used = member.any(axis=1) & np.isfinite(sample.positions()).all(axis=1)
                if options.model:
                    if options.model not in sample.labels:
                        raise ValueError(
                            f"{sample.name} has not been divided using {options.model}"
                        )
                    used &= np.isin(sample.labels[options.model], regions)
                # Each sample is searched alone, since its positions are unrelated to the others.
                share, sizes = _neighbour_share(sample.positions()[used], member[used], options)
                saved[i][used] = share
                shares.append(share)
                flags.append(member[used])
                chances.append(_chance(member[used], options.include_itself, sizes))
            title = ", ".join(part for part in (sample_name, region_name) if part)
            share, flag = np.concatenate(shares), np.concatenate(flags)
            chance = np.concatenate(chances)
            if not len(share):
                result.notes.append(f"{title}: no cells of these types")
                continue
            known = np.isfinite(share).all(axis=1)
            centres = [known & flag[:, a] for a in range(len(types))]
            blank = np.full(len(types), np.nan)
            mean, expected = (
                np.array([v[rows].mean(axis=0) if rows.any() else blank for rows in centres])
                for v in (share, chance)
            )
            if few := [n for n, rows in zip(names, centres, strict=True) if 0 < rows.sum() < 20]:
                result.notes.append(
                    f"{title or 'All cells'}: fewer than 20 {', '.join(few)} cells, so their "
                    "values are unreliable"
                )
            with np.errstate(divide="ignore", invalid="ignore"):
                fold = mean / np.where(expected > 0, expected, np.nan)
                shown = np.log2(fold) if options.scale == "Log2 fold change" else fold - 1
            shown[~np.isfinite(shown)] = np.nan
            folds[sample_name, region_name] = shown
            result.figures.append(
                plots.heatmap(
                    f"{title}: compared with chance",
                    shown,
                    names,
                    names,
                    centre=0,
                    label=options.scale,
                    x="Neighbour",
                    y="Centre",
                )
            )
            result.figures.append(
                plots.heatmap(
                    f"{title}: share of neighbours",
                    100 * mean,
                    names,
                    names,
                    label="% of neighbours",
                    x="Neighbour",
                    y="Centre",
                )
            )
            result.tables.append(plots.matrix_table(f"{title}: fold", shown, names, names))
            result.tables.append(
                plots.matrix_table(f"{title}: % of neighbours", 100 * mean, names, names)
            )
    add_differences(result, folds, names, names, options.scale)
    if options.save:
        for sample, values in zip(samples, saved, strict=True):
            for name, column in zip(names, values.T, strict=True):
                label = f"Neighbours that are {name}"
                note_detached(result, sample, label, set_channel(sample, label, column))
    return result


def add_differences(
    result: Result,
    values: dict[tuple[str, str], np.ndarray],
    columns: list[str],
    rows: list[str],
    label: str,
) -> None:
    """Compare the first group with each later one, by region and by sample."""
    sample_names = list(dict.fromkeys(key[0] for key in values))
    region_names = list(dict.fromkeys(key[1] for key in values))
    pairs = [((s, region_names[0]), (s, other)) for s in sample_names for other in region_names[1:]]
    pairs += [((sample_names[0], r), (s, r)) for s in sample_names[1:] for r in region_names]
    for one, two in pairs[:40]:
        if one in values and two in values:
            title = f"{', '.join(filter(None, one))} minus {', '.join(filter(None, two))}"
            difference = values[one] - values[two]
            result.figures.append(
                plots.heatmap(
                    title, difference, columns, rows, centre=0, label=f"Difference in {label}"
                )
            )
            result.tables.append(plots.matrix_table(title, difference, columns, rows))


def _chance(member: np.ndarray, itself: bool, sizes: np.ndarray) -> np.ndarray:
    """The share of each type expected among each cell's ``sizes`` neighbours."""
    others = (member.sum(axis=0) - member) / max(len(member) - 1, 1)
    if not itself:
        return np.asarray(others)
    # One neighbour is always the cell itself, which matters most for rare types.
    sizes = np.maximum(sizes, 1)[:, None]
    return np.asarray((member + (sizes - 1) * others) / sizes)


def _neighbour_share(
    points: np.ndarray, member: np.ndarray, options: NearestOptions
) -> tuple[np.ndarray, np.ndarray]:
    """For each cell, the fraction of its neighbours that are of each type, and their number."""
    n, itself = len(points), options.include_itself
    share = np.full(member.shape, np.nan)
    sizes = np.zeros(n)
    if not n or (n < 2 and not itself):
        return share, sizes
    flags = member.astype(np.float64)
    tree = cKDTree(points)
    for start in range(0, n, 20_000):
        rows = np.arange(start, min(start + 20_000, n))
        if options.neighbours == "Nearest cells":
            k = min(options.count + (not itself), n)
            near = tree.query(points[rows], k=np.arange(1, k + 1), workers=-1)[1]
            total = flags[near].sum(axis=1)
            # Cells in exactly the same place may be listed first, so check that itself is there.
            has_itself = (near == rows[:, None]).any(axis=1)
            if itself:
                total += np.where(has_itself[:, None], 0, flags[rows] - flags[near[:, -1]])
            else:
                total -= np.where(has_itself[:, None], flags[rows], flags[near[:, -1]])
            sizes[rows] = k - (not itself)
            share[rows] = total / (k - (not itself))
        else:
            lists = tree.query_ball_point(points[rows], options.distance, workers=-1)
            counts = np.array([len(found) for found in lists])
            where = np.repeat(np.arange(len(rows)), counts)
            everyone = np.concatenate(lists).astype(np.intp)
            total = np.column_stack(
                [np.bincount(where, flags[everyone, j], len(rows)) for j in range(flags.shape[1])]
            )
            if not itself:
                total, counts = total - flags[rows], counts - 1
            sizes[rows] = counts
            with np.errstate(invalid="ignore"):
                share[rows] = np.where(counts[:, None] > 0, total / counts[:, None], np.nan)
    return share, sizes


class RipleyOptions(Options):
    samples: SampleIds
    cell_types: CellTypes
    start: Annotated[float, Field(ge=0, title="Shortest distance")] = 5
    stop: Annotated[float, Field(gt=0, title="Longest distance")] = 500
    steps: Annotated[int, Field(ge=1, le=500, title="Number of steps")] = 25
    window: Annotated[
        Literal["Rectangle around all cells", "Rectangle around each cell type", "Surface"],
        Field(title="Area to consider"),
    ] = "Rectangle around all cells"
    surface: Annotated[
        str, Field(title="Surface", json_schema_extra=widget("surface") | when(window="Surface"))
    ] = ""
    reference: Annotated[
        str,
        Field(title="Compare with", json_schema_extra=widget("cell_type", optional=True)),
    ] = ""
    repeats: Annotated[int, Field(ge=0, le=200, title="Random selections to compare with")] = 19
    """Cells of any type, chosen at random. They show what the shape of the tissue does alone."""


@analysis("Ripley's clustering", SECTION)
def ripley(context: Context, options: RipleyOptions) -> Result:
    """Measure whether each cell type is clustered or spread out, at a range of distances.

    Compare each average with the band of the same colour, which shows as many cells chosen at
    random from the same area. Above it, cells are clustered; below it, they are spread out. L also
    depends on the shape of the tissue. It is worked out in 2D, without correcting for edges.
    """
    if options.stop <= options.start:
        raise ValueError("The longest distance must be more than the shortest")
    if not options.cell_types:
        raise ValueError("Choose at least one cell type")
    samples = context.choose(options.samples)
    if options.window == "Surface":
        _with_surface(context, options.samples, options.surface)
    reach = np.linspace(options.start, options.stop, options.steps + 1)
    names = ["/".join(c.path) for c in options.cell_types]
    curves = np.full((len(samples), len(names), len(reach)), np.nan)
    tries = np.full((len(samples), len(names), options.repeats, len(reach)), np.nan)
    rows, notes = [], []
    capped = []
    for s, sample in enumerate(samples):
        everyone = sample.positions()[:, :2]
        everyone = everyone[np.isfinite(everyone).all(axis=1)]
        if options.window == "Surface":
            shape = sample.surfaces[options.surface]
            if shape.axes != ("X", "Y"):
                raise ValueError("Use a 2D surface drawn on X and Y")
            everyone = everyone[surfaces.inside(shape, everyone)]
        width = float(np.ptp(everyone, axis=0).min()) if len(everyone) else 0
        if options.stop > width / 4:
            notes.append(
                f"{sample.name}: distances over {width / 4:,.0f} are more than a quarter of the "
                "tissue, where edges matter most"
            )
        for t, cell_type in enumerate(options.cell_types):
            done = (s * len(names) + t) / curves[..., 0].size
            context.progress(done, f"Measuring {names[t]} in {sample.name}")
            points = sample.positions()[members(sample, [cell_type]), :2]
            points = points[np.isfinite(points).all(axis=1)]
            if options.window == "Surface":
                points = points[surfaces.inside(shape, points)]
                area = shape.size
            else:
                box = everyone if options.window.endswith("all cells") else points
                area = float(np.ptp(box, axis=0).prod()) if len(box) else 0
            n = len(points)
            low = high = np.full(len(reach), np.nan)
            pool = everyone
            if options.window.endswith("each cell type") and n:
                within = (everyone >= points.min(axis=0)) & (everyone <= points.max(axis=0))
                pool = everyone[within.all(axis=1)]
            if n > 1:
                pairs = _pairs_within(points, reach, context, done)
                curves[s, t] = np.sqrt(area * pairs / (np.pi * n * (n - 1)))
                if options.repeats:
                    random = np.random.default_rng([s, t])
                    if n == len(pool):  # Any selection would be the same cells.
                        tries[s, t] = curves[s, t]
                    elif n > MOST_RANDOM:
                        capped.append(f"{names[t]} in {sample.name}")
                    else:
                        for i in range(options.repeats):
                            some = pool[random.choice(len(pool), n, replace=False)]
                            found = _pairs_within(some, reach, context, done)
                            tries[s, t, i] = np.sqrt(area * found / (np.pi * n * (n - 1)))
                    low, high = tries[s, t].min(axis=0), tries[s, t].max(axis=0)
                for i, distance in enumerate(reach):
                    own = [distance, int(pairs[i]), curves[s, t, i], low[i], high[i]]
                    rows.append([sample.name, sample.group, names[t], *own])
    if capped:
        notes.append(
            f"There is no random band for {', '.join(capped)}, because choosing more than "
            f"{MOST_RANDOM:,} cells many times would take too long"
        )
    heading = ["Sample", "Group", "Cell type", "Distance", "Pairs", "L"]
    heading += ["Lowest at random", "Highest at random"]
    result = Result(tables=[DataTable("Ripley", heading, rows)], notes=notes)
    partly = [
        (group, name)
        for group in sorted({s.group for s in samples})
        for t, name in enumerate(names)
        if (own := [i for i, s in enumerate(samples) if s.group == group])
        and _lacks_some(curves[own, t], tries[own, t])
        and np.isfinite(tries[own, t]).any()
    ]
    if partly:
        listed = ", ".join(f"{name} in group {group}" for group, name in partly)
        result.notes.append(
            f"There is no band for {listed}, since not every sample has one. The table has those "
            "of the other samples"
        )
    result.figures += _ripley_figures("Ripley's L", curves, reach, names, samples, tries)
    if options.reference:
        if options.reference not in names:
            raise ValueError("Compare with one of the chosen cell types")
        against = curves - curves[:, [names.index(options.reference)]]
        title = f"Difference from {options.reference}"
        result.figures += _ripley_figures(title, against, reach, names, samples, None)
    return result


def _pairs_within(
    points: np.ndarray, reach: np.ndarray, context: Context, done: float
) -> np.ndarray:
    """Ordered pairs of different cells closer than each distance."""
    tree = cKDTree(points)
    # Counting pairs of trees avoids listing them, which could need billions.
    counts = np.zeros(len(reach), dtype=np.int64)
    parts = np.array_split(points[np.lexsort(points.T)], max(1, len(points) // 5000))
    for part in parts:
        context.progress(done)
        counts += cKDTree(part).count_neighbors(tree, np.nextafter(reach, 0))
    return counts - len(points)


def _ripley_figures(
    title: str,
    curves: np.ndarray,
    reach: np.ndarray,
    names: list[str],
    samples: list[Sample],
    tries: np.ndarray | None,
) -> list[Figure]:
    """``tries`` has the random selections for each sample and cell type."""
    figures = []
    for group in sorted({s.group for s in samples}):
        rows = np.array([s.group == group for s in samples])
        traces = []
        for t, name in enumerate(names):
            colour = plots.CATEGORICAL[t % len(plots.CATEGORICAL)]
            own = curves[rows, t]
            for curve, sample in zip(own, [s for s in samples if s.group == group], strict=True):
                traces.append(
                    plots.points(
                        reach,
                        curve,
                        f"{name}, {sample.name}",
                        colour,
                        showlegend=False,
                        opacity=0.5,
                    )
                )
            traces.append(plots.points(reach, _mean(own), name, colour, "lines"))
            if (
                tries is None
                or not np.isfinite(tries[rows, t]).any()
                or _lacks_some(own, tries[rows, t])
            ):
                continue
            # An average varies less than one sample does, so compare it with averages.
            averages = _mean(tries[rows, t])
            look: dict[str, Any] = {"line": {"width": 0}, "fillcolor": f"{colour}33"}
            low, high = averages.min(axis=0), averages.max(axis=0)
            behind = [
                plots.points(reach, low, "", mode="lines", showlegend=False, **look),
                plots.points(reach, high, f"{name}, chosen at random", mode="lines", **look)
                | {"fill": "tonexty"},
            ]
            traces[:0] = behind
        figures.append(plots.figure(f"{title}, group {group}", traces, "Distance", title))
    return figures


def _lacks_some(curves: np.ndarray, tries: np.ndarray) -> bool:
    """Whether the band would describe fewer samples than the average line does."""
    measured = np.isfinite(curves).any(axis=1)
    return bool((measured & ~np.isfinite(tries).any(axis=(1, 2))).any())


def _mean(values: np.ndarray) -> np.ndarray:
    """Average over the samples that have a value."""
    known = np.isfinite(values).sum(axis=0)
    return np.where(known, np.nansum(values, axis=0) / np.maximum(known, 1), np.nan)


MOST_RANDOM = 30_000


class DispersionOptions(Options):
    samples: SampleIds
    cell_types: CellTypes
    surface: Annotated[OptionalSurface, Field(title="Tissue surface")] = ""
    """Without one, the tissue is taken as a shape drawn around all of the cells."""
    seed: Annotated[int, Field(ge=0, title="Random seed")] = 0


@analysis("Dispersion", SECTION)
def dispersion(context: Context, options: DispersionOptions) -> Result:
    """Summarise in one number whether each cell type is clustered or evenly spread.

    Clark-Evans is 1 for randomly placed cells, less if clustered and more if evenly spread. It is
    corrected for the edges of the tissue. Eberhardt is about 1.27 for randomly placed cells, more
    if clustered and less if evenly spread. Tissue that is denser in places looks clustered by
    itself, so the table also gives both for as many cells of any type, chosen at random.
    """
    samples = context.choose(options.samples)
    if not options.cell_types:
        raise ValueError("Choose at least one cell type")
    if options.surface:
        _with_surface(context, options.samples, options.surface)
    names = ["/".join(c.path) for c in options.cell_types]
    clark, eberhardt = (np.full((len(samples), len(names)), np.nan) for _ in range(2))
    rows = []
    for s, sample in enumerate(samples):
        context.progress(s / len(samples), f"Measuring {sample.name}")
        xy = sample.positions()[:, :2]
        xy = xy[np.isfinite(xy).all(axis=1)]
        shape = (
            sample.surfaces[options.surface]
            if options.surface
            else surfaces.alpha_shape(xy, surfaces.usual_reach(xy), largest_hole=np.inf)
        )
        if shape.axes != ("X", "Y"):
            raise ValueError("Use a 2D surface drawn on X and Y")
        # The extra number keeps these different from cells added by "Add random cells".
        random = np.random.default_rng([options.seed, s, 1])
        low, high = shape.points.min(axis=0), shape.points.max(axis=0)
        spots = random.uniform(low, high, (50_000, 2))
        spots = spots[surfaces.inside(shape, spots)]
        everyone = xy[surfaces.inside(shape, xy)]
        for t, cell_type in enumerate(options.cell_types):
            points = sample.positions()[members(sample, [cell_type]), :2]
            points = points[np.isfinite(points).all(axis=1)]
            points = points[surfaces.inside(shape, points)]
            if len(points) < 2 or not len(spots):
                continue
            tree = cKDTree(points)
            nearest = tree.query(points, k=2, workers=-1)[0][:, 1].mean()
            expected = _expected_nearest(len(points), shape, spots, random)
            clark[s, t] = nearest / expected
            eberhardt[s, t] = _eberhardt(tree, spots)
            some = everyone[random.choice(len(everyone), len(points), replace=False)]
            other = cKDTree(some)
            usual = other.query(some, k=2, workers=-1)[0][:, 1].mean() / expected
            rows.append(
                [sample.name, names[t], len(points), nearest, clark[s, t], eberhardt[s, t]]
                + [usual, _eberhardt(other, spots)]
            )
    result = Result(
        tables=[
            DataTable(
                "Dispersion",
                [
                    "Sample",
                    "Cell type",
                    "Cells",
                    "Average distance to nearest",
                    "Clark-Evans",
                    "Eberhardt",
                    "Clark-Evans, any cells",
                    "Eberhardt, any cells",
                ],
                rows,
            )
        ]
    )
    for title, values, expected in (
        ("Clark-Evans", clark, 1.0),
        ("Eberhardt", eberhardt, 4 / np.pi),
    ):
        traces = [
            plots.points(list(range(len(names))), values[s], sample.name)
            for s, sample in enumerate(samples)
        ]
        ends = [-0.5, len(names) - 0.5]
        line = {"dash": "dash", "color": "#888888"}
        traces.append(plots.points(ends, [expected] * 2, "Random", mode="lines", line=line))
        axis = {**plots.ticks(names), "tickangle": 45, "range": ends}
        result.figures.append(plots.figure(title, traces, axis, title))
    return result


def _expected_nearest(
    n: int, shape: Surface, spots: np.ndarray, random: np.random.Generator
) -> float:
    """Average distance to the nearest of n cells scattered evenly inside the surface."""
    if n * 4 > len(spots):
        return float(0.5 * np.sqrt(shape.size / n))  # Edges hardly matter for this many.
    repeats = min(400, max(10, 20_000 // n))
    found = []
    for _ in range(repeats):
        some = spots[random.choice(len(spots), n, replace=False)]
        found.append(cKDTree(some).query(some, k=2)[0][:, 1].mean())
    return float(np.mean(found))


def _eberhardt(tree: cKDTree, spots: np.ndarray) -> float:
    gap = tree.query(spots, workers=-1)[0]
    return float((gap**2).mean() / gap.mean() ** 2)
