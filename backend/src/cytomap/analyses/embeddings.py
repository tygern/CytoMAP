"""Draw similar cells or neighbourhoods close together."""

import hashlib
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from cytomap.analyses import plots
from cytomap.analyses.base import (
    Context,
    DataChoice,
    DataTable,
    Figure,
    Options,
    Result,
    SampleIds,
    WeightedCellTypes,
    WeightedChannels,
    analysis,
    when,
)
from cytomap.analyses.common import NormalisePer, features
from cytomap.analyses.spatial import note_detached
from cytomap.core import embedding
from cytomap.core.editing import set_channel
from cytomap.core.prepare import IntensityNormalisation, Normalisation
from cytomap.core.sample import SCAN_NAMES, DataType, Neighbourhoods, Sample

Method = Literal[
    "UMAP",
    "t-SNE",
    "PHATE",
    "Principal components",
    "Locally linear embedding",
    "Hessian locally linear embedding",
    "TSCAN",
]
Metric = Literal["euclidean", "manhattan", "chebyshev", "cosine", "correlation"]
LINEAR = "Locally linear embedding", "Hessian locally linear embedding"


class EmbeddingOptions(Options):
    name: Annotated[str, Field(title="Name for the new channels")] = ""
    """Blank uses the name of the method."""
    samples: SampleIds
    data: DataChoice = "raster"
    cell_types: WeightedCellTypes = []
    """For individual cells, these choose which cells to use, and only channels are compared."""
    channels: WeightedChannels = []
    counts: Annotated[
        Normalisation,
        Field(title="Cell type values", json_schema_extra=when(data=["raster", "cell"])),
    ] = Normalisation.STANDARDISED
    intensities: Annotated[IntensityNormalisation, Field(title="Channel values")] = (
        IntensityNormalisation.STANDARDISED
    )
    normalise_per: NormalisePer = "Sample"
    method: Annotated[Method, Field(title="Method")] = "UMAP"
    neighbours: Annotated[
        int,
        Field(
            ge=2,
            le=500,
            title="Neighbours",
            json_schema_extra=when(method=["UMAP", "PHATE", *LINEAR]),
        ),
    ] = 15
    """Higher values show the overall arrangement and lower values show fine detail."""
    min_distance: Annotated[
        float, Field(ge=0, lt=1, title="Closest spacing", json_schema_extra=when(method="UMAP"))
    ] = 0.3
    perplexity: Annotated[
        float, Field(gt=1, title="Perplexity", json_schema_extra=when(method="t-SNE"))
    ] = 30
    exaggeration: Annotated[
        float, Field(ge=1, title="Exaggeration", json_schema_extra=when(method="t-SNE"))
    ] = 4
    exact: Annotated[bool, Field(title="Exact (slow)", json_schema_extra=when(method="t-SNE"))] = (
        False
    )
    metric: Annotated[
        Metric, Field(title="Distance", json_schema_extra=when(method=["UMAP", "t-SNE"]))
    ] = "euclidean"
    decay: Annotated[float, Field(gt=0, title="Decay", json_schema_extra=when(method="PHATE"))] = 40
    steps: Annotated[
        int, Field(ge=0, le=500, title="Steps", json_schema_extra=when(method="PHATE"))
    ] = 0
    """How far to spread along the data. 0 chooses automatically."""
    compare: Annotated[
        Literal["Logarithm", "Square root"],
        Field(title="Compare the spread by", json_schema_extra=when(method="PHATE")),
    ] = "Logarithm"
    """The square root, which is MATLAB's gamma of 0, gives distant rows less influence."""
    states: Annotated[
        int, Field(ge=1, le=50, title="States", json_schema_extra=when(method="TSCAN"))
    ] = 2
    shape: Annotated[
        Literal["diag", "full", "tied", "spherical"],
        Field(title="Shape of each state", json_schema_extra=when(method="TSCAN")),
    ] = "diag"
    """diag: stretched along the components. full: stretched in any direction. tied: all states have
    the same shape. spherical: round."""
    limit: Annotated[int, Field(ge=100, title="Most rows to use")] = 20_000
    """A random selection is used if there are more. The rest are left blank."""
    seed: Annotated[int, Field(ge=0, title="Random seed")] = 0


@analysis("Dimensionality reduction", "Advanced")
def reduce(context: Context, options: EmbeddingOptions) -> Result:
    """Place similar rows close together in a picture. The result is saved as two channels."""
    if options.data == "cells" and not options.channels:
        raise ValueError("Choose at least one channel to compare individual cells")
    # In the same order every time, because rounding depends on it.
    samples = sorted(context.choose(options.samples), key=lambda sample: sample.id)
    name = options.name.strip() or options.method
    _check_free(samples, options.data, [f"{name} 1", f"{name} 2"])
    data = features(
        samples,
        options.data,
        options.cell_types,
        options.channels,
        Normalisation.RAW if options.data == "cells" else options.counts,
        options.intensities,
        context,
        options.normalise_per,
        drop_empty=True,
    )
    names, values = data.names, data.values
    if options.data == "cells":
        skip = len(options.cell_types)
        names, values = names[skip:], values[:, skip:]
    if values.shape[1] < 2:
        raise ValueError("Choose at least two values to compare")
    result = Result(changed=True)
    rows = np.flatnonzero(np.isfinite(values).all(axis=1))
    if len(rows) > options.limit:
        result.notes.append(f"Used {options.limit:,} of {len(rows):,} rows, chosen at random")
        rows = rows[plots.thin(len(rows), options.limit, options.seed)]
    if len(rows) < 10:
        raise ValueError("There are too few rows to compare")
    context.progress(0.1, f"Working out {options.method}. This part cannot show its progress")
    chosen = values[rows]
    colour_by, states = None, None
    match options.method:
        case "UMAP":
            placed = embedding.umap(
                chosen, options.neighbours, options.min_distance, options.metric, options.seed
            )
        case "t-SNE":
            placed = embedding.tsne(
                chosen,
                options.perplexity,
                options.exaggeration,
                options.metric,
                options.exact,
                options.seed,
            )
        case "PHATE":
            placed = embedding.phate(
                chosen,
                options.neighbours,
                options.decay,
                options.steps or None,
                options.seed,
                options.compare == "Square root",
            )
        case "Principal components":
            scores, loadings, share = embedding.pca(chosen)
            placed = scores[:, :2]
            result.figures.append(_loadings(loadings, names))
            columns = [f"Component {i + 1}" for i in range(loadings.shape[1])]
            result.tables += [
                plots.matrix_table("Loadings", loadings, columns, names),
                DataTable(
                    "Variation explained",
                    ["Component", "%"],
                    [[c, 100 * s] for c, s in zip(columns, share, strict=False)],
                ),
            ]
        case "TSCAN":
            placed, states = embedding.tscan(chosen, options.states, options.seed, options.shape)
        case _:
            hessian = options.method.startswith("Hessian")
            placed = embedding.lle(chosen, options.neighbours, hessian, options.seed)
    context.progress(0.95, "Saving")
    full = np.full((len(values), 2), np.nan)
    full[rows] = placed
    # The same samples placed the same way are the same measurement, whenever that was done.
    ids = " ".join(sample.id for sample in samples).encode()
    runs = [
        hashlib.blake2b(ids + full[:, axis].tobytes(), digest_size=8).hexdigest() for axis in (0, 1)
    ]
    for i, sample in enumerate(samples):
        table = sample.table(options.data)
        own = data.sample_of_row == i
        for axis in (0, 1):
            column = np.full(len(table), np.nan)
            column[data.row_in_sample[own]] = full[own, axis]
            channel = f"{name} {axis + 1}"
            if isinstance(table, Neighbourhoods):
                table.set_own(channel, column)
            else:
                note_detached(result, sample, channel, set_channel(sample, channel, column))
            table.runs[channel] = runs[axis]
    few = plots.thin(len(placed), 10_000)
    owner = data.sample_of_row[rows]
    traces: list[dict[str, object]] = []
    if states is not None:
        colour_by = [(f"State {k + 1}", states == k) for k in range(options.states)]
    for title, member in colour_by or [
        (s.name, owner == samples.index(s)) for s in context.choose(options.samples)
    ]:
        drawn = few[member[few]]
        colour = plots.CATEGORICAL[len(traces) % len(plots.CATEGORICAL)]
        marker = {"size": 3, "color": colour}
        traces.append(plots.points(placed[drawn, 0], placed[drawn, 1], title, marker=marker))
    result.figures.insert(0, plots.figure(name, traces, f"{name} 1", f"{name} 2"))
    result.notes.append(f"Plot {name} 1 and {name} 2 in the main window to colour or gate them")
    return result


def _check_free(samples: list[Sample], data: DataType, names: list[str]) -> None:
    """Refuse names that already mean something else, before anything is worked out or saved.

    A cell channel and a neighbourhood result with one name could not be told apart. Results of an
    earlier run on the same rows are replaced.
    """
    for sample in samples:
        table = sample.table(data)
        for name in names:
            used = None
            if any(name in t.labels for t in (sample, *sample.neighbourhoods.values())):
                used = "regions"
            elif table is not sample and name in sample.channels:
                used = "a channel of the cells"
            else:
                for scan, other in sample.neighbourhoods.items():
                    if other is not table and name in other.own:
                        used = f"a channel of its {SCAN_NAMES[scan]}"
            if used:
                raise ValueError(
                    f"{sample.name} already uses the name {name} for {used}. Choose another name "
                    "for the new channels"
                )


def _loadings(loadings: np.ndarray, names: list[str]) -> Figure:
    lines = [
        plots.points(
            [0, x],
            [0, y],
            name,
            plots.CATEGORICAL[i % 10],
            "lines+text",
            text=["", name],
            textposition="top center",
        )
        for i, (name, (x, y)) in enumerate(zip(names, loadings[:, :2], strict=True))
    ]
    return plots.figure("What makes up each component", lines, "Component 1", "Component 2")
