"""Send cells, surfaces and images to be drawn."""

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
from fastapi import APIRouter, HTTPException, Response

from cytomap.api.models import (
    ColumnRef,
    GateCount,
    ImageInfo,
    ImageRequest,
    PathRequest,
    PointsRequest,
    PolygonGate,
    RegionFilter,
    SurfaceShape,
)
from cytomap.core import images
from cytomap.core.density import density_rank
from cytomap.core.gating import cells_in_shape
from cytomap.core.neighbourhoods import fill_missing
from cytomap.core.progress import silent
from cytomap.core.sample import CELL_COUNT, GatePath, GateShape, Neighbourhoods, Sample, Table
from cytomap.jobs import Jobs

ARROW = "application/vnd.apache.arrow.stream"


def plotting_routes(jobs: Jobs, find: Callable[[int, int | None], Sample]) -> APIRouter:
    """``find`` takes a sample and the revision on screen, and refuses if that is not current."""
    router = APIRouter(prefix="/api")

    def prepared(sample: Sample, table: Table, wanted: list[ColumnRef]) -> None:
        """Count new cell types and channels in neighbourhoods made before them."""
        if missing_from(sample, table, wanted) != ([], []):
            jobs.exclusively(lambda: columns(sample, table, wanted))

    @router.post("/samples/{sample_id}/points", response_class=Response)
    def points(sample_id: int, request: PointsRequest) -> Response:
        sample = find(sample_id, request.revision)
        # The sample's warnings are shown with these.
        table = sample.table(request.data, stale=True)
        wanted = [column for column in request.columns if column.kind != "density"]
        gate = [ColumnRef(kind="gate", path=request.gate)] if request.gate is not None else []
        prepared(sample, table, wanted + gate)
        rows = np.ones(len(table), dtype=np.bool_)
        for member in columns(sample, table, gate):
            rows &= member > 0
        rows &= _in_region(sample, table, request.region)
        found = [v[rows].astype(np.float32) for v in columns(sample, table, wanted)]
        # Say which row each one is, since a cell can be in several of the types on a plot.
        places = np.flatnonzero(rows).astype(np.uint32)
        if len(wanted) < len(request.columns):
            found.append(density_rank(np.column_stack(found)).astype(np.float32))
        return arrow(**{f"c{i}": values for i, values in enumerate(found)}, row=places)

    @router.post("/samples/{sample_id}/gate-preview")
    def gate_preview(sample_id: int, gate: PolygonGate) -> GateCount:
        sample = find(sample_id, gate.revision)
        table = sample.table(gate.data, stale=True)
        parents = [ColumnRef(kind="gate", path=path) for path in gate.parents]
        prepared(sample, table, [gate.x, gate.y, *parents])
        x, y = columns(sample, table, [gate.x, gate.y])
        shape = GateShape((gate.x.name, gate.y.name), gate.vertices, gate.log)
        inside = cells_in_shape(x, y, shape)
        rows = _in_region(sample, table, gate.region)
        if parents:
            rows &= np.any([v > 0 for v in columns(sample, table, parents)], axis=0)
        return GateCount(inside=int((inside & rows).sum()), total=int(rows.sum()))

    @router.get("/samples/{sample_id}/surfaces/{name}")
    def surface(sample_id: int, name: str, revision: int | None = None) -> SurfaceShape:
        shape = find(sample_id, revision).surfaces.get(name)
        if shape is None:
            raise HTTPException(404, "That surface no longer exists")
        return SurfaceShape(
            points=shape.points.tolist(), faces=shape.faces.tolist(), axes=list(shape.axes)
        )

    @router.post("/image/inspect")
    def inspect_image(request: PathRequest) -> ImageInfo:
        return ImageInfo.model_validate(asdict(images.inspect(Path(request.path))))

    @router.post("/image", response_class=Response)
    def image(request: ImageRequest) -> Response:
        shown = {c.index: (c.colour, c.low, c.high) for c in request.channels}
        return Response(images.render(Path(request.path), shown), media_type="image/png")

    return router


def missing_from(
    sample: Sample, table: Table, wanted: list[ColumnRef]
) -> tuple[list[GatePath], list[str]]:
    """Cell types and channels that these neighbourhoods have not counted yet."""
    if not isinstance(table, Neighbourhoods):
        return [], []
    gates = [tuple(c.path) for c in wanted if c.kind == "gate"]
    channels = [c.name for c in wanted if c.kind == "channel"]
    return (
        [g for g in gates if g in sample.gates and g not in table.gates],
        [c for c in channels if c in sample.channels and c not in table.channels],
    )


def columns(sample: Sample, table: Table, wanted: list[ColumnRef]) -> list[np.ndarray]:
    if isinstance(table, Neighbourhoods):
        fill_missing(sample, table, *missing_from(sample, table, wanted), silent)
    found: list[np.ndarray] = []
    for column in wanted:
        path = tuple(column.path)
        if column.kind == "gate" and path in table.gates:
            found.append(table.gates[path].astype(np.float64))
        elif column.kind == "label" and column.name in table.labels:
            found.append(table.labels[column.name].astype(np.float64))
        elif column.kind == "channel" and (
            column.name in table.channels or column.name == CELL_COUNT
        ):
            try:
                if isinstance(table, Neighbourhoods):
                    found.append(table.average(column.name))
                else:
                    found.append(table.column(column.name))
            except KeyError:
                raise HTTPException(404, f"{sample.name} has no {column.name}") from None
        else:
            name = "/".join(path) or column.name
            raise HTTPException(404, f"{sample.name} has nothing called {name}")
    return found


def _in_region(sample: Sample, table: Table, region: RegionFilter | None) -> np.ndarray:
    if region is None:
        return np.ones(len(table), dtype=np.bool_)
    if region.model not in table.labels:
        raise HTTPException(404, f"{sample.name} has no {region.model}")
    return np.isin(table.labels[region.model], region.regions)


def arrow(**columns: np.ndarray) -> Response:
    table = pa.table(columns)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return Response(sink.getvalue().to_pybytes(), media_type=ARROW)
