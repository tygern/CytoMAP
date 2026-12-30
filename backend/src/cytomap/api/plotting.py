"""Send cells, surfaces and images to be drawn."""

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
from fastapi import APIRouter, HTTPException, Response

from cytomap.api.models import (
    GateCount,
    ImageInfo,
    ImageRequest,
    PathRequest,
    PointsRequest,
    PolygonGate,
    SurfaceShape,
)
from cytomap.core import images
from cytomap.core.density import density_rank
from cytomap.core.gating import cells_in_polygon
from cytomap.core.neighbourhoods import fill_missing
from cytomap.core.progress import silent
from cytomap.core.sample import Neighbourhoods, Sample, Table
from cytomap.jobs import Jobs

ARROW = "application/vnd.apache.arrow.stream"
DENSITY = "Point density"
"""Asking for this column gives how crowded the earlier columns are."""


def plotting_routes(jobs: Jobs, find: Callable[[int], Sample]) -> APIRouter:
    router = APIRouter(prefix="/api")

    def columns(sample: Sample, table: Table, names: list[str]) -> list[np.ndarray]:
        gates = {"/".join(path): path for path in list(sample.gates)}
        if isinstance(table, Neighbourhoods):
            paths = [gates[n] for n in names if n in gates and gates[n] not in table.gates]
            channels = [n for n in names if n in sample.channels and n not in table.channels]
            if paths or channels:
                jobs.exclusively(lambda: fill_missing(sample, table, paths, channels, silent))
        found = []
        for name in names:
            try:
                values = table.column(name)
            except KeyError:
                if name not in gates or gates[name] not in table.gates:
                    raise HTTPException(404, f"No channel named {name!r}") from None
                values = table.gates[gates[name]]
            found.append(values.astype(np.float32))
        return found

    @router.post("/samples/{sample_id}/points", response_class=Response)
    def points(sample_id: int, request: PointsRequest) -> Response:
        sample = find(sample_id)
        table = sample.table(request.data)
        names = [name for name in request.columns if name != DENSITY]
        rows = np.ones(len(table), dtype=np.bool_)
        if request.gate is not None:
            [member] = columns(sample, table, ["/".join(request.gate)])
            rows &= member > 0
        if request.region is not None:
            labels = table.labels.get(request.region.model)
            if labels is None:
                raise HTTPException(404, f"{sample.name} has no {request.region.model}")
            rows &= np.isin(labels, request.region.regions)
        found = [values[rows] for values in columns(sample, table, names)]
        if DENSITY in request.columns:
            found.append(density_rank(np.column_stack(found)).astype(np.float32))
        return arrow(**{f"c{i}": values for i, values in enumerate(found)})

    @router.post("/samples/{sample_id}/gate-preview")
    def gate_preview(sample_id: int, gate: PolygonGate) -> GateCount:
        sample = find(sample_id)
        table = sample.table(gate.data)
        x, y = columns(sample, table, [gate.x, gate.y])
        inside = cells_in_polygon(
            x.astype(np.float64), y.astype(np.float64), np.array(gate.vertices)
        )
        rows = np.ones(len(table), dtype=np.bool_)
        if gate.parents:
            parents = columns(sample, table, ["/".join(path) for path in gate.parents])
            rows = np.any(np.array(parents) > 0, axis=0)
        return GateCount(inside=int((inside & rows).sum()), total=int(rows.sum()))

    @router.get("/samples/{sample_id}/surfaces/{name}")
    def surface(sample_id: int, name: str) -> SurfaceShape:
        shape = find(sample_id).surfaces.get(name)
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


def arrow(**columns: np.ndarray) -> Response:
    table = pa.table(columns)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return Response(sink.getvalue().to_pybytes(), media_type=ARROW)
