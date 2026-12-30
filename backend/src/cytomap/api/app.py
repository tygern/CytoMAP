"""HTTP layer. Holds no analysis logic."""

import secrets
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated

import numpy as np
import pyarrow as pa
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from cytomap.core.gating import cells_in_polygon
from cytomap.core.sample import Sample

ARROW = "application/vnd.apache.arrow.stream"
COOKIE = "cytomap_session"


class GateInfo(BaseModel):
    path: list[str]
    count: int


class SampleInfo(BaseModel):
    id: int
    name: str
    n_cells: int
    channels: list[str]
    gates: list[GateInfo]


class PolygonGate(BaseModel):
    x: str
    y: str
    vertices: list[tuple[float, float]]


def create_app(samples: list[Sample], token: str, static_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="CytoMAP", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def require_token(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        supplied = request.cookies.get(COOKIE, "")
        if request.url.path.startswith("/api/") and not secrets.compare_digest(
            supplied.encode(), token.encode()
        ):
            return Response("Open CytoMAP using the address it printed at launch", 401)
        return await call_next(request)

    # Added last so it runs first: rejects DNS-rebinding requests from other sites.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    def find(sample_id: int) -> Sample:
        if not 0 <= sample_id < len(samples):
            raise HTTPException(404, "No such sample")
        return samples[sample_id]

    def channel(sample: Sample, name: str) -> np.ndarray:
        if name not in sample.channels:
            raise HTTPException(404, f"No channel named {name!r}")
        return sample.channels[name]

    @app.get("/launch", include_in_schema=False)
    def launch(key: str) -> Response:
        if not secrets.compare_digest(key.encode(), token.encode()):
            raise HTTPException(401, "This launch link has expired")
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict")
        return response

    @app.get("/api/samples")
    def list_samples() -> list[SampleInfo]:
        return [
            SampleInfo(
                id=i,
                name=sample.name,
                n_cells=sample.n_cells,
                channels=list(sample.channels),
                gates=[
                    GateInfo(path=list(path), count=int(members.sum()))
                    for path, members in sample.gates.items()
                ],
            )
            for i, sample in enumerate(samples)
        ]

    @app.get("/api/samples/{sample_id}/points", response_class=Response)
    def points(sample_id: int, x: Annotated[str, Query()], y: Annotated[str, Query()]) -> Response:
        sample = find(sample_id)
        return _arrow(
            x=channel(sample, x).astype(np.float32), y=channel(sample, y).astype(np.float32)
        )

    @app.post("/api/samples/{sample_id}/gate-preview", response_class=Response)
    def gate_preview(sample_id: int, gate: PolygonGate) -> Response:
        sample = find(sample_id)
        try:
            members = cells_in_polygon(
                channel(sample, gate.x), channel(sample, gate.y), np.array(gate.vertices)
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return _arrow(member=members.astype(np.uint8))

    if static_dir is not None:
        app.mount("/", StaticFiles(directory=static_dir, html=True))
    return app


def _arrow(**columns: np.ndarray) -> Response:
    table = pa.table(columns)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return Response(sink.getvalue().to_pybytes(), media_type=ARROW)
