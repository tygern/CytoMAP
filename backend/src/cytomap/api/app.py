"""HTTP layer. Holds no analysis logic."""

import secrets
from collections.abc import Awaitable, Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from cytomap.api.files import list_folder
from cytomap.api.models import (
    CsvImportRequest,
    CsvInspectionInfo,
    CsvSampleInfo,
    FolderListing,
    GateInfo,
    PathRequest,
    PolygonGate,
    PositionColumns,
    ProjectInfo,
    SampleInfo,
    SaveRequest,
)
from cytomap.core.gating import cells_in_polygon
from cytomap.core.sample import Sample
from cytomap.io import csv_import, flowjo
from cytomap.io.workspace import SUFFIX
from cytomap.project import Project

ARROW = "application/vnd.apache.arrow.stream"
COOKIE = "cytomap_session"


def create_app(project: Project, token: str, static_dir: Path | None = None) -> FastAPI:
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

    @app.exception_handler(ValueError)
    def unusable_input(_: Request, error: ValueError) -> Response:
        return JSONResponse({"detail": str(error)}, 422)

    @app.exception_handler(OSError)
    def file_problem(_: Request, error: OSError) -> Response:
        name = Path(error.filename).name if isinstance(error.filename, str) else "the file"
        if isinstance(error, PermissionError):
            return JSONResponse({"detail": f"CytoMAP is not allowed to open {name}"}, 403)
        if isinstance(error, FileNotFoundError):
            return JSONResponse({"detail": f"{name} no longer exists"}, 404)
        return JSONResponse({"detail": f"{name}: {error.strerror or error}"}, 500)

    def find(sample_id: int) -> Sample:
        if (sample := project.samples.get(sample_id)) is None:
            raise HTTPException(404, "That sample is no longer open")
        return sample

    def channel(sample: Sample, name: str) -> np.ndarray:
        if name not in sample.channels:
            raise HTTPException(404, f"No channel named {name!r}")
        return sample.channels[name]

    def describe(warnings: list[str] | None = None) -> ProjectInfo:
        with project.lock:
            return ProjectInfo(
                path=str(project.path) if project.path else None,
                unsaved=project.unsaved,
                samples=[_describe(i, sample) for i, sample in project.samples.items()],
                warnings=warnings or [],
            )

    @app.get("/launch", include_in_schema=False)
    def launch(key: str) -> Response:
        if not secrets.compare_digest(key.encode(), token.encode()):
            raise HTTPException(401, "This launch link has expired")
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict")
        return response

    @app.get("/api/files")
    def files(path: str | None = None) -> FolderListing:
        return list_folder(path)

    @app.get("/api/project")
    def get_project() -> ProjectInfo:
        return describe()

    @app.post("/api/project/open")
    def open_project(request: PathRequest) -> ProjectInfo:
        project.open(Path(request.path))
        return describe()

    @app.post("/api/project/save")
    def save_project(request: SaveRequest) -> ProjectInfo:
        name = request.name.strip().removesuffix(SUFFIX)
        if not name or name.startswith(".") or any(c in name for c in '/\\:*?"<>|'):
            raise ValueError('Choose a file name without / \\ : * ? " < > |')
        path = Path(request.folder) / f"{name}{SUFFIX}"
        if path.exists() and path != project.path and not request.overwrite:
            raise HTTPException(409, f"{path.name} already exists")
        project.save(path)
        return describe()

    @app.post("/api/import/csv/inspect")
    def inspect_csv(request: PathRequest) -> CsvInspectionInfo:
        found = csv_import.inspect(Path(request.path))
        return CsvInspectionInfo(
            path=request.path,
            samples=[
                CsvSampleInfo(path=str(s.path), name=s.name, n_files=len(s.files))
                for s in found.samples
            ],
            cell_types=found.cell_types,
            channels=found.channels,
            positions=PositionColumns.model_validate(found.default_options().positions),
            warnings=[warning for s in found.samples for warning in s.warnings],
        )

    @app.post("/api/import/csv")
    def import_csv(request: CsvImportRequest) -> ProjectInfo:
        if not request.samples:
            raise ValueError("Choose at least one sample to import")
        options = csv_import.CsvOptions(
            channels=request.channels,
            cell_types=request.cell_types,
            positions=request.positions.model_dump(),
            missing_value=request.missing_value,
        )
        sources = {str(s.path): s for s in csv_import.inspect(Path(request.path)).samples}
        samples, warnings = [], []
        for choice in request.samples:
            if choice.path not in sources:
                raise ValueError(f"{choice.name} can no longer be found")
            sample, notes = csv_import.load_sample(sources[choice.path], options)
            sample.name = choice.name.strip() or sample.name
            sample.group, sample.annotation = choice.group, choice.annotation
            samples.append(sample)
            warnings += notes
        project.add(samples)
        return describe(warnings)

    @app.post("/api/import/flowjo")
    def import_flowjo(request: PathRequest) -> ProjectInfo:
        project.add(flowjo.load_workspace(Path(request.path)))
        return describe()

    @app.delete("/api/samples/{sample_id}")
    def remove_sample(sample_id: int) -> ProjectInfo:
        find(sample_id)
        project.remove(sample_id)
        return describe()

    @app.get("/api/samples/{sample_id}/points", response_class=Response)
    def points(sample_id: int, x: str, y: str) -> Response:
        sample = find(sample_id)
        return _arrow(
            x=channel(sample, x).astype(np.float32), y=channel(sample, y).astype(np.float32)
        )

    @app.get("/api/samples/{sample_id}/gates/{index}/members", response_class=Response)
    def gate_members(sample_id: int, index: int) -> Response:
        gates = list(find(sample_id).gates.values())
        if not 0 <= index < len(gates):
            raise HTTPException(404, "That gate no longer exists")
        return _arrow(member=gates[index].astype(np.uint8))

    @app.post("/api/samples/{sample_id}/gate-preview", response_class=Response)
    def gate_preview(sample_id: int, gate: PolygonGate) -> Response:
        sample = find(sample_id)
        members = cells_in_polygon(
            channel(sample, gate.x), channel(sample, gate.y), np.array(gate.vertices)
        )
        return _arrow(member=members.astype(np.uint8))

    if static_dir is not None:
        app.mount("/", StaticFiles(directory=static_dir, html=True))
    return app


def _describe(sample_id: int, sample: Sample) -> SampleInfo:
    return SampleInfo(
        id=sample_id,
        name=sample.name,
        group=sample.group,
        annotation=sample.annotation,
        n_cells=sample.n_cells,
        channels=list(sample.channels),
        gates=[
            GateInfo(path=list(path), count=int(members.sum()))
            for path, members in sample.gates.items()
        ],
    )


def _arrow(**columns: np.ndarray) -> Response:
    table = pa.table(columns)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return Response(sink.getvalue().to_pybytes(), media_type=ARROW)
