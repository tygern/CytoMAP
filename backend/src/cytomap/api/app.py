"""HTTP layer. Holds no analysis logic."""

import hashlib
import secrets
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from cytomap.api.analysis import analysis_routes, describe_job, describe_model
from cytomap.api.editing import editing_routes
from cytomap.api.files import list_folder
from cytomap.api.models import (
    AddRequest,
    CsvImportRequest,
    CsvInspectionInfo,
    CsvSampleInfo,
    DrawingInfo,
    FolderListing,
    GateInfo,
    NoteInfo,
    NotesRequest,
    OpenRequest,
    PathRequest,
    PositionColumns,
    ProjectInfo,
    SampleInfo,
    SaveRequest,
    ScanInfo,
    SurfaceInfo,
)
from cytomap.api.plotting import plotting_routes
from cytomap.core.sample import GatePath, Neighbourhoods, Sample, Scan, Table
from cytomap.io import csv_import, flowjo
from cytomap.io.problems import RESERVED, explain
from cytomap.io.workspace import SUFFIX
from cytomap.jobs import Busy, Job, Jobs
from cytomap.project import Conflict, Note, Project, call_it

COOKIE = "cytomap_session"


def create_app(
    project: Project,
    token: str,
    static_dir: Path | None = None,
    notes: list[str] | None = None,
) -> FastAPI:
    """`notes` are shown until somebody dismisses them, whichever workspace is open."""
    launch_notes = [Note(text) for text in notes or []]
    app = FastAPI(title="CytoMAP", docs_url=None, redoc_url=None)
    jobs = app.state.jobs = Jobs()
    contents, numbering = Contents(), Numbering()

    @app.middleware("http")
    async def require_token(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        supplied = request.cookies.get(cookie_name(request), "")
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
        kinds = {PermissionError: 403, FileNotFoundError: 404}
        return JSONResponse({"detail": explain(error)}, kinds.get(type(error), 500))

    @app.exception_handler(Exception)
    def unexpected(_: Request, error: Exception) -> Response:
        return JSONResponse(
            {"detail": f"Something went wrong: {type(error).__name__}: {error}"}, 500
        )

    @app.exception_handler(Busy)
    def busy(_: Request, error: Busy) -> Response:
        return JSONResponse({"detail": str(error)}, 409)

    @app.exception_handler(Conflict)
    def conflict(_: Request, error: Conflict) -> Response:
        """``can_replace`` tells the interface whether to offer to send ``overwrite``, and
        ``stale`` that it should load the project again."""
        body = {"detail": str(error), "can_replace": error.can_replace, "stale": error.stale}
        return JSONResponse(body, 409)

    def find(sample_id: int) -> Sample:
        if (sample := project.samples.get(sample_id)) is None:
            raise HTTPException(404, "That sample is no longer open")
        return sample

    def view(sample_id: int, revision: int | None) -> Sample:
        with project.lock:
            project.must_be_at(revision)
            if (sample := project.view(sample_id)) is None:
                raise HTTPException(404, "That sample is no longer open")
            return sample

    def describe(warnings: list[str] | None = None) -> ProjectInfo:
        with project.lock:
            seen = contents.revisions(project), numbering.look(project)
            now = describe_project(project, warnings, jobs.running(), *seen)
            now.notes = [*_describe_notes(launch_notes), *now.notes]
            now.runs = {j.id: j.revisions for j in list(jobs.jobs.values()) if j.revisions}
            return now

    def import_samples(found: list[tuple[Sample, str, list[str]]], general: list[str]) -> list[str]:
        """Add samples, each with the name that its notes call it. Returns every note."""
        project.add([sample for sample, _, _ in found])
        notes = [
            call_it(sample.name, name, note) for sample, name, about in found for note in about
        ]
        project.keep([*notes, *general])
        return [*notes, *general]

    def at[T](revision: int | None, action: Callable[[], T]) -> T:
        """Change the workspace that was on screen, and no other."""

        def work() -> T:
            project.must_be_at(revision)
            return action()

        return jobs.exclusively(work)

    @app.get("/launch", include_in_schema=False)
    def launch(key: str, request: Request) -> Response:
        if not secrets.compare_digest(key.encode(), token.encode()):
            raise HTTPException(401, "This launch link has expired")
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(cookie_name(request), token, httponly=True, samesite="strict")
        return response

    @app.get("/api/files")
    def files(path: str | None = None) -> FolderListing:
        return list_folder(path)

    @app.get("/api/project")
    def get_project() -> ProjectInfo:
        return describe()

    @app.post("/api/project/notes/dismiss")
    def dismiss_notes(request: NotesRequest) -> ProjectInfo:
        """Others may have been added since, and nobody has seen those."""
        with project.lock:
            for notes in (launch_notes, project.notes):
                notes[:] = [note for note in notes if note.id not in request.ids]
        return describe()

    @app.post("/api/project/open")
    def open_project(request: OpenRequest) -> ProjectInfo:
        def work() -> list[str]:
            if project.unsaved:
                # People agree to lose only the changes that they saw.
                project.must_be_at(request.revision)
                if not request.discard:
                    raise Conflict("There are unsaved changes. Save them first", stale=True)
            return project.open(Path(request.path), describe_project)

        return describe(jobs.exclusively(work))

    @app.post("/api/project/add")
    def add_workspace(request: AddRequest) -> ProjectInfo:
        """Add another workspace's samples, regions and drawings to the ones that are open."""
        path = Path(request.path)

        def work() -> list[str]:
            notes = project.combine(path, describe_project)
            project.keep(notes)
            return notes

        return describe(at(request.revision, work))

    @app.post("/api/project/save")
    def save_project(request: SaveRequest) -> ProjectInfo:
        name = request.name.strip().removesuffix(SUFFIX)
        if not name or name.startswith(".") or any(c in name for c in '/\\:*?"<>|'):
            raise ValueError('Choose a file name without / \\ : * ? " < > |')
        if RESERVED.match(name):
            raise ValueError(f"Windows keeps the name {name} for itself. Choose another")
        path = Path(request.folder) / f"{name}{SUFFIX}"
        jobs.exclusively(lambda: project.save(path, request.overwrite, request.revision))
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
        samples = []
        for choice in request.samples:
            if choice.path not in sources:
                raise ValueError(f"{choice.name} can no longer be found")
            sample, notes = csv_import.load_sample(sources[choice.path], options)
            sample.name = choice.name.strip() or sample.name
            sample.group, sample.annotation = choice.group, choice.annotation
            sample.microns = choice.microns or 1
            samples.append((sample, sources[choice.path].name, notes))
        return describe(at(request.revision, lambda: import_samples(samples, [])))

    @app.post("/api/import/flowjo")
    def import_flowjo(request: AddRequest) -> ProjectInfo:
        samples, notes = flowjo.load_workspace(Path(request.path))
        # The names in a FlowJo workspace are all different.
        about = [
            (
                s,
                s.name,
                [note for note in notes if note.startswith((f"{s.name}: ", f"{s.name} is "))],
            )
            for s in samples
        ]
        named = {note for _, _, some in about for note in some}
        general = [note for note in notes if note not in named]
        return describe(at(request.revision, lambda: import_samples(about, general)))

    @app.delete("/api/samples/{sample_id}")
    def remove_sample(sample_id: int, revision: int | None = None) -> ProjectInfo:
        def work() -> None:
            find(sample_id)
            project.remove(sample_id)

        at(revision, work)
        return describe()

    app.include_router(analysis_routes(project, jobs, describe))
    app.include_router(editing_routes(project, jobs, find, describe))
    # Plots are drawn from copies, so they wait for each other but never for an analysis.
    app.include_router(plotting_routes(Jobs(patience=-1), view))

    if static_dir is not None:
        app.mount("/", StaticFiles(directory=static_dir, html=True))
    return app


def cookie_name(request: Request) -> str:
    """Browsers share cookies between ports, so each running copy of CytoMAP needs its own name.

    Another program serving pages from this computer would be sent the cookie too, if the person
    opened one of them in the same browser. Such a program can usually read their files anyway.
    """
    return f"{COOKIE}_{request.url.port or 80}"


def as_tree(paths: list[GatePath], parent: GatePath = ()) -> list[GatePath]:
    """Put each cell type straight after the one it is inside."""
    ordered = []
    for path in paths:
        above = path[:-1]
        while above and above not in paths:
            above = above[:-1]
        if above == parent:
            ordered += [path, *as_tree(paths, path)]
    return ordered


class Contents:
    """Notices when the cells of a sample change in ways that its description does not show.

    Columns are replaced and never edited, so it is enough to compare which arrays they are.
    """

    def __init__(self) -> None:
        self._known: dict[int, tuple[int, list[tuple[object, object]]]] = {}

    def revisions(self, project: Project) -> dict[int, int]:
        """The project's revision when each sample was first seen as it is now."""
        known: dict[int, tuple[int, list[tuple[object, object]]]] = {}
        for key, sample in project.samples.items():
            now = _columns(sample)
            revision, before = self._known.get(key, (0, []))
            same = len(now) == len(before) and all(
                name == old_name and values is old
                for (name, values), (old_name, old) in zip(now, before, strict=True)
            )
            known[key] = (revision if same else project.revision, now)
        self._known = known
        return {key: revision for key, (revision, _) in known.items()}


class Numbering:
    """Works out what the numbers of regions mean, as text that differs once that changes.

    For regions that can be used on other samples, it is their centres, in the order shown. For the
    rest, it is which cells had each number when they were found. Samples can be added, divided or
    removed after that, but any with as many rows as before shows whether the numbers changed.
    """

    def __init__(self) -> None:
        self._known: dict[str, tuple[str, object, dict[object, np.ndarray]]] = {}

    def look(self, project: Project) -> dict[str, str]:
        known: dict[str, tuple[str, object, dict[object, np.ndarray]]] = {}
        for name, model in project.models.items():
            fit = [v for v in (model.centres, *(model.mixture or {}).values()) if v is not None]
            if fit:
                shown = np.array(model.shown)
                order = np.argsort(shown, kind="stable")
                known[name] = _digest([shown[order], *(v[order] for v in fit)]), None, {}
                continue
            now: dict[object, np.ndarray] = {
                (sample.id, scan): table.labels[name]
                for sample in project.samples.values()
                for scan, table in [("", sample), *sample.neighbourhoods.items()]
                if name in table.labels
            }
            made = model.signature, sorted(model.trained_from)
            version, made_before, before = self._known.get(name, ("", None, {}))
            both = [(before[k], v) for k, v in now.items() if k in before]
            unchanged = all(map(_unchanged, both)) if both else before and made == made_before
            same = version and (not now or unchanged)
            known[name] = version if same else _digest(now.values()), made, now
        self._known = known
        return {name: version for name, (version, _, _) in known.items()}


def _unchanged(both: tuple[np.ndarray, np.ndarray]) -> bool:
    old, new = both
    return old is new or len(old) != len(new) or np.array_equal(old, new)


def _digest(arrays: Iterable[np.ndarray]) -> str:
    """The order of the arrays does not matter."""
    parts = sorted(
        hashlib.blake2b(np.ascontiguousarray(v), digest_size=16).digest() for v in arrays
    )
    return hashlib.blake2b(b"".join(parts), digest_size=16).hexdigest()


def _columns(sample: Sample) -> list[tuple[object, object]]:
    """Leaves out what neighbourhoods count from their cells, which is only kept to save time."""
    found: list[tuple[object, object]] = []
    tables: list[tuple[str, Table]] = [("", sample), *sample.neighbourhoods.items()]
    for scan, table in tables:
        if isinstance(table, Neighbourhoods):
            columns = {name: table.channels[name] for name in table.own if name in table.channels}
            found.append((scan, table.counts))
        else:
            columns = table.channels
            found += table.gates.items()
        found += [((scan, name), values) for name, values in columns.items()]
        found += [((scan, "regions", name), values) for name, values in table.labels.items()]
    return found + [((name,), surface.points) for name, surface in sample.surfaces.items()]


def describe_project(
    project: Project,
    warnings: list[str] | None = None,
    job: Job | None = None,
    contents: dict[int, int] | None = None,
    numbered: dict[str, str] | None = None,
) -> ProjectInfo:
    versions, numbers = contents or {}, numbered or {}
    samples = list(project.samples.values())
    suggested = project.suggested
    return ProjectInfo(
        path=str(project.path) if project.path else None,
        suggested=str(suggested) if suggested else None,
        instance=project.instance,
        unsaved=project.unsaved,
        samples=[_describe(i, s, versions.get(i, 0)) for i, s in list(project.samples.items())],
        warnings=warnings or [],
        notes=_describe_notes(project.notes),
        models=[
            describe_model(m, samples, numbers.get(m.name, ""))
            for m in list(project.models.values())
        ],
        drawings={
            name: DrawingInfo(kind=drawing.kind, parts=drawing.parts, colour=drawing.colour)
            for name, drawing in list(project.drawings.items())
        },
        revision=project.revision,
        job=describe_job(job, with_result=False) if job else None,
    )


def _describe_notes(notes: list[Note]) -> list[NoteInfo]:
    return [NoteInfo(id=note.id, text=note.text) for note in notes]


def _describe(sample_id: int, sample: Sample, contents: int) -> SampleInfo:
    shapes = sample.shapes
    unchecked = sorted(sample.unchecked)
    return SampleInfo(
        id=sample_id,
        name=sample.name,
        group=sample.group,
        annotation=sample.annotation,
        microns=sample.microns,
        n_cells=sample.n_cells,
        channels=list(sample.channels),
        gates=[
            GateInfo(
                path=list(path),
                count=int(sample.gates[path].sum()),
                axes=list(shapes[path].axes) if path in shapes else None,
                points=shapes[path].points if path in shapes else [],
                log=shapes[path].log if path in shapes else (False, False),
            )
            for path in as_tree(list(sample.gates))
        ],
        labels=list(sample.labels),
        raster=_scan(sample, sample.neighbourhoods.get("raster")),
        cell=_scan(sample, sample.neighbourhoods.get("cell")),
        surfaces=[
            SurfaceInfo(
                name=name,
                size=surface.size,
                axes=list(surface.axes),
                colour=surface.colour,
                opacity=surface.opacity,
            )
            for name, surface in list(sample.surfaces.items())
        ],
        warnings=sample.warnings,
        unchecked=unchecked,
        always=[text for text in sample.warnings if text != sample.unchecked_note(unchecked)],
        contents=contents,
    )


def _scan(sample: Sample, table: Neighbourhoods | None) -> ScanInfo | None:
    if table is None:
        return None
    own = [name for name in table.column_names() if name not in table.labels]
    scan: Scan = "raster" if table is sample.neighbourhoods.get("raster") else "cell"
    return ScanInfo(
        outdated=sample.scan_note(scan) if table.outdated else "",
        count=len(table),
        radius=table.radius,
        # Channels made since the scan are worked out when they are needed.
        channels=list(dict.fromkeys([*own, *sample.channels])),
        labels=list(table.labels),
    )
