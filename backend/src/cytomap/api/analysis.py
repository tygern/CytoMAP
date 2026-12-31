"""Run analyses and hand over their results."""

import csv
import io
import re
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import numpy as np
import orjson
from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ValidationError

from cytomap.analyses.base import REGISTRY, Context, DataTable, Result
from cytomap.analyses.extensions import PREFIX
from cytomap.api.models import (
    AddRequest,
    AnalysisInfo,
    JobInfo,
    ModelInfo,
    ProjectInfo,
    ResultInfo,
    RunRequest,
    SourceInfo,
    TableInfo,
)
from cytomap.core.model import Model
from cytomap.core.sample import Sample
from cytomap.jobs import Job, Jobs, Source
from cytomap.project import Project, check_draft, outdate_within

SHOWN_ROWS = 500
TOO_LATE = "It was too late to stop this, so its changes were made"


def analysis_routes(
    project: Project, jobs: Jobs, describe: Callable[..., ProjectInfo]
) -> APIRouter:
    router = APIRouter(prefix="/api")

    @router.get("/analyses")
    def list_analyses() -> list[AnalysisInfo]:
        return [
            AnalysisInfo(
                id=a.id,
                title=a.title,
                section=a.section,
                description=a.description,
                options=a.options.model_json_schema(),
            )
            for a in REGISTRY.values()
        ]

    @router.post("/analyses/{analysis_id}/run")
    def run(analysis_id: str, request: RunRequest) -> JobInfo:
        if (chosen := REGISTRY.get(analysis_id)) is None:
            raise HTTPException(404, "That analysis is not available")
        try:
            options = chosen.options.model_validate(request.options)
        except ValidationError as error:
            raise ValueError(_explain(error, chosen.options.model_json_schema())) from None

        def work(job: Job) -> Result:
            before = project.revision
            # Others go on seeing the samples as they were until everything is ready.
            draft = project.draft()
            context = Context(
                draft.samples, draft.models, job.progress, draft.drawings, draft.added.extend
            )
            result = chosen.run(context, options)
            if chosen.run.__module__.startswith(PREFIX):
                _check_result(result)
            check_draft(draft)
            job.ready_to_commit()
            project.commit(draft, result.changed)
            job.revisions = before, project.revision
            return result

        def check() -> Source:
            project.must_be_at(request.revision)
            path = str(project.path) if project.path else None
            return Source(project.instance, path, project.unsaved)

        job = jobs.start(chosen.title, work, check)
        started = describe_job(job, with_result=False)
        # It may have finished already. Say it is running, so that the result is asked for.
        return started.model_copy(update={"status": "running"})

    def find(job_id: int) -> Job:
        if (job := jobs.jobs.get(job_id)) is None:
            raise HTTPException(404, "That result is no longer available. Run it again")
        return job

    @router.get("/jobs/{job_id}", response_model=JobInfo)
    def get_job(job_id: int) -> Response:
        # Figures can be large and are already plain data, so skip checking them again.
        return Response(to_json(describe_job(find(job_id))), media_type="application/json")

    @router.delete("/jobs/{job_id}")
    def cancel(job_id: int) -> JobInfo:
        job = find(job_id)
        job.cancel()
        return describe_job(job, with_result=False)

    @router.get("/jobs/{job_id}/tables/{index}", response_class=Response)
    def download(job_id: int, index: int) -> Response:
        job = find(job_id)
        if job.result is None or not 0 <= index < len(job.result.tables):
            raise HTTPException(404, "That table is no longer available")
        table = job.result.tables[index]
        name = re.sub(r"[^\w .-]", "_", f"{job.title} {table.title}", flags=re.ASCII)[:100]
        headers = {"Content-Disposition": f'attachment; filename="{name}.csv"'}
        return StreamingResponse(_csv(table), media_type="text/csv", headers=headers)

    @router.delete("/models/{name}")
    def remove_model(name: str, revision: int | None = None) -> ProjectInfo:
        def remove() -> None:
            with project.lock:
                project.must_be_at(revision)
                project.models.pop(name, None)
                outdate_within(project.models, name, "removed")
                for sample in project.samples.values():
                    for table in (sample, *sample.neighbourhoods.values()):
                        table.labels.pop(name, None)
                project.changed()

        jobs.exclusively(remove)
        return describe()

    @router.post("/models/import")
    def import_models(request: AddRequest) -> ProjectInfo:
        def work() -> tuple[list[str], list[str]]:
            project.must_be_at(request.revision)
            return project.import_models(request.path)

        added, notes = jobs.exclusively(work)
        project.keep(notes)
        return describe(
            [f"Added {', '.join(added)}" if added else "That file has no saved regions", *notes]
        )

    return router


def _check_result(result: Result) -> None:
    """Extensions can return anything, and it is easier to put right if they are told at once."""
    if not isinstance(result, Result):
        raise ValueError("This extension did not return a Result")
    try:
        job = Job(0, "", status="done", result=result)
        to_json(describe_job(job))
    except Exception as error:
        raise ValueError(f"This extension returned something that cannot be shown: {error}") from (
            error
        )


def describe_model(model: Model, samples: Iterable[Sample], version: str) -> ModelInfo:
    settings = model.options
    if "samples" in settings:
        settings = settings | {"samples": model.trained_names(samples)}
    return ModelInfo(
        name=model.name,
        algorithm=model.algorithm,
        data=model.data,
        n_clusters=model.n_clusters,
        colours=model.colours,
        names=model.names,
        settings=settings,
        reusable=not model.outdated and (model.centres is not None or model.mixture is not None),
        outdated=model.outdated,
        version=version,
    )


def describe_job(job: Job, with_result: bool = True) -> JobInfo:
    result = None
    if with_result and job.status == "done" and job.result is not None:
        notes = [TOO_LATE] if job.too_late and job.result.changed else []
        result = ResultInfo(
            figures=job.result.figures,
            tables=[
                TableInfo(
                    title=table.title,
                    columns=table.columns,
                    rows=[list(row) for row in table.rows[:SHOWN_ROWS]],
                    n_rows=len(table.rows),
                )
                for table in job.result.tables
            ],
            notes=[*notes, *job.result.notes],
            changed=job.result.changed,
        )
    return JobInfo(
        id=job.id,
        title=job.title,
        status=job.status,
        fraction=job.fraction,
        message=job.message,
        result=result,
        source=SourceInfo.model_validate(job.source, from_attributes=True),
    )


def to_json(value: Any) -> bytes:
    """NumPy values are written directly, with undefined numbers as null."""

    def convert(item: Any) -> Any:
        if isinstance(item, BaseModel):
            return dict(item)
        if isinstance(item, np.ndarray | np.generic):
            return item.tolist()
        raise TypeError(f"Cannot send {type(item).__name__}")

    return orjson.dumps(value, convert, orjson.OPT_SERIALIZE_NUMPY)


def _csv(table: DataTable) -> Iterator[str]:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    # The mark tells Excel that names may hold accents and symbols.
    buffer.write("\ufeff")
    writer.writerow(table.columns)
    for row in table.rows:
        writer.writerow(["" if item is None or item != item else item for item in row])
        if buffer.tell() > 100_000:
            yield buffer.getvalue()
            buffer.seek(0)
            buffer.truncate()
    yield buffer.getvalue()


def _explain(error: ValidationError, schema: dict[str, Any]) -> str:
    parts = []
    for problem in error.errors():
        name = str(problem["loc"][0]) if problem["loc"] else ""
        title = schema["properties"].get(name, {}).get("title", name.replace("_", " "))
        parts.append(f"{title}: {problem['msg'].removeprefix('Value error, ').lower()}")
    return "; ".join(parts)
