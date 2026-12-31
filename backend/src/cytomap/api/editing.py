"""Change samples, cell types, channels, surfaces and drawings."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
from fastapi import APIRouter, HTTPException

from cytomap.api.models import (
    ChannelRequest,
    ColumnRef,
    DrawingChange,
    GateRequest,
    NewGate,
    ProjectInfo,
    RenameGate,
    SampleChange,
    SurfaceChange,
)
from cytomap.api.plotting import columns
from cytomap.core.editing import (
    inside_shape,
    members_of,
    remove_channel,
    remove_gate,
    rename_channel,
    rename_gate,
    set_gate,
    set_microns,
)
from cytomap.core.gating import cells_in_polygon, cells_in_shape
from cytomap.core.model import Model
from cytomap.core.provenance import (
    mark_outdated,
    measured_alike,
    remember,
    rename_in_models,
    rename_inputs,
    renaming,
    set_regions,
)
from cytomap.core.sample import (
    AXES,
    CELL_COUNT,
    Drawing,
    GatePath,
    GateShape,
    Input,
    Neighbourhoods,
    Sample,
)
from cytomap.jobs import Jobs
from cytomap.project import Conflict, Project


def editing_routes(
    project: Project,
    jobs: Jobs,
    find: Callable[[int], Sample],
    describe: Callable[..., ProjectInfo],
) -> APIRouter:
    router = APIRouter(prefix="/api")

    def change(action: Callable[[], object], seen: int | None = None) -> ProjectInfo:
        """``seen`` is the revision that the person was looking at. ``action`` must find its samples
        itself, since others may be open by the time that it runs."""

        def work() -> list[str]:
            # Held throughout, so that nobody sees half of the change.
            with project.lock:
                project.must_be_at(seen)
                with project.all_or_nothing():
                    notes = action()
                    outdated = mark_outdated(project.samples.values(), project.models)
                project.changed()
            return [*(notes if isinstance(notes, list) else []), *outdated]

        return describe(jobs.exclusively(work))

    def find_all(ids: list[int]) -> list[Sample]:
        if not ids:
            raise ValueError("Choose at least one sample")
        return [find(i) for i in ids]

    @router.post("/gates")
    def add_gate(gate: NewGate) -> ProjectInfo:
        name = checked_name(gate.name)

        def work() -> None:
            samples = find_all(gate.samples)
            if gate.data == "cells":
                draw_gate(samples, gate, name)
            else:
                draw_region(project, samples, gate, name)

        return change(work, gate.revision)

    @router.post("/gates/rename")
    def rename(request: RenameGate) -> ProjectInfo:
        old = tuple(request.path)
        new = (*old[:-1], checked_name(request.name))

        def work() -> None:
            samples = find_all(request.samples)
            if clash := [s.name for s in samples if new in s.gates and new != old]:
                raise ValueError(f"{clash[0]} already has a cell type called {'/'.join(new)}")
            if new == old:
                return
            having = [sample for sample in samples if old in sample.gates]
            names = Input("cells", "gate", old), Input("cells", "gate", new)
            outdated = rename_in_models(project.models, project.samples.values(), having, *names)
            for sample in having:
                rename_gate(sample, old, new)
            must_agree(request.agreed, outdated)

        return change(work, request.revision)

    @router.post("/gates/remove")
    def remove(request: GateRequest) -> ProjectInfo:
        def work() -> None:
            for sample in find_all(request.samples):
                remove_gate(sample, tuple(request.path))

        return change(work, request.revision)

    @router.post("/channels")
    def edit_channel(request: ChannelRequest) -> ProjectInfo:
        if request.name in AXES:
            raise ValueError("X, Y and Z hold the cell positions, so they cannot be changed")
        new = checked_name(request.new_name) if request.new_name is not None else None
        if new == CELL_COUNT:
            raise ValueError(f"{new} is used for something else. Choose another name")

        def work() -> list[str]:
            samples = find_all(request.samples)
            notes: list[str] = []
            outdated: list[str] = []
            old = Input(request.data, "channel", (request.name,))
            now = Input(request.data, "channel", (new or "",))
            if new:
                everyone = project.samples.values()
                outdated = rename_in_models(project.models, everyone, samples, old, now)
            if request.data != "cells":
                for sample in samples:
                    table = sample.table(request.data, stale=True)
                    if request.name in table.labels or (
                        isinstance(table, Neighbourhoods) and request.name not in table.own
                    ):
                        raise ValueError(
                            f"{request.name} was not made for the neighbourhoods themselves. "
                            "Change it for the cells instead"
                        )
                    if new and (new in table.column_names() or new in sample.channels):
                        raise ValueError(f"There is already a channel called {new}")
                    run = table.runs.pop(request.name, None)
                    if new and run:
                        table.runs[new] = run
                    if isinstance(table, Neighbourhoods):
                        table.own = (table.own - {request.name}) | ({new} if new else set())
                    table.channels = {
                        (new or k) if k == request.name else k: v
                        for k, v in table.channels.items()
                        if new or k != request.name
                    }
                    if new:
                        rename_inputs(sample, renaming(old, now))
                must_agree(request.agreed, outdated)
                return notes
            for sample in samples:
                if request.name not in sample.channels:
                    continue
                if new:
                    rename_channel(sample, request.name, new)
                else:
                    lost = remove_channel(sample, request.name)
                    if lost:
                        notes.append(
                            f"{sample.name}: {', '.join(lost)} kept the same cells, but can no "
                            f"longer be adjusted without {request.name}"
                        )
            must_agree(request.agreed, outdated)
            return notes

        return change(work, request.revision)

    @router.patch("/samples/{sample_id}")
    def edit_sample(sample_id: int, request: SampleChange) -> ProjectInfo:
        def work() -> None:
            sample = find(sample_id)
            if request.name is not None:
                name = checked_name(request.name)
                if any(s.name == name for s in project.samples.values() if s is not sample):
                    raise ValueError(f"There is already a sample called {name}")
                sample.name = name
            if request.group is not None:
                sample.group = request.group
            if "annotation" in request.model_fields_set:
                sample.annotation = request.annotation
            if request.microns is not None:
                set_microns(sample, request.microns)

        return change(work, request.revision)

    @router.post("/samples/order")
    def reorder(ids: list[int], revision: int | None = None) -> ProjectInfo:
        def work() -> None:
            if sorted(ids) != sorted(project.samples):
                raise ValueError("The samples have changed. Try again")
            project.samples = {i: project.samples[i] for i in ids}

        return change(work, revision)

    @router.delete("/samples/{sample_id}/surfaces/{name}")
    def remove_surface(sample_id: int, name: str, revision: int | None = None) -> ProjectInfo:
        return change(lambda: find(sample_id).surfaces.pop(name, None), revision)

    @router.patch("/samples/{sample_id}/surfaces/{name}")
    def edit_surface(sample_id: int, name: str, request: SurfaceChange) -> ProjectInfo:
        def work() -> None:
            sample = find(sample_id)
            if name not in sample.surfaces:
                raise HTTPException(404, "That surface no longer exists")
            sample.surfaces[name] = replace(
                sample.surfaces[name], colour=request.colour, opacity=request.opacity
            )

        return change(work, request.revision)

    @router.put("/drawings/{name}")
    def save_drawing(name: str, drawing: DrawingChange) -> ProjectInfo:
        name = checked_name(name)
        if not drawing.parts or not all(drawing.parts):
            raise ValueError("Draw something first")
        width = {len(point) for part in drawing.parts for point in part}
        if not width <= {2, 3} or len(width) != 1:
            raise ValueError("Every point needs an X and a Y")
        if drawing.kind == "outlines":
            nothing = np.zeros(1)
            for part in drawing.parts:
                cells_in_polygon(nothing, nothing, np.array(part)[:, :2])
        made = Drawing(drawing.kind, drawing.parts, drawing.colour)
        return change(lambda: project.drawings.update({name: made}), drawing.revision)

    @router.delete("/drawings/{name}")
    def remove_drawing(name: str, revision: int | None = None) -> ProjectInfo:
        def work() -> None:
            if project.drawings.pop(name, None) is None:
                raise HTTPException(404, "That drawing no longer exists")

        return change(work, revision)

    return router


def checked_name(name: str) -> str:
    name = name.strip()
    if not name:
        raise ValueError("Give it a name")
    if "/" in name or "[" in name or "]" in name:
        raise ValueError("Names cannot contain / [ or ]")
    return name


def must_agree(agreed: bool, outdated: list[str]) -> None:
    """Ask before a new name puts regions out of date. Raising this undoes the whole change."""
    if outdated and not agreed:
        raise Conflict(
            "These regions use the old name, so a new one in only some samples puts them out of "
            f"date, along with anything found from them: {', '.join(outdated)}",
            can_replace=True,
        )


def draw_gate(samples: list[Sample], gate: NewGate, name: str) -> None:
    """Make a cell type inside each chosen parent, in every sample."""
    if gate.x.kind != "channel" or gate.y.kind != "channel":
        raise ValueError("Gates on cells need a channel on each axis")
    parents: list[GatePath] = [tuple(p) for p in gate.parents] or [()]
    shape = GateShape((gate.x.name, gate.y.name), gate.vertices, gate.log)
    measured_alike(samples, "cells", {"axes": list(shape.axes)})
    for sample in samples:
        inside = inside_shape(sample, shape)
        for parent in parents:
            path = (*parent, name)
            if path in sample.gates and not gate.replace:
                raise ValueError(f"There is already a cell type called {'/'.join(path)}")
            set_gate(sample, path, inside & members_of(sample, parent), shape)


def draw_region(project: Project, samples: list[Sample], gate: NewGate, name: str) -> None:
    """Neighbourhoods inside a gate become a set of regions with one member.

    With ``parents``, only those that contain a cell of one of these types.
    """
    if name in project.models and not gate.replace:
        raise ValueError(f"There are already regions called {name}")
    if name in [axis.name for axis in (gate.x, gate.y) if axis.kind == "label"] or (
        gate.region and name == gate.region.model
    ):
        raise ValueError("Give the new regions a different name from the ones they are found from")
    shape = GateShape((gate.x.name, gate.y.name), gate.vertices, gate.log)
    options: dict[str, object] = {
        "axes": [_title(gate.x), _title(gate.y)],
        "corners": [list(v) for v in gate.vertices],
        "log": list(gate.log),
    }
    if gate.region:
        options |= {"within": gate.region.model, "regions": gate.region.regions}
    if gate.parents:
        options["cell_types"] = [{"path": list(path)} for path in gate.parents]
    parents = [ColumnRef(kind="gate", path=path) for path in gate.parents]
    measures, runs, mode = measured_alike(samples, gate.data, options)
    found = []
    for sample in samples:
        table = sample.table(gate.data)
        x, y = columns(sample, table, [gate.x, gate.y])
        inside = cells_in_shape(x, y, shape)
        if gate.region:
            if gate.region.model not in table.labels:
                raise ValueError(f"{sample.name} has not been divided using {gate.region.model}")
            inside &= np.isin(table.labels[gate.region.model], gate.region.regions)
        if parents:
            inside &= np.any([v > 0 for v in columns(sample, table, parents)], axis=0)
        found.append((sample, inside.astype(np.int32)))
    for sample in project.samples.values():
        for table in (sample, *sample.neighbourhoods.values()):
            table.labels.pop(name, None)
    for i, axis in enumerate((gate.x, gate.y)):
        if axis.kind != "channel":  # Something else can have the same name.
            measures[i], runs[i] = axis.kind, ""
    model = Model(
        name, "Drawn", gate.data, options, 1, names=[name], measures=measures, runs=runs, mode=mode
    )
    remember(model, samples, project.models)
    for sample, labels in found:
        set_regions(sample, model, labels)
    project.models[name] = model


def _title(column: ColumnRef) -> str:
    return "/".join(column.path) if column.kind == "gate" else column.name
