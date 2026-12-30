"""Change samples, cell types, channels, surfaces and drawings."""

from collections.abc import Callable

import numpy as np
from fastapi import APIRouter, HTTPException

from cytomap.analyses.neighbourhoods import labels_for_cells
from cytomap.api.models import (
    ChannelRequest,
    DrawingInfo,
    GateRequest,
    NewGate,
    ProjectInfo,
    RenameGate,
    SampleChange,
)
from cytomap.core.editing import remove_gate, rename_gate
from cytomap.core.gating import cells_in_polygon
from cytomap.core.model import Model
from cytomap.core.sample import AXES, Drawing, GatePath, GateShape, Neighbourhoods, Sample
from cytomap.jobs import Jobs
from cytomap.project import Project


def editing_routes(
    project: Project,
    jobs: Jobs,
    find: Callable[[int], Sample],
    describe: Callable[..., ProjectInfo],
) -> APIRouter:
    router = APIRouter(prefix="/api")

    def change(action: Callable[[], object]) -> ProjectInfo:
        jobs.exclusively(action)
        project.changed()
        return describe()

    def find_all(ids: list[int]) -> list[Sample]:
        if not ids:
            raise ValueError("Choose at least one sample")
        return [find(i) for i in ids]

    @router.post("/gates")
    def add_gate(gate: NewGate) -> ProjectInfo:
        samples, name = find_all(gate.samples), checked_name(gate.name)
        if gate.data == "cells":
            return change(lambda: draw_gate(samples, gate, name))
        return change(lambda: draw_region(project, samples, gate, name))

    @router.post("/gates/rename")
    def rename(request: RenameGate) -> ProjectInfo:
        old = tuple(request.path)
        new = (*old[:-1], checked_name(request.name))

        def work() -> None:
            samples = find_all(request.samples)
            if clash := [s.name for s in samples if new in s.gates and new != old]:
                raise ValueError(f"{clash[0]} already has a cell type called {'/'.join(new)}")
            for sample in samples:
                rename_gate(sample, old, new)
            for model in project.models.values():
                for chosen in model.options.get("cell_types", []):
                    if tuple(chosen["path"][: len(old)]) == old:
                        chosen["path"] = [*new, *chosen["path"][len(old) :]]

        return change(work)

    @router.post("/gates/remove")
    def remove(request: GateRequest) -> ProjectInfo:
        def work() -> None:
            for sample in find_all(request.samples):
                remove_gate(sample, tuple(request.path))

        return change(work)

    @router.post("/channels")
    def edit_channel(request: ChannelRequest) -> ProjectInfo:
        if request.name in AXES:
            raise ValueError("X, Y and Z hold the cell positions, so they cannot be changed")
        new = checked_name(request.new_name) if request.new_name is not None else None

        def work() -> None:
            tables = [s.table(request.data) for s in find_all(request.samples)]
            if new and any(new in t.channels for t in tables):
                raise ValueError(f"There is already a channel called {new}")
            if request.data == "cells":
                tables += [h for i in request.samples for h in find(i).neighbourhoods.values()]
            for table in tables:
                table.channels = {
                    (new or k) if k == request.name else k: v
                    for k, v in table.channels.items()
                    if new or k != request.name
                }

        return change(work)

    @router.patch("/samples/{sample_id}")
    def edit_sample(sample_id: int, request: SampleChange) -> ProjectInfo:
        sample = find(sample_id)

        def work() -> None:
            if request.name is not None:
                name = checked_name(request.name)
                if any(s.name == name for s in project.samples.values() if s is not sample):
                    raise ValueError(f"There is already a sample called {name}")
                sample.name = name
            if request.group is not None:
                sample.group = request.group
            if request.annotation is not None:
                sample.annotation = request.annotation

        return change(work)

    @router.post("/samples/order")
    def reorder(ids: list[int]) -> ProjectInfo:
        def work() -> None:
            if sorted(ids) != sorted(project.samples):
                raise ValueError("The samples have changed. Try again")
            project.samples = {i: project.samples[i] for i in ids}

        return change(work)

    @router.delete("/samples/{sample_id}/surfaces/{name}")
    def remove_surface(sample_id: int, name: str) -> ProjectInfo:
        return change(lambda: find(sample_id).surfaces.pop(name, None))

    @router.put("/drawings/{name}")
    def save_drawing(name: str, drawing: DrawingInfo) -> ProjectInfo:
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
        made = Drawing(drawing.kind, drawing.parts)
        return change(lambda: project.drawings.update({name: made}))

    @router.delete("/drawings/{name}")
    def remove_drawing(name: str) -> ProjectInfo:
        if name not in project.drawings:
            raise HTTPException(404, "That drawing no longer exists")
        return change(lambda: project.drawings.pop(name))

    return router


def checked_name(name: str) -> str:
    name = name.strip()
    if not name:
        raise ValueError("Give it a name")
    if "/" in name or "[" in name or "]" in name:
        raise ValueError("Names cannot contain / [ or ]")
    return name


def draw_gate(samples: list[Sample], gate: NewGate, name: str) -> None:
    """Make a cell type inside each chosen parent, in every sample."""
    parents: list[GatePath] = [tuple(p) for p in gate.parents] or [()]
    for sample in samples:
        for channel in (gate.x, gate.y):
            if channel not in sample.channels:
                raise ValueError(f"{sample.name} has no channel called {channel}")
        for parent in parents:
            path = (*parent, name)
            if parent and parent not in sample.gates:
                raise ValueError(f"{sample.name} has no cell type called {'/'.join(parent)}")
            if path in sample.gates and not gate.replace:
                raise ValueError(f"There is already a cell type called {'/'.join(path)}")
    shape = GateShape((gate.x, gate.y), gate.vertices)
    found = [_inside(sample, shape) for sample in samples]
    for sample, inside in zip(samples, found, strict=True):
        for parent in parents:
            path = (*parent, name)
            sample.gates[path] = inside & _members(sample, parent)
            sample.shapes[path] = shape
            _forget_counts(sample, path)
            # Gates drawn inside this one depend on it.
            for child in sorted(sample.shapes, key=len):
                if len(child) > len(path) and child[: len(path)] == path:
                    within = _members(sample, child[:-1])
                    sample.gates[child] = _inside(sample, sample.shapes[child]) & within
                    _forget_counts(sample, child)


def draw_region(project: Project, samples: list[Sample], gate: NewGate, name: str) -> None:
    """Neighbourhoods inside a gate become a set of regions with one member."""
    if name in project.models and not gate.replace:
        raise ValueError(f"There are already regions called {name}")
    tables = [sample.table(gate.data) for sample in samples]
    for table in tables:
        shape = GateShape((gate.x, gate.y), gate.vertices)
        try:
            x, y = (table.column(axis) for axis in shape.axes)
        except KeyError as error:
            raise ValueError(f"These neighbourhoods have no {error.args[0]}") from None
        inside = cells_in_polygon(x, y, np.array(gate.vertices))
        table.labels[name] = inside.astype(np.int32)
    for sample, table in zip(samples, tables, strict=True):
        if isinstance(table, Neighbourhoods):
            sample.labels[name] = labels_for_cells(sample, table, table.labels[name])
    options = {"axes": [gate.x, gate.y], "corners": [list(v) for v in gate.vertices]}
    project.models[name] = Model(name, "Drawn", gate.data, options, 1, names=[name])


def _inside(sample: Sample, shape: GateShape) -> np.ndarray:
    x, y = (sample.channels[axis] for axis in shape.axes)
    return cells_in_polygon(x, y, np.array(shape.points))


def _members(sample: Sample, path: GatePath) -> np.ndarray:
    if not path:
        return np.ones(len(sample), dtype=np.bool_)
    return sample.gates[path].astype(np.bool_)


def _forget_counts(sample: Sample, path: GatePath) -> None:
    """Neighbourhoods count a cell type again when it is next needed."""
    for table in sample.neighbourhoods.values():
        table.gates.pop(path, None)
