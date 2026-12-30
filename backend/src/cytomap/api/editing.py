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
from cytomap.core.neighbourhoods import labels_for_cells
from cytomap.core.prepare import Normalisation
from cytomap.core.sample import (
    AXES,
    CELL_COUNT,
    Drawing,
    GatePath,
    GateShape,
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

        def work() -> object:
            # Held throughout, so that nobody sees half of the change.
            with project.lock:
                if seen is not None and seen != project.revision:
                    raise Conflict(
                        "The samples have changed since this was shown, so nothing was saved. "
                        "Look at it again, then save it"
                    )
                with project.all_or_nothing():
                    notes = action()
                project.changed()
            return notes

        notes = jobs.exclusively(work)
        return describe(notes if isinstance(notes, list) else None)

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

        def work() -> list[str]:
            samples = find_all(request.samples)
            if clash := [s.name for s in samples if new in s.gates and new != old]:
                raise ValueError(f"{clash[0]} already has a cell type called {'/'.join(new)}")
            elsewhere = new != old and any(new in s.gates for s in project.samples.values())
            for sample in samples:
                rename_gate(sample, old, new)
            # Saved regions remember cell types by name. Follow the new name only if it now means
            # the same in every sample.
            follow = not elsewhere and not any(old in s.gates for s in project.samples.values())
            kept = []
            for model in project.models.values():
                for chosen in model.options.get("cell_types", []):
                    if tuple(chosen["path"][: len(old)]) != old:
                        continue
                    if follow:
                        chosen["path"] = [*new, *chosen["path"][len(old) :]]
                    elif model.name not in kept and new != old:
                        kept.append(model.name)
            if not kept:
                return []
            return [
                f"{', '.join(kept)} still uses the cell type called {'/'.join(old)}, because not "
                "every sample has the new name"
            ]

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
            elsewhere = any(new in s.channels for s in project.samples.values())
            if request.data != "cells":
                for sample in samples:
                    table = sample.table(request.data)
                    if request.name in table.labels or (
                        isinstance(table, Neighbourhoods) and request.name not in table.own
                    ):
                        raise ValueError(
                            f"{request.name} was not made for the neighbourhoods themselves. "
                            "Change it for the cells instead"
                        )
                    if new and (new in table.column_names() or new in sample.channels):
                        raise ValueError(f"There is already a channel called {new}")
                    if isinstance(table, Neighbourhoods):
                        table.own = (table.own - {request.name}) | ({new} if new else set())
                    table.channels = {
                        (new or k) if k == request.name else k: v
                        for k, v in table.channels.items()
                        if new or k != request.name
                    }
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
            # Saved regions remember channels by name, so that they can be used on other samples.
            left = any(request.name in s.channels for s in project.samples.values())
            kept = []
            for model in project.models.values() if new else ():
                # Neighbourhoods may have a channel of their own with either name.
                another = any(
                    {request.name, new} & s.neighbourhoods[model.data].own
                    for s in project.samples.values()
                    if model.data != "cells" and model.data in s.neighbourhoods
                )
                for chosen in model.options.get("channels", []):
                    if chosen["name"] != request.name:
                        continue
                    if left or elsewhere or another:
                        kept.append(model.name)
                    else:
                        chosen["name"] = new
            if kept:
                notes.append(
                    f"{', '.join(kept)} still uses the channel called {request.name}, because the "
                    "new name does not mean the same everywhere"
                )
            return notes

        return change(work, request.revision)

    @router.patch("/samples/{sample_id}")
    def edit_sample(sample_id: int, request: SampleChange) -> ProjectInfo:
        def work() -> list[str]:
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
            if request.microns is None or request.microns == sample.microns:
                return []
            set_microns(sample, request.microns)
            if not (stale := _from_densities(project, sample)):
                return []
            return [
                f"{sample.name}: {', '.join(stale)} came from densities in the old units, and was "
                "kept as it is. Find the regions again, or use them on this sample again"
            ]

        return change(work, request.revision)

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
    def remove_drawing(name: str) -> ProjectInfo:
        if name not in project.drawings:
            raise HTTPException(404, "That drawing no longer exists")
        return change(lambda: project.drawings.pop(name))

    return router


def _from_densities(project: Project, sample: Sample) -> list[str]:
    """Regions of this sample that depend on the size of its neighbourhoods."""
    densities = {Normalisation.DENSITY, Normalisation.CORRECTED_DENSITY}
    return [
        name
        for name, model in project.models.items()
        if model.data != "cells"
        and model.data in sample.neighbourhoods
        and name in sample.neighbourhoods[model.data].labels
        and (
            (model.options.get("cell_types") and model.options.get("counts") in densities)
            or (model.options.get("channels") and model.options.get("intensities") in densities)
        )
    ]


def checked_name(name: str) -> str:
    name = name.strip()
    if not name:
        raise ValueError("Give it a name")
    if "/" in name or "[" in name or "]" in name:
        raise ValueError("Names cannot contain / [ or ]")
    return name


def draw_gate(samples: list[Sample], gate: NewGate, name: str) -> None:
    """Make a cell type inside each chosen parent, in every sample."""
    if gate.x.kind != "channel" or gate.y.kind != "channel":
        raise ValueError("Gates on cells need a channel on each axis")
    parents: list[GatePath] = [tuple(p) for p in gate.parents] or [()]
    shape = GateShape((gate.x.name, gate.y.name), gate.vertices, gate.log)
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
        found.append((sample, table, inside.astype(np.int32)))
    for sample in project.samples.values():
        for table in (sample, *sample.neighbourhoods.values()):
            table.labels.pop(name, None)
    for sample, table, labels in found:
        table.labels[name] = labels
        if isinstance(table, Neighbourhoods):
            sample.labels[name] = labels_for_cells(sample, table, labels)
    project.models[name] = Model(name, "Drawn", gate.data, options, 1, names=[name])


def _title(column: ColumnRef) -> str:
    return "/".join(column.path) if column.kind == "gate" else column.name
