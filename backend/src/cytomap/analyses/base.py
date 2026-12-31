"""What every analysis is made of.

An analysis is a function taking a ``Context`` and an options model, and returning a ``Result``.
The interface builds the form from the options model, so adding an analysis needs no interface code.
Extensions written by users work the same way.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import wraps
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from cytomap.core.equations import names_in
from cytomap.core.model import Model
from cytomap.core.progress import Progress
from cytomap.core.provenance import measured_alike
from cytomap.core.sample import DataType, Drawing, GatePath, Sample

type Figure = dict[str, Any]
"""A Plotly figure: ``data`` and ``layout``."""


class CellType(BaseModel):
    path: list[str]
    weight: float = 1
    group: int | None = None
    """Cell types with the same number are combined, where an analysis offers that."""


class Channel(BaseModel):
    name: str
    weight: float = 1


def widget(kind: str, **settings: Any) -> dict[str, Any]:
    return {"widget": kind, **settings}


SampleIds = Annotated[list[int], Field(title="Samples", json_schema_extra=widget("samples"))]
CellTypes = Annotated[
    list[CellType], Field(title="Cell types", json_schema_extra=widget("cell_types"))
]
WeightedCellTypes = Annotated[
    list[CellType], Field(title="Cell types", json_schema_extra=widget("cell_types", weights=True))
]
GroupedCellTypes = Annotated[
    list[CellType], Field(title="Cell types", json_schema_extra=widget("cell_types", groups=True))
]
Channels = Annotated[list[Channel], Field(title="Channels", json_schema_extra=widget("channels"))]
WeightedChannels = Annotated[
    list[Channel], Field(title="Channels", json_schema_extra=widget("channels", weights=True))
]
ModelName = Annotated[str, Field(json_schema_extra=widget("model"))]
ChannelName = Annotated[str, Field(json_schema_extra=widget("channel"))]
SurfaceNames = Annotated[list[str], Field(title="Surfaces", json_schema_extra=widget("surfaces"))]
DrawingNames = Annotated[
    list[str], Field(title="Spots and outlines", json_schema_extra=widget("drawings"))
]
FolderPath = Annotated[str, Field(title="Save in", json_schema_extra=widget("folder"))]
SurfaceName = Annotated[str, Field(json_schema_extra=widget("surface"))]
DataChoice = Annotated[DataType, Field(title="Analyse", json_schema_extra=widget("data_type"))]


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)


@dataclass
class DataTable:
    """Rows to show beside the figures and export as .csv."""

    title: str
    columns: list[str]
    rows: Sequence[Sequence[Any]]


@dataclass
class Result:
    figures: list[Figure] = field(default_factory=list)
    tables: list[DataTable] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    changed: bool = False
    """Whether samples were altered, so the workspace needs saving."""


@dataclass
class Context:
    samples: Mapping[int, Sample]
    models: dict[str, Model]
    progress: Progress
    drawings: Mapping[str, Drawing] = field(default_factory=dict)
    add_samples: Callable[[list[Sample]], None] = lambda samples: None
    """Open new samples in the workspace."""

    def choose(self, ids: Sequence[int]) -> list[Sample]:
        if not ids:
            raise ValueError("Choose at least one sample")
        if missing := [i for i in ids if i not in self.samples]:
            raise ValueError(f"{len(missing)} of the chosen samples are no longer open")
        return [self.samples[i] for i in ids]

    def model(self, name: str) -> Model:
        if name not in self.models:
            raise ValueError(f"There is no model called {name!r}")
        return self.models[name]


def is_shown(options: Options, name: str) -> bool:
    """Whether the form shows an option, given what was chosen for the others."""
    extra = type(options).model_fields[name].json_schema_extra
    when: Any = extra.get("when", {}) if isinstance(extra, dict) else {}
    return all(
        is_shown(options, other) and getattr(options, other) in allowed
        for other, allowed in when.items()
    )


def _chosen(options: Options, *widgets: str) -> list[Any]:
    """Everything that was chosen in the parts of the form of these kinds."""
    found = []
    for name, each in type(options).model_fields.items():
        extra = each.json_schema_extra
        if isinstance(extra, dict) and extra.get("widget") in widgets and is_shown(options, name):
            value = getattr(options, name)
            found += value if isinstance(value, list) else [value]
    return [item for item in found if item]


def check_used(context: Context, options: Options) -> list[str]:
    """Look at everything that an analysis was asked to use, before it runs.

    Refuses to mix channels that do not mean the same in every sample. Returns a warning about each
    model that is out of date. ``Sample.table`` refuses neighbourhoods that are.
    """
    names = [each.name if isinstance(each, Channel) else each
             for each in _chosen(options, "channel", "channels")]  # fmt: skip
    for text in _chosen(options, "equation"):
        for name in names_in(text):
            names += [name, re.sub(r"( \((channel|average|total)\))+$", "", name)]
    asked = [*_chosen(options, "model", "models"), *names]
    models = [context.models[name] for name in dict.fromkeys(asked) if name in context.models]
    data = getattr(options, "data", None)
    for place in {data} if data else {"cells", *(model.data for model in models)}:
        held = [context.samples[i] for i in getattr(options, "samples", ()) if i in context.samples]
        held = [s for s in held if place == "cells" or place in s.neighbourhoods]
        if held:
            measured_alike(held, place, {"axes": list(dict.fromkeys(names))})
    return [model.warning for model in models if model.outdated]


@dataclass(frozen=True)
class Analysis:
    id: str
    title: str
    section: str
    description: str
    options: type[Options]
    run: Callable[[Context, Any], Result]


REGISTRY: dict[str, Analysis] = {}


def analysis[O: Options](
    title: str, section: str
) -> Callable[[Callable[[Context, O], Result]], Callable[[Context, O], Result]]:
    """Register a function as an analysis. Its docstring is shown to the user."""

    def register(function: Callable[[Context, O], Result]) -> Callable[[Context, O], Result]:
        options = function.__annotations__.get("options")
        if isinstance(options, str):
            # Files that start with "from __future__ import annotations" hold only its name.
            options = eval(options, function.__globals__)
        if not (isinstance(options, type) and issubclass(options, Options)):
            raise TypeError(f"{function.__name__} needs an 'options' argument that is an Options")

        @wraps(function)
        def run(context: Context, chosen: O) -> Result:
            warnings = check_used(context, chosen)
            result = function(context, chosen)
            if warnings and isinstance(result, Result):
                result.notes = [*warnings, *result.notes]
            return result

        key = f"{function.__module__.rsplit('.', 1)[-1]}.{function.__name__}"
        description = " ".join((function.__doc__ or "").split())
        REGISTRY[key] = Analysis(key, title, section, description, options, run)
        return function

    return register


def when(**fields: Any) -> dict[str, Any]:
    """Only show an option while others have one of the given values."""
    return {
        "when": {k: v if isinstance(v, list) else [v] for k, v in fields.items()},
    }


def gate_weights(cell_types: Sequence[CellType]) -> dict[GatePath, float]:
    return {tuple(c.path): c.weight for c in cell_types}


def channel_weights(channels: Sequence[Channel]) -> dict[str, float]:
    return {c.name: c.weight for c in channels}
