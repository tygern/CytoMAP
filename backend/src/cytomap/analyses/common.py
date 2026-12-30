"""Pieces shared by several analyses."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from cytomap.analyses.base import (
    CellType,
    Channel,
    Context,
    channel_weights,
    gate_weights,
    widget,
)
from cytomap.core.model import Model
from cytomap.core.prepare import IntensityNormalisation, Normalisation, Prepared, prepare
from cytomap.core.sample import Sample, Table

NormalisePer = Annotated[Literal["Sample", "Dataset"], Field(title="Normalise within each")]
Layout = Annotated[Literal["One per sample", "All samples together"], Field(title="Figures")]
Scale = Literal["Linear", "Log"]
OrderedText = Annotated[str, Field(json_schema_extra=widget("text", placeholder="1, 2, 3"))]


@dataclass
class Regions:
    model: Model
    samples: list[Sample]
    tables: list[Table]
    labels: list[np.ndarray]
    notes: list[str]


def find_regions(context: Context, ids: Sequence[int], name: str) -> Regions:
    """The samples that a model has been applied to, with their region numbers."""
    model = context.model(name)
    chosen = context.choose(ids)
    samples = [
        s
        for s in chosen
        if (model.data == "cells" or model.data in s.neighbourhoods)
        and name in s.table(model.data).labels
    ]
    if not samples:
        raise ValueError(f"None of the chosen samples have been divided using {name}")
    skipped = [s.name for s in chosen if s not in samples]
    tables = [s.table(model.data) for s in samples]
    return Regions(
        model,
        samples,
        tables,
        [t.labels[name] for t in tables],
        [f"Left out samples without {name}: {', '.join(skipped)}"] if skipped else [],
    )


def features(
    samples: Sequence[Sample],
    data: Literal["cells", "raster", "cell"],
    cell_types: Sequence[CellType],
    channels: Sequence[Channel],
    counts: Normalisation,
    intensities: IntensityNormalisation,
    context: Context,
    per: str = "Sample",
    drop_empty: bool = False,
) -> Prepared:
    return prepare(
        samples,
        data,
        gate_weights(cell_types),
        channel_weights(channels),
        counts=counts,
        intensities=intensities,
        per_sample=per == "Sample",
        drop_empty=drop_empty,
        progress=context.progress,
    )


def order_numbers(text: str, available: Sequence[int]) -> list[int]:
    """Read "3, 1" as an order, putting numbers that were not mentioned last."""
    try:
        first = [int(part) for part in text.replace(",", " ").split()]
    except ValueError:
        raise ValueError(f"Write the order as numbers, such as 3, 1, 2, not {text!r}") from None
    listed = [n for n in dict.fromkeys(first) if n in available]
    return listed + [n for n in available if n not in listed]


def log(values: np.ndarray) -> np.ndarray:
    """Natural log, with zero and below treated as missing."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(values > 0, np.log(values), np.nan)
