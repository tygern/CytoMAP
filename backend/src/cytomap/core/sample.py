"""In-memory representation of one tissue sample."""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

GatePath = tuple[str, ...]
AXES = ("X", "Y", "Z")

_POSITION_WORD = "(position|pos|centroid|center|centre)?"


@dataclass
class Sample:
    """Cells are rows; ``channels`` maps a display name to one value per cell.

    Tissue position is always in the channels named X, Y and Z.
    """

    name: str
    channels: dict[str, NDArray[np.float64]]
    gates: dict[GatePath, NDArray[np.bool_]] = field(default_factory=dict)
    group: int = 1
    annotation: float = 0

    def __post_init__(self) -> None:
        columns = [*self.channels.values(), *self.gates.values()]
        if len({len(column) for column in columns}) > 1:
            raise ValueError(f"Columns of sample {self.name!r} have different lengths")

    @property
    def n_cells(self) -> int:
        return len(next(iter(self.channels.values()), ()))


def guess_position(columns: Iterable[str], axis: str) -> str | None:
    """Find the column holding a position, such as ``Position_X_Reference_Frame``."""
    columns = list(columns)
    if axis in columns:
        return axis
    pattern = re.compile(
        f"{_POSITION_WORD}{axis}{_POSITION_WORD}(referenceframe)?".lower(),
    )
    return next(
        (c for c in columns if pattern.fullmatch(re.sub(r"[^a-z0-9]", "", c.lower()))), None
    )
