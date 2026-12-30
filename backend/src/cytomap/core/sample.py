"""In-memory representation of one tissue sample."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

GatePath = tuple[str, ...]


@dataclass
class Sample:
    """Cells are rows; ``channels`` maps a display name to one value per cell."""

    name: str
    channels: dict[str, NDArray[np.float64]]
    gates: dict[GatePath, NDArray[np.bool_]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        columns = [*self.channels.values(), *self.gates.values()]
        if len({len(column) for column in columns}) > 1:
            raise ValueError(f"Columns of sample {self.name!r} have different lengths")

    @property
    def n_cells(self) -> int:
        return len(next(iter(self.channels.values()), ()))
