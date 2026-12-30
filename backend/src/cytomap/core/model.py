"""A trained clustering."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cytomap.core.sample import DataType


@dataclass
class Model:
    """A trained clustering, kept so that it can be applied to other samples."""

    name: str
    algorithm: str
    data: DataType
    """The kind of rows it was trained on."""
    options: dict[str, Any]
    n_clusters: int
    centres: np.ndarray | None = None
    """For algorithms that assign rows to the nearest centre."""
    mixture: dict[str, np.ndarray] | None = None
    scaling: dict[str, list[list[float]]] | None = None
    """How values were normalised across the samples it was trained on, to do the same again."""
    flat: bool | None = None
    """Whether it was found from densities of areas, not volumes. None if it did not use either."""
    outdated: str = ""
    """Why it should be found or drawn again before it is reused, such as "it was made before the
    samples were calibrated". Its labels are kept, but it cannot be applied to more samples."""
    colours: list[str] = field(default_factory=list)
    """One for each region, starting from region 1."""
    names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.colours = self.colours or region_colours(self.n_clusters)
        self.names = self.names or [f"Region {i + 1}" for i in range(self.n_clusters)]

    @property
    def warning(self) -> str:
        """What to say wherever it is used while out of date."""
        return (
            f"{self.name} is out of date: {self.outdated}. Find or draw it again before relying on "
            "it"
        )


def region_colours(n: int) -> list[str]:
    """Spread evenly from blue through green and yellow to red."""
    stops = np.array(
        [
            [48, 18, 59],
            [65, 105, 225],
            [27, 200, 220],
            [100, 220, 90],
            [240, 200, 40],
            [225, 90, 25],
        ]
        + [[122, 4, 3]],
        dtype=float,
    )
    at = np.linspace(0, len(stops) - 1, max(n, 2))[:n] if n > 1 else np.array([1.0])
    rgb = np.column_stack([np.interp(at, range(len(stops)), channel) for channel in stops.T])
    return [f"#{int(r):02x}{int(g):02x}{int(b):02x}" for r, g, b in rgb]
