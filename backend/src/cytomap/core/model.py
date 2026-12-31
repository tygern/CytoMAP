"""A trained clustering."""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import zip_longest
from typing import Any

import numpy as np

from cytomap.core.sample import DataType, Input, Inputs, Sample

_ONLY_NAMES = {
    "samples", "axes", "cell_types", "channels", "within", "within_model", "made_from",
    "order_by", "order_name", "order_equation", "number", "n_clusters",
}  # fmt: skip
"""Settings that do not matter to which regions are found, or that a signature has another way."""
ELSEWHERE = "a sample that is not here"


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
    measures: list[str] = field(default_factory=list)
    """What each of its channels or axes was, such as "own" or "total". See ``measured_in``."""
    runs: list[str] = field(default_factory=list)
    """Which run made each of its channels or axes, if that matters. See ``Table.runs``."""
    mode: str = ""
    """How the neighbourhoods were made, if it uses their density inside the tissue."""
    trained_from: dict[str, Inputs] = field(default_factory=dict)
    """What it used in each sample that it was found from, by id, even if its regions have gone."""
    called: dict[str, list[Input]] = field(default_factory=dict)
    """What samples, by id, call the things in ``uses`` now, in that order. Others use the same
    names as this does. Empty if the sample was merged from some that did not agree."""
    came_from: dict[str, str] = field(default_factory=dict)
    """The signature that each model it is within or made from had at the time."""
    outdated: str = ""
    """Why it should be found or drawn again before it is reused, such as "it was made before the
    samples were calibrated". Its labels are kept, but it cannot be applied to more samples."""
    colours: list[str] = field(default_factory=list)
    """One for each region, starting from region 1."""
    names: list[str] = field(default_factory=list)
    shown: list[int] = field(default_factory=list)
    """The number that each region first found has now, or 0 if it was left out. ``centres`` and
    ``mixture`` keep their order, so that ties are always settled the same way."""

    def __post_init__(self) -> None:
        self.colours = self.colours or region_colours(self.n_clusters)
        self.names = self.names or [f"Region {i + 1}" for i in range(self.n_clusters)]
        self.shown = self.shown or list(range(1, self.n_clusters + 1))

    @property
    def signature(self) -> str:
        """Differs if other regions would be found. Names and colours of regions do not matter."""
        settings = {k: v for k, v in self.options.items() if k not in _ONLY_NAMES}
        compared = [c["name"] for c in self.options.get("channels") or []]
        names = [
            self.came_from.get(name, "") if measure == "label" else name
            for name, measure in zip_longest(
                self.options.get("axes") or compared, self.measures, fillvalue=""
            )
        ]
        chosen = [*(self.options.get(kind) or [] for kind in ("cell_types", "channels"))]
        weights = [[each.get("weight", 1) for each in kind] for kind in chosen]
        types = [each["path"] for each in chosen[0]]
        numbers = {"centres": self.centres} | (self.mixture or {})
        parts = [self.algorithm, self.data, self.n_clusters, self.scaling, settings]
        parts += [types, names, weights, self.measures, self.runs, self.mode, self.flat]
        parts += [self.shown]
        parts += [list(self.came_from.values())]
        parts += [[k, v.dtype.str, v.tolist()] for k, v in numbers.items() if v is not None]
        text = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.blake2b(text.encode(), digest_size=16).hexdigest()

    def trained_names(self, samples: Iterable[Sample]) -> list[str]:
        """What the samples that it was found from are called now."""
        now = {sample.id: sample.name for sample in samples}
        return list(dict.fromkeys(now.get(each, ELSEWHERE) for each in self.trained_from))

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
