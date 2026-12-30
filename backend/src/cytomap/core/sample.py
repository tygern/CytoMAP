"""In-memory representation of one tissue sample."""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

GatePath = tuple[str, ...]
Scan = Literal["raster", "cell"]
DataType = Literal["cells", "raster", "cell"]
SCAN_NAMES = {"raster": "raster scanned neighbourhoods", "cell": "cell centred neighbourhoods"}
AXES = ("X", "Y", "Z")

CELL_COUNT = "Cells per neighbourhood"

_POSITION_WORD = "(position|pos|centroid|center|centre)?"


class Input(NamedTuple):
    """Something in a sample that regions were found from."""

    place: DataType
    """The table that holds it. What neighbourhoods add up from the cells is held by the cells."""
    kind: Literal["channel", "gate", "label", "scale"]
    name: tuple[str, ...]
    among: tuple[GatePath, ...] = ()
    """If only the values for cells of these types were used."""


Inputs = dict[Input, str]
"""A fingerprint of what each held at the time."""


@dataclass(eq=False)
class Table:
    """Rows are cells or neighbourhoods."""

    channels: dict[str, NDArray[np.float64]]
    """Includes X, Y and Z. For neighbourhoods, use ``average`` or ``total`` to read these."""
    gates: dict[GatePath, NDArray[Any]] = field(default_factory=dict)
    """Membership for cells; number of cells for neighbourhoods."""
    labels: dict[str, NDArray[np.int32]] = field(default_factory=dict)
    """Cluster or region number given by each model; 0 means none."""
    origins: dict[str, Inputs] = field(default_factory=dict, kw_only=True)
    """What the regions in ``labels`` were found from."""
    runs: dict[str, str] = field(default_factory=dict, kw_only=True)
    """Which run made each channel that means nothing beside those of other runs, such as principal
    components. "?" for ones from earlier versions, which did not say."""
    unchecked: set[str] = field(default_factory=set, kw_only=True)
    """Columns of 0 and 1 from earlier versions. If an equation made them, blanks may be wrong."""

    def __post_init__(self) -> None:
        columns = [*self.channels.values(), *self.gates.values(), *self.labels.values()]
        if len({len(column) for column in columns}) > 1:
            raise ValueError("Columns have different lengths")

    def __len__(self) -> int:
        return len(next(iter(self.channels.values()), ()))

    def column(self, name: str) -> NDArray[np.float64]:
        """A channel, a model's labels, or something known about every neighbourhood."""
        if name in self.channels:
            return self.channels[name]
        if name in self.labels:
            return self.labels[name].astype(np.float64)
        raise KeyError(name)

    def column_names(self) -> list[str]:
        return [*self.channels, *self.labels]

    def positions(self) -> NDArray[np.float64]:
        return np.column_stack([self.channels[axis] for axis in AXES])


@dataclass(eq=False)
class Neighbourhoods(Table):
    counts: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, np.int64))
    """All cells in each neighbourhood, whatever their type."""
    size: float = 1
    """Area in mm2 if ``flat``, otherwise volume in mm3."""
    flat: bool = True
    radius: float = 0
    dimensions: Literal[2, 3] = 2
    """2 if each neighbourhood is a circle through the whole thickness of the tissue."""
    measured: dict[str, NDArray[np.int64]] = field(default_factory=dict)
    """Cells that have a value, for channels where some do not."""
    own: set[str] = field(default_factory=set)
    """Channels worked out for the neighbourhoods themselves, such as from an equation. They are
    neither totals nor averages of a channel that the cells have."""
    mode: str = ""
    """How they were made: Corrected, MATLAB fast or MATLAB slow. Blank if an older file did not
    say."""
    centres: Inputs = field(default_factory=dict)
    """The cell types that were put at the centres, if any were chosen, as they were then."""
    outdated: str = ""
    """Why they should be made again, such as "T, which chose their centres, has changed"."""
    averaged: bool = False
    """Channels hold averages rather than sums, as MATLAB's slow scan did. It counted cells without
    a value as 0, so only ``column`` gives what it showed."""
    effective_size: NDArray[np.float64] | None = None
    """Size of the part inside the tissue. Slow to work out, so filled in when first needed."""

    def column(self, name: str) -> NDArray[np.float64]:
        if name == CELL_COUNT:
            return self.counts.astype(np.float64)
        return super().column(name)

    def column_names(self) -> list[str]:
        return [*super().column_names(), CELL_COUNT]

    def average(self, name: str) -> NDArray[np.float64]:
        """A channel's average over the cells that have a value. Blank where there are none.

        Use this unless a total was asked for. Anything else is given as it is.
        """
        if name in AXES or name in self.own or name not in self.channels:
            return self.column(name)
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.total(name) / self.known(name)

    def total(self, name: str) -> NDArray[np.float64]:
        """A channel added up over the cells. Blank where none has a value."""
        if name in AXES or name in self.own or name not in self.channels:
            return self.column(name)
        values = self.channels[name] * self.counts if self.averaged else self.channels[name]
        return np.where(self.known(name) > 0, values, np.nan)

    def known(self, name: str) -> NDArray[np.int64]:
        """How many cells in each neighbourhood have a value for a channel."""
        return self.measured.get(name, self.counts)

    def set_own(self, name: str, values: NDArray[np.float64]) -> None:
        """Make or replace a channel that belongs to the neighbourhoods, not to their cells."""
        if len(values) != len(self):
            raise ValueError("A channel needs one value for every neighbourhood")
        self.channels[name] = np.where(np.isfinite(values), values, np.nan)
        self.measured.pop(name, None)
        self.runs.pop(name, None)
        self.unchecked.discard(name)
        self.own.add(name)

    def forget(self, *, channel: str | None = None, gate: GatePath | None = None) -> None:
        """Work something out again when it is next needed, because the cells have changed."""
        if channel is not None and channel not in self.own:
            self.channels.pop(channel, None)
            self.measured.pop(channel, None)
        if gate is not None:
            self.gates.pop(gate, None)


@dataclass
class GateShape:
    """How a gate was drawn. ``points`` are polygon corners in the units of ``axes``."""

    axes: tuple[str, str]
    points: list[tuple[float, float]]
    log: tuple[bool, bool] = (False, False)
    """Whether each axis was logarithmic. Edges are straight on the plot they were drawn on."""


@dataclass(eq=False)
class Surface:
    """A boundary: triangles in 3D, or line segments in 2D, joining ``points``."""

    points: NDArray[np.float64]
    faces: NDArray[np.int32]
    size: float
    """Area or volume inside, in the units of ``axes``."""
    edge: float
    """Length of the outline, or area of the outside."""
    alpha: float
    smallest_region: float = 0
    largest_hole: float = 0
    axes: tuple[str, ...] = ("X", "Y")
    source: str = ""
    colour: str = ""
    """Blank to choose one automatically."""
    opacity: float = 0.3


@dataclass
class Drawing:
    """Spots or outlines drawn by hand, used for measuring distances in every sample."""

    kind: Literal["spots", "outlines"]
    parts: list[list[list[float]]]
    """Each outline's corners. Spots are all in the first part, and may have a Z."""
    colour: str = ""


@dataclass(eq=False)
class Sample(Table):
    """One tissue sample. Tissue position is always in the channels X, Y and Z."""

    name: str = ""
    group: int = 1
    annotation: float | None = None
    """A value to correlate with, or None if nobody has entered one."""
    microns: float = 1.0
    """Micrometres in one unit of X, Y and Z. Only areas, volumes and densities need it."""
    shapes: dict[GatePath, GateShape] = field(default_factory=dict)
    """Drawn gates only: others came from the imported files."""
    neighbourhoods: dict[Scan, Neighbourhoods] = field(default_factory=dict)
    surfaces: dict[str, Surface] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    """What to know about its cells for as long as it is used, such as that some were a guess."""
    id: str = field(default_factory=lambda: uuid4().hex)
    """Stays the same when the sample is renamed, changed or saved."""

    @property
    def n_cells(self) -> int:
        return len(self)

    @property
    def warnings(self) -> list[str]:
        """What to say wherever its values are used."""
        tables = (self, *self.neighbourhoods.values())
        names = sorted({name for table in tables for name in table.unchecked})
        return [
            *(f"{self.name}: {note}" for note in self.notes),
            *(
                self.scan_note(scan)
                for scan, table in self.neighbourhoods.items()
                if table.outdated
            ),
            *([self.unchecked_note(names)] if names else []),
        ]

    def scan_note(self, scan: Scan) -> str:
        return (
            f"{self.name}: its {SCAN_NAMES[scan]} are out of date, because "
            f"{self.neighbourhoods[scan].outdated}. Make them again"
        )

    def unchecked_note(self, names: Iterable[str]) -> str:
        return (
            f"{self.name}: {', '.join(names)} came from an earlier version and only has 0 and 1. "
            "If it was made from an equation, make it again, because undefined values may have "
            "been counted as 0 or 1"
        )

    def table(self, data: DataType) -> Table:
        if data == "cells":
            return self
        if data not in self.neighbourhoods:
            raise ValueError(f"{self.name} has no {SCAN_NAMES[data]}. Make them first")
        return self.neighbourhoods[data]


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
