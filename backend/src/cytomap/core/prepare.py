"""Turn cells or neighbourhoods from several samples into one matrix for analysis."""

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cytomap.core.neighbourhoods import effective_size, fill_missing
from cytomap.core.progress import Progress, silent
from cytomap.core.sample import CELL_COUNT, DataType, GatePath, Neighbourhoods, Sample, Table

Floats = NDArray[np.float64]


class Normalisation(StrEnum):
    RAW = "Number of cells"
    DENSITY = "Density"
    CORRECTED_DENSITY = "Density inside the tissue"
    COMPOSITION = "Composition"
    COMPOSITION_AND_DENSITY = "Composition and density"
    MAXIMUM = "Fraction of maximum"
    FOLD_CHANGE = "Fold change from mean"
    STANDARDISED = "Standardised"
    BINARY = "Present or absent"


class IntensityNormalisation(StrEnum):
    STANDARDISED = "Standardised"
    AVERAGE = "Average per cell"
    SUM = "Sum"
    DENSITY = "Density"
    CORRECTED_DENSITY = "Density inside the tissue"
    MAXIMUM = "Fraction of maximum"
    FOLD_CHANGE = "Fold change from mean"
    BINARY = "More than 1"


_AS_COUNTS = {
    IntensityNormalisation.STANDARDISED: Normalisation.STANDARDISED,
    IntensityNormalisation.AVERAGE: Normalisation.COMPOSITION,
    IntensityNormalisation.SUM: Normalisation.RAW,
    IntensityNormalisation.DENSITY: Normalisation.DENSITY,
    IntensityNormalisation.CORRECTED_DENSITY: Normalisation.CORRECTED_DENSITY,
    IntensityNormalisation.MAXIMUM: Normalisation.MAXIMUM,
    IntensityNormalisation.FOLD_CHANGE: Normalisation.FOLD_CHANGE,
    IntensityNormalisation.BINARY: Normalisation.BINARY,
}


@dataclass
class Prepared:
    values: Floats
    names: list[str]
    sample_of_row: NDArray[np.intp]
    """Index into the samples that were given."""
    row_in_sample: NDArray[np.intp]
    full_names: list[str] = field(default_factory=list)
    """Cell types with everything they are inside, such as "T/Active"."""
    missing: list[tuple[str, str]] = field(default_factory=list)
    """Samples without one of the cell types, if that was allowed."""

    def find(self, name: str) -> int:
        """The column for a short or full name."""
        for names in (self.names, self.full_names):
            if names.count(name) == 1:
                return names.index(name)
        raise ValueError(f"Choose one of these: {', '.join(self.names)}")

    def scatter(self, index: int, values: NDArray[np.generic], length: int) -> NDArray[np.generic]:
        """Put per-row results back in one sample's order, with 0 for rows left out."""
        rows = self.sample_of_row == index
        full = np.zeros(length, dtype=values.dtype)
        full[self.row_in_sample[rows]] = values[rows]
        return full


def prepare(
    samples: Sequence[Sample],
    data: DataType,
    gates: Mapping[GatePath, float],
    channels: Mapping[str, float],
    *,
    counts: Normalisation = Normalisation.COMPOSITION,
    intensities: IntensityNormalisation = IntensityNormalisation.STANDARDISED,
    per_sample: bool = True,
    drop_empty: bool = True,
    binary_above: float = 0,
    allow_missing: bool = False,
    rows: Sequence[NDArray[np.bool_]] | None = None,
    progress: Progress = silent,
) -> Prepared:
    """Gates and channels map to the weight each is multiplied by after normalising.

    With ``allow_missing``, a cell type that only some samples have counts as no cells in the
    others. ``rows`` chooses the rows to use in each sample, instead of ``drop_empty``.
    """
    if not samples:
        raise ValueError("Choose at least one sample")
    if not gates and not channels:
        raise ValueError("Choose at least one cell type or channel")
    as_counts = _AS_COUNTS[intensities]
    if intensities == IntensityNormalisation.AVERAGE and data != "cells":
        as_counts = Normalisation.RAW  # The averages are worked out below.
    needs_size = Normalisation.CORRECTED_DENSITY in (counts, as_counts) and data != "cells"

    gate_parts, channel_parts, info_parts, rows_kept = [], [], [], []
    crowding: list[Floats] = []
    missing: list[tuple[str, str]] = []
    for number, sample in enumerate(samples):
        table = sample.table(data)
        if isinstance(table, Neighbourhoods):
            fill_missing(sample, table, gates, channels, progress)
        counted: Mapping[GatePath, NDArray[Any]] = table.gates
        if allow_missing:
            absent = [
                g for g in gates if g not in counted and any(g in other.gates for other in samples)
            ]
            missing += [(sample.name, "/".join(g)) for g in absent]
            counted = {**counted, **{g: np.zeros(len(table)) for g in absent}}
        gate_values = _columns(sample, counted, list(gates), "cell type", len(table))
        columns = {name: table.column(name) for name in table.column_names() if name in channels}
        channel_values = _columns(sample, columns, list(channels), "channel", len(table))
        keep = np.ones(len(table), dtype=np.bool_)
        if rows is not None:
            keep = rows[number]
        elif drop_empty:
            keep = np.any(gate_values != 0, axis=1)
            if not (gates and data == "cells"):
                keep |= np.any(channel_values != 0, axis=1)
        if isinstance(table, Neighbourhoods) and intensities == IntensityNormalisation.AVERAGE:
            columns = {name: table.average(name) for name in columns}
            channel_values = _columns(sample, columns, list(channels), "channel", len(table))
        info = _size_info(sample, table, needs_size, progress)[keep]
        gate_values, channel_values = gate_values[keep], channel_values[keep]
        crowding.append(_crowding(info[:, 0]))
        if per_sample:
            gate_values = normalise(gate_values, info, counts, binary_above)
            # Marker intensities have no natural "present", so more than 1 always means above 1.
            channel_values = normalise(channel_values, info, as_counts, 1)
        gate_parts.append(gate_values)
        channel_parts.append(channel_values)
        info_parts.append(info)
        rows_kept.append(np.flatnonzero(keep))

    gate_values, channel_values = np.concatenate(gate_parts), np.concatenate(channel_parts)
    info = np.concatenate(info_parts)
    if not per_sample:
        gate_values = normalise(gate_values, info, counts, binary_above)
        channel_values = normalise(channel_values, info, as_counts, 1)
    if not len(gate_values):
        raise ValueError("There is nothing to analyse: every row is empty")

    full = ["/".join(gate) for gate in gates]
    names = _short_names(list(gates), list(channels))
    weights = list(gates.values())
    parts = [gate_values * weights]
    if counts == Normalisation.COMPOSITION_AND_DENSITY and gates:
        together = np.concatenate(crowding) if per_sample else _crowding(info[:, 0])
        parts.append(together[:, None])
        names.append(CELL_COUNT)
        full.append(CELL_COUNT)
    parts.append(channel_values * list(channels.values()))
    return Prepared(
        values=np.hstack(parts),
        names=names + list(channels),
        sample_of_row=np.repeat(np.arange(len(samples)), [len(rows) for rows in rows_kept]),
        row_in_sample=np.concatenate(rows_kept),
        full_names=full + list(channels),
        missing=missing,
    )


def normalise(values: Floats, info: Floats, how: Normalisation, binary_above: float = 0) -> Floats:
    """``info`` has the number of cells, size and size inside the tissue for each row."""
    if not values.size:
        return values
    size, inside = (np.where(column == 0, 1, column)[:, None] for column in info.T[1:])
    with warnings.catch_warnings():
        # A column without any values stays blank.
        warnings.filterwarnings("ignore", "All-NaN|Mean of empty|Degrees of freedom")
        return _normalise(values, info[:, :1], size, inside, how, binary_above)


def _normalise(
    values: Floats,
    cells: Floats,
    size: Floats,
    inside: Floats,
    how: Normalisation,
    binary_above: float,
) -> Floats:
    match how:
        case Normalisation.RAW:
            return values
        case Normalisation.DENSITY:
            return values / size
        case Normalisation.CORRECTED_DENSITY:
            return values / inside
        case Normalisation.COMPOSITION | Normalisation.COMPOSITION_AND_DENSITY:
            # Somewhere without cells is not made of anything, which differs from being 0%.
            return values / np.where(cells == 0, np.nan, cells)
        case Normalisation.MAXIMUM:
            return values / _nonzero(np.nanmax(values, axis=0))
        case Normalisation.FOLD_CHANGE:
            return values / _nonzero(np.nanmean(values, axis=0))
        case Normalisation.STANDARDISED:
            centred = values - np.nanmean(values, axis=0)
            if len(values) == 1:
                return centred
            # Rounding can leave a column that is the same everywhere with a tiny spread.
            same = unvarying(values)
            spread = np.where(same, 1, np.nanstd(values, axis=0, ddof=1))
            return np.asarray(np.where(same & np.isfinite(values), 0, centred / spread))
        case Normalisation.BINARY:
            return np.where(np.isnan(values), np.nan, values > binary_above)


def unvarying(values: Floats) -> NDArray[np.bool_]:
    """Columns that are the same everywhere, apart from rounding."""
    size = np.nanmax(np.abs(values), axis=0)
    return np.asarray(np.nanmax(values, axis=0) - np.nanmin(values, axis=0) <= 1e-9 * size)


def _crowding(cells: Floats) -> Floats:
    """Total cells, from 0 to 0.5 so that it does not outweigh the composition."""
    return np.asarray(0.5 * cells / max(cells.max(initial=0), 1))


def _short_names(gates: list[GatePath], channels: list[str]) -> list[str]:
    """The last part of each cell type's name, or more where that would not be clear."""
    last = [gate[-1] for gate in gates]
    names = ["/".join(gate) if last.count(gate[-1]) > 1 else gate[-1] for gate in gates]
    return [f"{name} (cell type)" if name in channels else name for name in names]


def _nonzero(values: Floats) -> Floats:
    return np.where(values == 0, 1, values)


def _columns(
    sample: Sample, available: Mapping[Any, NDArray[Any]], wanted: list[Any], kind: str, length: int
) -> Floats:
    for name in wanted:
        if name not in available:
            label = "/".join(name) if isinstance(name, tuple) else name
            raise ValueError(f"{sample.name} has no {kind} called {label}")
    if not wanted:
        return np.empty((length, 0))
    return np.column_stack([available[name] for name in wanted]).astype(np.float64)


def _size_info(sample: Sample, table: Table, needs_size: bool, progress: Progress) -> Floats:
    if not isinstance(table, Neighbourhoods):
        return np.ones((len(table), 3))
    inside = effective_size(sample, table, progress) if needs_size else np.ones(len(table))
    return np.column_stack([table.counts, np.full(len(table), table.size), inside])
