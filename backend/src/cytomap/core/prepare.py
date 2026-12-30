"""Turn cells or neighbourhoods from several samples into one matrix for analysis."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    progress: Progress = silent,
) -> Prepared:
    """Gates and channels map to the weight each is multiplied by after normalising."""
    if not samples:
        raise ValueError("Choose at least one sample")
    if not gates and not channels:
        raise ValueError("Choose at least one cell type or channel")
    as_counts = _AS_COUNTS[intensities]
    needs_size = Normalisation.CORRECTED_DENSITY in (counts, as_counts) and data != "cells"

    gate_parts, channel_parts, info_parts, rows_kept = [], [], [], []
    for sample in samples:
        table = sample.table(data)
        if isinstance(table, Neighbourhoods):
            fill_missing(sample, table, gates, channels, progress)
        gate_values = _columns(sample, table.gates, list(gates), "cell type", len(table))
        columns = {name: table.column(name) for name in table.column_names() if name in channels}
        channel_values = _columns(sample, columns, list(channels), "channel", len(table))
        keep = np.ones(len(table), dtype=np.bool_)
        if drop_empty:
            keep = np.any(gate_values != 0, axis=1)
            if not (gates and data == "cells"):
                keep |= np.any(channel_values != 0, axis=1)
        info = _size_info(sample, table, needs_size, progress)[keep]
        gate_values, channel_values = gate_values[keep], channel_values[keep]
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

    names = [gate[-1] for gate in gates]
    weights = list(gates.values())
    parts = [gate_values * weights]
    if counts == Normalisation.COMPOSITION_AND_DENSITY and gates:
        parts.append((0.5 * info[:, 0] / max(info[:, 0].max(), 1))[:, None])
        names.append(CELL_COUNT)
    parts.append(channel_values * list(channels.values()))
    return Prepared(
        values=np.hstack(parts),
        names=names + list(channels),
        sample_of_row=np.repeat(np.arange(len(samples)), [len(rows) for rows in rows_kept]),
        row_in_sample=np.concatenate(rows_kept),
    )


def normalise(values: Floats, info: Floats, how: Normalisation, binary_above: float = 0) -> Floats:
    """``info`` has the number of cells, size and size inside the tissue for each row."""
    if not values.size:
        return values
    cells, size, inside = (np.where(column == 0, 1, column)[:, None] for column in info.T)
    match how:
        case Normalisation.RAW:
            return values
        case Normalisation.DENSITY:
            return values / size
        case Normalisation.CORRECTED_DENSITY:
            return values / inside
        case Normalisation.COMPOSITION | Normalisation.COMPOSITION_AND_DENSITY:
            return values / cells
        case Normalisation.MAXIMUM:
            return values / _nonzero(np.nanmax(values, axis=0))
        case Normalisation.FOLD_CHANGE:
            return values / _nonzero(np.nanmean(values, axis=0))
        case Normalisation.STANDARDISED:
            centred = values - np.nanmean(values, axis=0)
            if len(values) == 1:
                return centred
            return np.asarray(centred / _nonzero(np.nanstd(values, axis=0, ddof=1)))
        case Normalisation.BINARY:
            return (values > binary_above).astype(np.float64)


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
