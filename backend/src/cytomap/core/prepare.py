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
from cytomap.core.sample import AXES, CELL_COUNT, DataType, GatePath, Neighbourhoods, Sample, Table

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


Scaling = dict[str, list[list[float]]]


_TOGETHER = (Normalisation.MAXIMUM, Normalisation.FOLD_CHANGE, Normalisation.STANDARDISED)
"""These compare each row with all of the others."""
_NEED_TOTALS = (Normalisation.RAW, Normalisation.DENSITY, Normalisation.CORRECTED_DENSITY)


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
    scaling: Scaling | None = None
    """What was subtracted from and divided into the values, if all samples shared it."""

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
    scaling: Scaling | None = None,
) -> Prepared:
    """Gates and channels map to the weight each is multiplied by after normalising.

    With ``allow_missing``, a cell type that only some samples have counts as no cells in the
    others. ``rows`` chooses the rows to use in each sample, instead of ``drop_empty``.
    That leaves out neighbourhoods with none of the chosen cell types and nothing measured in the
    channels, and cells of other types. A value of 0 is still a measurement.
    ``scaling`` repeats how the samples were normalised together an earlier time.
    """
    if not samples:
        raise ValueError("Choose at least one sample")
    if not gates and not channels:
        raise ValueError("Choose at least one cell type or channel")
    as_counts = _AS_COUNTS[intensities]
    if intensities == IntensityNormalisation.AVERAGE and data != "cells":
        as_counts = Normalisation.RAW  # The averages are worked out below.
    needs_size = Normalisation.CORRECTED_DENSITY in (counts, as_counts) and data != "cells"

    gate_names = ["/".join(gate) for gate in gates]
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
        read = table.column
        if isinstance(table, Neighbourhoods):
            if intensities == IntensityNormalisation.AVERAGE or (
                table.averaged and as_counts not in _NEED_TOTALS  # MATLAB's slow scan had averages.
            ):
                read = table.average
            else:
                read = table.total
        columns = {name: read(name) for name in table.column_names() if name in channels}
        if isinstance(table, Neighbourhoods):
            for name in columns.keys() & table.channels.keys() - table.own - {*AXES}:
                # MATLAB's averages are 0 where nothing was measured.
                columns[name] = np.where(table.known(name) > 0, columns[name], np.nan)
        channel_values = _columns(sample, columns, list(channels), "channel", len(table))
        keep = np.ones(len(table), dtype=np.bool_)
        if rows is not None:
            keep = rows[number]
        elif drop_empty:
            if gates:
                keep = np.any(gate_values != 0, axis=1)
            if channels and data != "cells":
                measured = np.isfinite(channel_values).any(axis=1)
                if isinstance(table, Neighbourhoods):
                    measured &= table.counts > 0  # Empty space is not a kind of tissue.
                keep = keep | measured if gates else measured
        info = _size_info(sample, table, needs_size, progress)[keep]
        gate_values, channel_values = gate_values[keep], channel_values[keep]
        crowding.append(_crowding(info[:, 0]))
        if per_sample:
            try:
                gate_values = normalise(gate_values, info, counts, binary_above, gate_names)
                # Marker intensities have no natural "present", so more than 1 means above 1.
                channel_values = normalise(channel_values, info, as_counts, 1, list(channels))
            except ValueError as error:
                raise ValueError(f"{sample.name}: {error}") from None
        gate_parts.append(gate_values)
        channel_parts.append(channel_values)
        info_parts.append(info)
        rows_kept.append(np.flatnonzero(keep))

    gate_values, channel_values = np.concatenate(gate_parts), np.concatenate(channel_parts)
    info = np.concatenate(info_parts)
    _check_dimensions(samples, data, counts if gates else None, as_counts if channels else None)
    if not per_sample and len(gate_values):
        if scaling is None:
            scaling = {
                "cell types": _fit(gate_values, counts, gate_names),
                "channels": _fit(channel_values, as_counts, list(channels)),
                "most cells": [[float(max(info[:, 0].max(initial=0), 1))]],
            }
        gate_values = normalise(
            gate_values, info, counts, binary_above, fitted=scaling["cell types"]
        )
        channel_values = normalise(channel_values, info, as_counts, 1, fitted=scaling["channels"])
    if not len(gate_values):
        raise ValueError("There is nothing to analyse: every row is empty")

    full = list(gate_names)
    names = _short_names(list(gates), list(channels))
    weights = list(gates.values())
    parts = [gate_values * weights]
    if counts == Normalisation.COMPOSITION_AND_DENSITY and gates:
        together = np.concatenate(crowding)
        if scaling is not None and not per_sample:
            together = 0.5 * info[:, 0] / scaling["most cells"][0][0]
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
        scaling=None if per_sample else scaling,
    )


def _check_dimensions(samples: Sequence[Sample], data: DataType, *used: object) -> None:
    """Cells in each mm2 and in each mm3 are different kinds of number."""
    densities = (Normalisation.DENSITY, Normalisation.CORRECTED_DENSITY)
    if data == "cells" or not any(how in densities for how in used):
        return
    flat = {s.name: s.neighbourhoods[data].flat for s in samples}
    if len(set(flat.values())) > 1:
        names = ", ".join(name for name, is_flat in flat.items() if is_flat)
        raise ValueError(
            f"{names} has no depth, so its densities are for areas while the others are for "
            "volumes. Use samples of one kind, or normalise another way"
        )


def needs_scaling(counts: Normalisation | None, intensities: IntensityNormalisation | None) -> bool:
    """Whether normalising depends on which rows are normalised together.

    Give None for whichever of cell types and channels are not used.
    """
    together = (*_TOGETHER, Normalisation.COMPOSITION_AND_DENSITY)
    return counts in together or (intensities is not None and _AS_COUNTS[intensities] in together)


def normalise(
    values: Floats,
    info: Floats,
    how: Normalisation,
    binary_above: float = 0,
    names: Sequence[str] = (),
    fitted: list[list[float]] | None = None,
) -> Floats:
    """``info`` has the number of cells, size and size inside the tissue for each row.

    ``fitted`` is what to subtract and divide by, if not to be worked out from these values.
    """
    if not values.size:
        return values
    size, inside = (np.where(column == 0, 1, column)[:, None] for column in info.T[1:])
    cells = info[:, :1]
    if how in _TOGETHER:
        subtract, divide = np.array(_fit(values, how, names) if fitted is None else fitted)
        return np.asarray((values - subtract) / divide)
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
        case _:
            return np.where(np.isnan(values), np.nan, values > binary_above)


def _fit(values: Floats, how: Normalisation, names: Sequence[str] = ()) -> list[list[float]]:
    """What to subtract from each column, and then divide it by. Infinity makes it all 0."""
    n = values.shape[1]
    if how not in _TOGETHER or not values.size:
        return [[0.0] * n, [1.0] * n]
    with warnings.catch_warnings():
        # A column without any values stays blank.
        warnings.filterwarnings("ignore", "All-NaN|Mean of empty|Degrees of freedom")
        if how == Normalisation.STANDARDISED:
            # Rounding can leave a column that is the same everywhere with a tiny spread.
            same = unvarying(values) | (np.isfinite(values).sum(axis=0) == 1)
            spread = np.where(same, np.inf, np.nanstd(values, axis=0, ddof=1))
            return [np.nanmean(values, axis=0).tolist(), spread.tolist()]
        largest = np.nanmax(np.abs(values), axis=0)
        maximum = how == Normalisation.MAXIMUM
        divide = np.nanmax(values, axis=0) if maximum else np.nanmean(values, axis=0)
    if (bad := (largest > 0) & (divide <= 1e-9 * largest)).any():
        which = [str(name) for name, wrong in zip(names, bad, strict=False) if wrong]
        raise ValueError(
            f"{'Fraction of maximum' if maximum else 'Fold change from mean'} means nothing for "
            f"{', '.join(which) or 'these values'}, because the {'highest' if maximum else 'mean'} "
            "is not above 0. Normalise another way, such as Standardised"
        )
    return [[0.0] * n, np.where(largest == 0, np.inf, divide).tolist()]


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
