"""Pieces shared by several analyses."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from cytomap.analyses.base import (
    CellType,
    Channel,
    Context,
    Options,
    channel_weights,
    gate_weights,
    widget,
)
from cytomap.core.model import Model
from cytomap.core.neighbourhoods import fill_missing
from cytomap.core.prepare import (
    IntensityNormalisation,
    Normalisation,
    Prepared,
    Scaling,
    prepare,
)
from cytomap.core.sample import AXES, DataType, Neighbourhoods, Sample, Table

NormalisePer = Annotated[Literal["Sample", "Dataset"], Field(title="Normalise within each")]
Layout = Annotated[Literal["One per sample", "All samples together"], Field(title="Figures")]
Scale = Literal["Linear", "Log"]
OrderedText = Annotated[str, Field(json_schema_extra=widget("text", placeholder="1, 2, 3"))]


MOST_NUMBERS = 10_000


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
    allow_missing: bool = False,
    rows: Sequence[np.ndarray] | None = None,
    scaling: Scaling | None = None,
) -> Prepared:
    for channel in channels:
        if channel.name in context.models:
            context.model(channel.name)
    return prepare(
        samples,
        data,
        gate_weights(cell_types),
        channel_weights(channels),
        counts=counts,
        intensities=intensities,
        per_sample=per == "Sample",
        drop_empty=drop_empty,
        allow_missing=allow_missing,
        rows=rows,
        progress=context.progress,
        scaling=scaling,
    )


def settings_used(options: Options, leave_out: set[str]) -> dict[str, Any]:
    """The settings that had an effect. Those that the form hides, given the others, had none."""
    values = options.model_dump(mode="json")

    def shown(name: str) -> bool:
        extra = type(options).model_fields[name].json_schema_extra
        when: Any = extra.get("when", {}) if isinstance(extra, dict) else {}
        return all(shown(other) and values[other] in allowed for other, allowed in when.items())

    return {name: v for name, v in values.items() if name not in leave_out and shown(name)}


def missing_types(samples: Sequence[Sample], cell_types: Sequence[CellType]) -> list[str]:
    """Notes about samples without some of these cell types. At least one sample must have each."""
    notes = []
    for path in dict.fromkeys(tuple(c.path) for c in cell_types):
        without = [s.name for s in samples if path not in s.gates]
        if len(without) == len(samples):
            raise ValueError(f"{without[0]} has no cell type called {'/'.join(path)}")
        if without:
            notes.append(f"No {'/'.join(path)} in {', '.join(without)}, so nothing is shown for it")
    return notes


def rows_with(
    context: Context, samples: Sequence[Sample], data: DataType, cell_types: Sequence[CellType]
) -> list[np.ndarray]:
    """Which rows of each sample have any of these cell types, or any cells if none are given."""
    paths = [tuple(c.path) for c in cell_types]
    found = []
    for sample in samples:
        table = sample.table(data)
        if isinstance(table, Neighbourhoods):
            fill_missing(sample, table, paths, [], context.progress)
        used = np.zeros(len(table), dtype=np.bool_)
        for path in paths:
            if path in table.gates:
                used |= table.gates[path] > 0
        if not paths:
            used = table.counts > 0 if isinstance(table, Neighbourhoods) else ~used
        found.append(used)
    return found


def average_label(channel: str, data: DataType) -> str:
    """What to call a channel on an axis that shows its average for neighbourhoods."""
    return channel if data == "cells" or channel in AXES else f"{channel} (average per cell)"


def value_label(channel: str, how: IntensityNormalisation, data: DataType) -> str:
    if how != IntensityNormalisation.SUM:
        return f"{channel}: {str(how).lower()}"
    return channel if data == "cells" else f"{channel}: sum in each neighbourhood"


SampleHandling = Annotated[
    Literal["Each sample", "Each sample group", "All samples together"], Field(title="Figures for")
]


def sample_groups(samples: Sequence[Sample], how: str) -> list[tuple[str, list[int]]]:
    """Names, and positions in ``samples``, of the sets to analyse together."""
    if how == "Each sample":
        return [(sample.name, [i]) for i, sample in enumerate(samples)]
    if how == "All samples together":
        return [("All samples", list(range(len(samples))))]
    numbers = sorted({sample.group for sample in samples})
    return [
        (f"Group {n}", [i for i, sample in enumerate(samples) if sample.group == n])
        for n in numbers
    ]


def cell_type_groups(cell_types: Sequence[CellType]) -> list[tuple[str, list[CellType]]]:
    """Cell types that share a group number are combined; those without one stay separate."""
    groups: dict[object, list[CellType]] = {}
    for i, cell_type in enumerate(cell_types):
        key = ("alone", i) if cell_type.group is None else cell_type.group
        groups.setdefault(key, []).append(cell_type)
    # The last part of the name is enough, unless types inside different ones share it.
    paths = {tuple(c.path) for c in cell_types}
    last = [path[-1] for path in paths]
    names = {p: "/".join(p) if last.count(p[-1]) > 1 else p[-1] for p in paths}
    return [(" and ".join(names[tuple(c.path)] for c in g), g) for g in groups.values()]


@dataclass
class RegionAverages:
    """What regions contain. Every report must use these, so that they agree."""

    each: np.ndarray
    """Average for each sample, cell type or channel, and region. Blank where there are no rows."""
    region: np.ndarray
    """Average of the samples that have each region: a row for each cell type or channel."""
    overall: np.ndarray
    """Average of the regions in each sample, then of the samples. Samples and regions count
    equally, however large they are, as in MATLAB."""
    largest: np.ndarray
    """The value furthest from 0 in any row, to tell real averages from rounding."""

    @property
    def fold(self) -> np.ndarray:
        return self.region / self._usable(self.overall)[:, None]

    @property
    def fraction(self) -> np.ndarray:
        """Compared with the highest average of any region in any sample."""
        highest = np.where(np.isfinite(self.each), self.each, -np.inf).max(axis=(0, 2))
        return self.region / self._usable(highest)[:, None]

    def _usable(self, below: np.ndarray) -> np.ndarray:
        """Blank unless clearly above 0, because dividing by anything else means nothing."""
        good = np.isfinite(below) & (below > 1e-9 * self.largest)
        return np.where(good, below, np.nan)


def undefined_note(what: str, values: np.ndarray, names: Sequence[str]) -> list[str]:
    """A note naming the rows of a comparison that are blank for every region."""
    blank = [n for n, row in zip(names, values, strict=True) if not np.isfinite(row).any()]
    if not blank:
        return []
    return [
        f"{what} is blank for {', '.join(blank)}, because what it would be divided by is not "
        "above 0"
    ]


FOLD_NOTE = (
    "Fold change compares the average of the samples that have a region with an overall average, "
    "in which every sample counts equally, and every region within a sample"
)


def average_regions(
    values: Sequence[np.ndarray], labels: Sequence[np.ndarray], n: int
) -> RegionAverages:
    """Average the rows of each sample's regions, leaving out rows without a value."""
    each = np.full((len(values), values[0].shape[1], n), np.nan)
    for s, (own, label) in enumerate(zip(values, labels, strict=True)):
        for region in range(n):
            each[s, :, region] = nanmean(own[label == region + 1], 0)
    size = np.array([np.where(np.isfinite(v), np.abs(v), 0).max(axis=0, initial=0) for v in values])
    return RegionAverages(each, nanmean(each, 0), nanmean(nanmean(each, 2), 0), size.max(axis=0))


def nanmean(values: np.ndarray, axis: int) -> np.ndarray:
    known = np.isfinite(values).sum(axis=axis)
    return np.where(known, np.nansum(values, axis=axis) / np.maximum(known, 1), np.nan)


ASSIGNED = "% of assigned rows"
COVERAGE = ["Assigned rows", "Rows with cells", "All rows"]


def coverage(found: Regions) -> list[list[int]]:
    """For each sample, how many rows are in a region, have any cells, and exist."""
    return [
        [
            int((labels > 0).sum()),
            int((table.counts > 0).sum()) if isinstance(table, Neighbourhoods) else len(table),
            len(table),
        ]
        for table, labels in zip(found.tables, found.labels, strict=True)
    ]


def coverage_note(found: Regions) -> str:
    each = [
        f"{s.name} {assigned:,} of {total:,}"
        for s, (assigned, _, total) in zip(found.samples, coverage(found), strict=True)
    ]
    return f"Percentages leave out rows outside every region. Assigned rows: {', '.join(each)}"


def can_log(kinds: Iterable[str], notes: list[str]) -> bool:
    """Whether a log scale suits these ways of normalising, with a note if it does not."""
    kinds = list(kinds)
    if Normalisation.STANDARDISED in kinds:
        notes.append("Standardised values can be negative, so the log scale was not used")
        return False
    for how in (IntensityNormalisation.BINARY, Normalisation.BINARY):
        if how in kinds:
            notes.append(f"{how} is only ever yes or no, so the log scale was not used")
            return False
    return True


def blank_undefined(
    data: Prepared,
    cell_types: Sequence[CellType],
    channels: Sequence[Channel],
    counts: Normalisation,
    intensities: IntensityNormalisation,
    per: str,
    samples: Sequence[Sample],
    notes: list[str],
) -> None:
    """Blank whatever is 0 everywhere, if it was to be divided by its own maximum or mean.

    Clustering counts those as 0 so that it can go on. A report must not, because 0 would look like
    a measurement and pull averages down. Call this after ``features``, before using the values.
    ``prepare`` has already refused a maximum or mean that is below 0.
    """
    how = [str(counts)] * len(cell_types) + [str(intensities)] * len(channels)
    weights = [t.weight for t in cell_types] + [c.weight for c in channels]
    # Cell types come first and channels last. The number of cells may be between them.
    last = data.values.shape[1] - len(channels)
    places = [*range(len(cell_types)), *range(last, last + len(channels))]
    groups = [("", np.ones(len(data.values), dtype=np.bool_))]
    if per == "Sample":
        groups = [(f" in {s.name}", data.sample_of_row == i) for i, s in enumerate(samples)]
    for column, kind, weight in zip(places, how, weights, strict=True):
        if kind not in (Normalisation.MAXIMUM, Normalisation.FOLD_CHANGE) or not weight:
            continue
        for where, rows in groups:
            own = data.values[rows, column]
            known = own[np.isfinite(own)]
            if len(known) and not known.any():
                data.values[rows, column] = np.nan
                notes.append(
                    f"{data.names[column]}{where} is 0 everywhere, so its {kind.lower()} is blank"
                )


RegionGroups = Annotated[
    str, Field(title="Regions", json_schema_extra=widget("text", placeholder="1, 2 | 3, 4"))
]
"""Lists of region numbers, with | between groups. Blank means all regions together."""


def region_groups(text: str, model: Model) -> list[tuple[str, list[int]]]:
    if not text.strip():
        return [("All regions", list(range(1, model.n_clusters + 1)))]
    groups = []
    for part in text.split("|"):
        if not part.strip(" ,"):
            raise ValueError("Each group of regions needs at least one number")
        numbers = chosen_regions(part, model, allow_outside=True)
        groups.append((region_names(numbers, model), numbers))
    return groups


def chosen_regions(text: str, model: Model, allow_outside: bool = False) -> list[int]:
    """Read region numbers, which must exist. Blank means all, and 0 means outside every region."""
    numbers = numbers_in(text)
    for n in numbers:
        if n > model.n_clusters or (n == 0 and not allow_outside):
            raise ValueError(f"{model.name} has no region {n}")
    return numbers or list(range(1, model.n_clusters + 1))


def region_names(numbers: Sequence[int], model: Model) -> str:
    return ", ".join(model.names[n - 1] if n else "Outside every region" for n in numbers)


def numbers_in(text: str) -> list[int]:
    """Read whole numbers and ranges, such as "1, 3-5"."""
    numbers: list[int] = []
    for part in text.replace(",", " ").split():
        first, _, last = part.partition("-")
        if not re.fullmatch(r"[0-9]{1,9}(-[0-9]{1,9})?", part):
            raise ValueError(f"Write numbers such as 1, 3-5, not {text.strip()!r}")
        low, high = int(first), int(last or first)
        if high < low:
            raise ValueError(f"Write the smaller number first: {high}-{low}, not {part}")
        if high - low >= MOST_NUMBERS:
            raise ValueError(f"{part} is too many numbers")
        numbers += range(low, high + 1)
    return list(dict.fromkeys(numbers))


def members(sample: Sample, cell_types: Sequence[CellType]) -> np.ndarray:
    """Cells of any of the given types, or every cell if none are given."""
    if not cell_types:
        return np.ones(len(sample), dtype=np.bool_)
    found = np.zeros(len(sample), dtype=np.bool_)
    for cell_type in cell_types:
        path = tuple(cell_type.path)
        if path not in sample.gates:
            raise ValueError(f"{sample.name} has no cell type called {'/'.join(path)}")
        found |= sample.gates[path].astype(np.bool_)
    return found


def new_name(wanted: str, taken: Iterable[str], replace: bool = False) -> str:
    name = wanted.strip()
    if not name:
        raise ValueError("Give it a name")
    if name in taken and not replace:
        raise ValueError(f"There is already something called {name}. Choose another name")
    return name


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
