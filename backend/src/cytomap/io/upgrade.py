"""Bring results from earlier versions up to date, without losing any or passing them off as new."""

import re
from collections.abc import Iterable
from dataclasses import replace
from itertools import zip_longest

import numpy as np

from cytomap.core.model import Model
from cytomap.core.neighbourhoods import fill_missing, labels_for_cells
from cytomap.core.prepare import IntensityNormalisation, Normalisation
from cytomap.core.progress import silent
from cytomap.core.provenance import (
    densities_of,
    inputs_of,
    lasting,
    measured_in,
    names_used,
    parents,
    record,
    within,
)
from cytomap.core.sample import AXES, CELL_COUNT, Neighbourhoods, Sample, Table

RULES = 5
"""Goes up when the same settings start to give different results. Files without it have 1."""

RUNS = re.compile(
    "(UMAP|t-SNE|PHATE|Principal components|TSCAN|(L|Hessian l)ocally linear embedding) [12]"
)
"""What the results of a dimensionality reduction are called unless somebody chose a name."""
COMPARED = {
    IntensityNormalisation.STANDARDISED,
    IntensityNormalisation.MAXIMUM,
    IntensityNormalisation.FOLD_CHANGE,
    IntensityNormalisation.BINARY,
}
"""Ways to normalise that use averages if a scan has them, rather than totals."""

EMPTIES = "it put neighbourhoods without any cells in its regions"
ZEROS = "it left out rows that measure 0, which are now used"
UNKNOWN = "it may have left out rows that measure 0, or used neighbourhoods without any cells"
DENSITIES = "an earlier version did not keep the units and sizes behind its densities"
TOTALS = "it may have been drawn on the total of a channel, and plots now show the average"
SOURCES = "an earlier version did not keep which regions it was made from"
KINDS = "an earlier version did not keep what kind of measurements it was found from"
MEANS = "its averages counted cells without a value as 0, and those are now left out"


def upgrade(samples: list[Sample], models: dict[str, Model], rules: int) -> list[str]:
    """Correct what earlier versions worked out. Returns notes about the samples.

    Models that cannot be corrected are marked as outdated, which is saved with them.
    """
    notes = _correct(samples, models, rules) if rules < 3 else []
    if rules < 4:
        _start_recording(samples, models)
    _keep_with_models(samples, models, rules)
    return notes


def _start_recording(samples: list[Sample], models: dict[str, Model]) -> None:
    """Files did not say what was in the columns that regions were found from, so go by what is
    there now."""
    for model in models.values():
        found = _tables(samples, model)
        if not model.trained_on and _all_here(found, model):
            trained = model.options["samples"]
            model.trained_on = {s.id: s.microns for s, _ in found if s.name in trained}
        for sample, _ in found[:1]:
            # Without any regions, what other samples have now does not say what was used.
            measures, _, mode = measured_in(sample, model.data, model.options)
            model.measures, model.mode = model.measures or measures, model.mode or mode
        names = names_used(model.options)
        usual = "value" if model.data == "cells" else ""
        model.measures = [
            "label" if name in models else measure or usual
            for name, measure in zip_longest(names, model.measures, fillvalue="")
        ]
        gone = [
            f"{sample.name} has no {'/'.join(used.name)}, which it was found from"
            for sample, _ in found
            for used, content in inputs_of(sample, model).items()
            if not content and used.kind in ("channel", "gate")
        ]
        lost = model.algorithm == "Combined" and not parents(model)
        if not model.outdated:
            _mark(model, SOURCES if lost else "", *gone[:1])
    for sample in samples:
        for table in _all_tables(sample):
            table.origins = {}
    for model in models.values():
        model.came_from = {p: models[p].signature for p in parents(model) if p in models}
    # Regions also depend on what those that they came from were found from, and so on.
    before = None
    while before != (now := [dict(t.origins) for s in samples for t in _all_tables(s)]):
        before = now
        for model in models.values():
            model.trained_from = {}
        for sample in samples:
            for model in models.values():
                record(sample, model)


def _keep_with_models(samples: list[Sample], models: dict[str, Model], rules: int) -> None:
    """Files only said what regions were found from for as long as there were any."""
    for sample in samples:
        for table in _all_tables(sample):
            table.runs = {name: "?" for name in table.channels if RUNS.fullmatch(name)}
    for model in models.values():
        options, found = model.options, _tables(samples, model)
        names = names_used(options)
        model.runs = ["?" if RUNS.fullmatch(name) else "" for name in names]
        # Only versions before the one with these rules kept settings that had no effect.
        guessed = rules < 4 or {"number", "reach"} <= options.keys()
        fitted = model.centres is not None or model.mixture is not None
        kinds = {*names} - {*AXES, CELL_COUNT, *models}
        kinds |= densities_of(model) & {Normalisation.CORRECTED_DENSITY}
        unknown = guessed and fitted and not found and model.data != "cells" and kinds
        if not model.outdated:
            _mark(model, KINDS if unknown else "", _slow_averages(found, model) if fitted else "")
        for name in _without_effect(options):
            options.pop(name, None)
        for sample in samples:
            if sample.id in model.trained_on and sample.id not in model.trained_from:
                known = next((t.origins.get(model.name) for s, t in found if s is sample), None)
                now = {u: c for u, c in inputs_of(sample, model).items() if c}
                model.trained_from[sample.id] = lasting(known or now)
    # Signatures now have more in them.
    for _ in models:
        for model in models.values():
            model.came_from = {p: models[p].signature for p in parents(model) if p in models}


def _slow_averages(found: list[tuple[Sample, Table]], model: Model) -> str:
    """Whether averages that are now over the cells with a value used to be over all of them."""
    names = [chosen["name"] for chosen in model.options.get("channels") or []]
    how = model.options.get("intensities")
    for sample, table in found:
        blank = [n for n in names if n in sample.channels and np.isnan(sample.channels[n]).any()]
        if isinstance(table, Neighbourhoods) and table.averaged and blank and how in COMPARED:
            return MEANS
    return ""


def _without_effect(options: dict[str, object]) -> set[str]:
    """Settings that a model has but did not use, given the others."""
    unused = {"number", "n_clusters"} if options.get("algorithm") == "DBSCAN" else set[str]()
    if options.get("algorithm") and not unused:
        unused = {"reach", "min_points"}
        if options.get("number") != "Choose myself":
            unused.add("n_clusters")
    if options.get("algorithm") and options.get("data") == "cells":
        unused.add("counts")
    for how, name in (
        ("One cell type or channel", "order_name"),
        ("An equation", "order_equation"),
    ):
        if options.get("order_by") != how:
            unused.add(name)
    return unused


def _all_tables(sample: Sample) -> list[Table]:
    return [sample, *sample.neighbourhoods.values()]


def _correct(samples: list[Sample], models: dict[str, Model], rules: int) -> list[str]:
    unsure = [model for model in models.values() if not model.outdated]
    for model in unsure:
        _mark(model, _rows_used(samples, model), DENSITIES if densities_of(model) else "")
    # Versions with rules 2 were never published, but had already done this.
    notes = _separate_results(samples, models) if rules < 2 else []
    for sample in samples:
        for table in sample.neighbourhoods.values():
            _check_sizes(table)
        notes += _without_infinity(sample)
        notes += _current_regions(sample, models)
        for each in (sample, *sample.neighbourhoods.values()):
            each.unchecked |= _flags(each)
    if any(name not in AXES for sample in samples for name in sample.channels):
        notes.append(
            "Channels made from equations need making again if they compared or divided values "
            "that were blank or infinite. The file does not say which channels were made that way"
        )
    for model in unsure:
        _mark(model, _changed_columns(samples, model), _outside_parent(samples, model))
        model.trained_on = {}
    return notes


def _mark(model: Model, *reasons: str) -> None:
    model.outdated = ", and ".join(r for r in (model.outdated, *reasons) if r)


def _check_sizes(table: Neighbourhoods) -> None:
    """MATLAB's sizes were deliberate, and areas were always right. Volumes were not accurate."""
    sizes = table.effective_size
    if table.averaged:
        table.mode = "MATLAB slow"
    elif sizes is not None and np.allclose(sizes, table.size, rtol=1e-9, atol=0):
        table.mode = "MATLAB fast"
    elif table.dimensions == 3:
        table.effective_size = None


def _flags(table: Table) -> set[str]:
    """Columns that could be whether something is true, where a blank used to be made 0 or 1."""
    names = table.own if isinstance(table, Neighbourhoods) else table.channels.keys()
    return {
        name
        for name in names
        if name not in AXES
        and (known := table.channels[name][np.isfinite(table.channels[name])]).size
        and np.isin(known, (0, 1)).all()
    }


def _tables(samples: list[Sample], model: Model) -> list[tuple[Sample, Table]]:
    """The rows that a model divided, in each sample that still has its regions."""
    return [
        (sample, table)
        for sample in samples
        if (table := sample if model.data == "cells" else sample.neighbourhoods.get(model.data))
        and model.name in table.labels
    ]


def _all_here(tables: list[tuple[Sample, Table]], model: Model) -> bool:
    """Whether the file still has the regions of every sample that the model was found from."""
    trained = model.options.get("samples") or []
    return bool(trained) and set(trained) <= {sample.name for sample, _ in tables}


def _rows_used(samples: list[Sample], model: Model) -> str:
    """Whether other rows would be used now, going by the ones that were left out."""
    paths = [tuple(chosen["path"]) for chosen in model.options.get("cell_types", [])]
    names = [chosen["name"] for chosen in model.options.get("channels", [])]
    # Cells were always chosen by their types alone, if there were any.
    if model.algorithm in ("Drawn", "Combined") or not names or (paths and model.data == "cells"):
        return ""
    tables = _tables(samples, model)
    sure = _all_here(tables, model)
    for _, table in tables:
        labels = table.labels[model.name]
        occupied = np.ones(len(table), dtype=np.bool_)
        if isinstance(table, Neighbourhoods):
            occupied = table.counts > 0
            if (labels[~occupied] > 0).any():
                return EMPTIES
        used = [table.gates.get(path) for path in paths]
        used += [table.column(name) if name in table.column_names() else None for name in names]
        left_out = occupied & (labels == 0)
        for values in used:
            if values is None:
                sure = False
            else:
                left_out &= values == 0
        for name in filter(None, [model.options.get("within_model")]):
            if name in table.labels:
                left_out &= _wanted(table, model, name)
        if left_out.any():
            return ZEROS
    return "" if sure else UNKNOWN


def _changed_columns(samples: list[Sample], model: Model) -> str:
    """Whether the same names now give other values in neighbourhoods."""
    if model.data == "cells":
        return ""
    axes = model.options.get("axes") or []
    names = [*axes, *(chosen["name"] for chosen in model.options.get("channels", []))]
    names = [name for name in names if name not in (*AXES, CELL_COUNT)]
    for sample in samples:
        table = sample.neighbourhoods.get(model.data)
        if table is None:
            continue
        for name in names:
            if name in table.own:
                continue
            if name not in sample.channels:
                continue
            if table.averaged and np.isfinite(sample.channels[name]).all():
                continue
            if table.averaged:
                return MEANS
            if name in axes:
                return TOTALS
    return ""


def _outside_parent(samples: list[Sample], model: Model) -> str:
    """Whether it has rows that are not in the regions that it should be within."""
    for name in within(model):
        for sample, table in _tables(samples, model):
            if name not in table.labels:
                return f"{sample.name} no longer has {name}, which it came from"
            if (table.labels[model.name][~_wanted(table, model, name)] > 0).any():
                return f"{name}, which it came from, has changed in {sample.name}"
    return ""


def _wanted(table: Table, model: Model, parent: str) -> np.ndarray:
    """The rows in the regions of another model that this one should be within."""
    wanted = model.options.get("regions") or _numbers(model.options.get("within_regions", ""))
    within = table.labels[parent]
    return np.isin(within, wanted) if wanted else within > 0


def _numbers(text: str) -> list[int]:
    """Regions written such as 1, 3-5. Empty for all of them, or if it cannot be read."""
    found: list[int] = []
    for part in filter(None, re.split(r"[,|\s]+", text)):
        if not (match := re.fullmatch(r"(\d+)(?:-(\d+))?", part)):
            return []
        found += range(int(match[1]), int(match[2] or match[1]) + 1)
    return found


def _separate_results(samples: list[Sample], models: dict[str, Model]) -> list[str]:
    """Forget what was counted from the cells, but keep results that only share a channel's name.

    Earlier versions did not say which was which, so work it out by counting again.
    """
    found = [
        (sample, scan, table, name)
        for sample in samples
        for scan, table in sample.neighbourhoods.items()
        for name in _not_counted(sample, table)
    ]
    taken = {n for s in samples for t in (s, *s.neighbourhoods.values()) for n in t.column_names()}
    names: dict[str, str] = {}
    notes = []
    for _, _, _, old in found:
        if old not in names:
            new, number = f"{old} (neighbourhoods)", 2
            while new in taken or new in models:
                new, number = f"{old} (neighbourhoods {number})", number + 1
            names[old] = new
            taken.add(new)
    # Samples without such a channel for their cells already have the same result as their own.
    moved = {(scan, old) for _, scan, _, old in found}
    also = [
        (sample, scan, table, old)
        for scan, old in sorted(moved)
        for sample in samples
        if (table := sample.neighbourhoods.get(scan)) and old in table.own
    ]
    for sample, _, table, old in [*found, *also]:
        values = table.channels.pop(old)
        table.measured.pop(old, None)
        table.own.discard(old)
        table.set_own(names[old], values)
        why = (
            f", which is not worked out from the {old} of the cells"
            if old in sample.channels
            else ""
        )
        notes.append(
            f"{sample.name}: the neighbourhoods have their own {old}{why}. It is now called "
            f"{names[old]}"
        )
    for model in models.values():
        for scan, old in moved:
            if scan == model.data:
                _follow(samples, model, old, names[old])
    for sample in samples:
        for table in sample.neighbourhoods.values():
            for name in _counted(sample, table):
                table.forget(channel=name)
    return notes


def _follow(samples: list[Sample], model: Model, old: str, new: str) -> None:
    """Use the new name in a model, if it is what the model was made with."""
    options = model.options
    axes = options.get("axes") or []
    chosen = [channel for channel in options.get("channels", []) if channel.get("name") == old]
    if old not in axes and not chosen:
        return
    tables = _tables(samples, model) or [
        (s, s.neighbourhoods[model.data]) for s in samples if model.data in s.neighbourhoods
    ]
    renamed = [isinstance(table, Neighbourhoods) and new in table.own for _, table in tables]
    if not any(renamed):
        return
    if not all(renamed):
        _mark(model, f"{old} did not mean the same in all of its samples")
    for channel in chosen:
        channel["name"] = new
    if axes:
        options["axes"] = [new if axis == old else axis for axis in axes]
    if options.get("order_name") == old:
        options["order_name"] = new
    if isinstance(options.get("order_equation"), str):
        options["order_equation"] = options["order_equation"].replace(f"[{old}]", f"[{new}]")


def _counted(sample: Sample, table: Neighbourhoods) -> list[str]:
    """Channels that should have been worked out from the cells."""
    return [
        name
        for name in table.channels
        if name not in AXES and name not in table.own and name in sample.channels
    ]


def _not_counted(sample: Sample, table: Neighbourhoods) -> list[str]:
    names = _counted(sample, table)
    if not names:
        return []

    def added(values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        cells = Sample(channels={a: sample.channels[a] for a in AXES} | values)
        empty = replace(
            table,
            channels={a: table.channels[a] for a in AXES},
            gates={},
            labels={},
            measured={},
            own=set(),
            averaged=False,
        )
        fill_missing(cells, empty, [], values, silent)
        return empty.channels

    ways = []
    with np.errstate(all="ignore"):
        for infinite in (True, False):
            # The largest number used to stand for infinity.
            values, measured = {}, {}
            for i, name in enumerate(names):
                column = sample.channels[name]
                known = ~np.isnan(column) if infinite else np.isfinite(column)
                values[f"v{i}"] = np.nan_to_num(np.where(known, column, 0))
                measured[f"k{i}"] = known.astype(np.float64)
            found = added(values | measured | {"cells": np.ones(len(sample))})
            totals = [found[f"v{i}"] for i in range(len(names))]
            ways.append(totals)
            if table.averaged:
                ways[-1] = [t / np.maximum(table.counts, 1) for t in totals]
                ways.append([t / np.maximum(found[f"k{i}"], 1) for i, t in enumerate(totals)])
        # Compare where the same cells are still found, in case neighbourhoods had other edges.
        rows = (found["cells"].round() == table.counts) & (table.counts > 0)

        def same(saved: np.ndarray, counted: np.ndarray) -> bool:
            saved, counted = saved[rows], counted[rows]
            finite = np.abs(counted[np.isfinite(counted)])
            slack = 1e-9 * float(finite.max(initial=0))
            return bool(np.allclose(saved, counted, rtol=1e-6, atol=slack, equal_nan=True))

        return [
            name
            for i, name in enumerate(names)
            if (table.counts > 0).any()
            and not (rows.any() and any(same(table.channels[name], way[i]) for way in ways))
        ]


def _without_infinity(sample: Sample) -> list[str]:
    changed = []
    for table in (sample, *sample.neighbourhoods.values()):
        for name, values in table.channels.items():
            if name not in AXES and np.isinf(values).any():
                table.channels[name] = np.where(np.isinf(values), np.nan, values)
                changed.append(name)
    if not changed:
        return []
    return [
        f"{sample.name}: infinite values of {_listed(changed)}, such as from dividing by zero, are "
        "now blank, and averages leave them out"
    ]


def _current_regions(sample: Sample, models: dict[str, Model]) -> list[str]:
    notes, gone = [], []
    for name in list(sample.labels):
        if (model := models.get(name)) is None or model.data == "cells":
            continue
        table = sample.neighbourhoods.get(model.data)
        if table is None or name not in table.labels:
            del sample.labels[name]
            gone.append(name)
            continue
        labels = labels_for_cells(sample, table, table.labels[name])
        if moved := int((labels != sample.labels[name]).sum()):
            notes.append(
                f"{sample.name}: {moved:,} cells changed their region of {name}, because cells now "
                "get one only from a neighbourhood that they are inside"
            )
        sample.labels[name] = labels
    if gone:
        notes.append(
            f"{sample.name}: cells no longer have regions of {_listed(gone)}, because the "
            "neighbourhoods that they came from have been replaced or removed"
        )
    return notes


def _listed(names: Iterable[str]) -> str:
    return ", ".join(dict.fromkeys(names))
