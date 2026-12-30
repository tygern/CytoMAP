"""Bring results from earlier versions up to date, without losing any or passing them off as new."""

from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from cytomap.core.model import Model
from cytomap.core.neighbourhoods import fill_missing, labels_for_cells
from cytomap.core.prepare import Normalisation
from cytomap.core.progress import silent
from cytomap.core.sample import AXES, CELL_COUNT, Neighbourhoods, Sample, Table

RULES = 2
"""Goes up when the same settings start to give different results. Files without it have 1."""


PARENTS = ("within", "within_model", "made_from")
"""Settings of a model that name others."""

EMPTIES = "it put neighbourhoods without any cells in its regions"
ZEROS = "it left out rows that measure 0, which are now used"
UNKNOWN = "it may have left out rows that measure 0, or used neighbourhoods without any cells"
VOLUMES = "its densities used volumes inside the tissue that were not accurate"
TOTALS = "it may have been drawn on the total of a channel, and plots now show the average"
UNITS = "nothing says whether its densities are for areas or for volumes"


def upgrade(samples: list[Sample], models: dict[str, Model], drawn_on_totals: bool) -> list[str]:
    """Correct what earlier versions worked out. Returns notes about the samples.

    Models that cannot be corrected are marked as outdated, which is saved with them.
    ``drawn_on_totals`` is for versions that showed the total of a channel in neighbourhoods.
    """
    for model in models.values():
        _mark(model, _rows_used(samples, model), _old_volumes(samples, model))
    notes = _separate_results(samples, models)
    for sample in samples:
        for table in sample.neighbourhoods.values():
            if not table.averaged:  # Otherwise it is MATLAB's own number.
                table.effective_size = None
        notes += _without_infinity(sample)
        notes += _current_regions(sample, models)
    if any(name not in AXES for sample in samples for name in sample.channels):
        notes.append(
            "Channels made from equations need making again if they compared or divided values "
            "that were blank or infinite. The file does not say which channels were made that way"
        )
    if drawn_on_totals:
        for model in models.values():
            _mark(model, TOTALS if _on_a_total(samples, model) else "")
    check_models(samples, models)
    # Whatever was found from outdated regions is no better than they are.
    waiting = [model for model in models.values() if model.outdated]
    while waiting:
        source = waiting.pop()
        for model in models.values():
            if not model.outdated and source.name in parents(model):
                _mark(model, f"it was made from {source.name}, which is out of date")
                waiting.append(model)
    return notes


def check_models(samples: list[Sample], models: dict[str, Model]) -> None:
    """Mark models that could not be used the same way again, for lack of something in the file."""
    for model in models.values():
        gone = [n for n in parents(model, ("within", "within_model")) if n not in models]
        if gone and not model.outdated:
            _mark(model, f"{gone[0]}, which it is within, is not in the file")
        reusable = model.centres is not None or model.mixture is not None
        if model.flat is None and reusable and densities_of(model):
            tables = _tables(samples, model)
            kinds = {table.flat for _, table in tables if isinstance(table, Neighbourhoods)}
            if len(kinds) == 1 and _all_here(tables, model):
                [model.flat] = kinds
            elif not model.outdated:
                _mark(model, UNITS)


def parents(model: Model, keys: Iterable[str] = PARENTS) -> list[str]:
    """The names of the models that this one came from."""
    found = [model.options.get(key) or [] for key in keys]
    return [n for used in found for n in ([used] if isinstance(used, str) else used)]


def densities_of(model: Model) -> set[str]:
    """The kinds of density that a model was found from, if any."""
    if model.data == "cells":
        return set()
    used = {
        model.options.get(how)
        for of, how in (("cell_types", "counts"), ("channels", "intensities"))
        if model.options.get(of)
    }
    return {str(how) for how in used} & {Normalisation.DENSITY, Normalisation.CORRECTED_DENSITY}


def _mark(model: Model, *reasons: str) -> None:
    model.outdated = ", and ".join(r for r in (model.outdated, *reasons) if r)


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
        for name in parents(model, ("within_model",)):
            if name in table.labels:
                left_out &= table.labels[name] > 0
        if left_out.any():
            return ZEROS
    return "" if sure else UNKNOWN


def _old_volumes(samples: list[Sample], model: Model) -> str:
    """Areas were always right, and MATLAB's sizes have not changed."""
    if Normalisation.CORRECTED_DENSITY not in densities_of(model):
        return ""
    tables = _tables(samples, model)
    right = [
        table.averaged or table.dimensions == 2
        for _, table in tables
        if isinstance(table, Neighbourhoods)
    ]
    return "" if all(right) and _all_here(tables, model) else VOLUMES


def _on_a_total(samples: list[Sample], model: Model) -> bool:
    axes = [a for a in model.options.get("axes") or [] if a not in (*AXES, CELL_COUNT)]
    if model.data == "cells":
        return False
    tables = _tables(samples, model) or [
        (sample, sample.neighbourhoods.get(model.data, sample)) for sample in samples
    ]
    return any(
        axis in sample.channels and not (isinstance(table, Neighbourhoods) and axis in table.own)
        for sample, table in tables
        for axis in axes
    )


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
