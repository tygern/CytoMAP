"""Bring results from earlier versions up to date, without losing any or passing them off as new."""

from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from cytomap.core.model import Model
from cytomap.core.neighbourhoods import fill_missing, labels_for_cells
from cytomap.core.progress import silent
from cytomap.core.sample import AXES, Neighbourhoods, Sample

RULES = 2
"""Goes up when the same settings start to give different results. Files without it have 1."""


def upgrade(
    samples: list[Sample], models: dict[str, Model], drawn_on_totals: bool
) -> tuple[list[str], list[str]]:
    """Correct what earlier versions worked out. Returns notes about samples, and about models.

    ``drawn_on_totals`` is for versions that showed the total of a channel in neighbourhoods.
    """
    notes = _separate_results(samples, models)
    for sample in samples:
        notes += _without_infinity(sample)
        notes += _current_regions(sample, models)
    return notes, _about_models(samples, models, drawn_on_totals)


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
    for sample, _, table, old in found:
        values = table.channels.pop(old)
        table.measured.pop(old, None)
        table.set_own(names[old], values)
        notes.append(
            f"{sample.name}: the neighbourhoods have their own {old}, which is not worked out from "
            f"the {old} of the cells. It is now called {names[old]}"
        )
    for sample in samples:
        for table in sample.neighbourhoods.values():
            for name in _counted(sample, table):
                table.forget(channel=name)
    for model in models.values():
        for chosen in model.options.get("channels", []):
            name = chosen.get("name")
            if any(scan == model.data and old == name for _, scan, _, old in found):
                chosen["name"] = names[name]
    return notes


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


def _about_models(
    samples: list[Sample], models: dict[str, Model], drawn_on_totals: bool
) -> list[str]:
    markers = {
        name
        for sample in samples
        for table in (sample, *sample.neighbourhoods.values())
        for name in table.channels
        if name not in AXES
    }
    drawn, found = [], []
    for name, model in models.items():
        axes = model.options.get("axes") or []
        if drawn_on_totals and model.data != "cells" and any(a in markers for a in axes):
            drawn.append(name)
        if model.algorithm != "Drawn" and model.options.get("channels"):
            found.append(name)
    notes = []
    if drawn:
        notes.append(
            f"{_listed(drawn)} may have been drawn on the total of a channel in neighbourhoods. "
            "Plots now show its average, so the same outline would hold other neighbourhoods. "
            "Draw it again before comparing it with new results"
        )
    if found:
        notes.append(
            f"{_listed(found)} may leave out cells that measure 0, which are now used. Find the "
            "regions again before comparing them with new results"
        )
    return notes


def _listed(names: Iterable[str]) -> str:
    return ", ".join(dict.fromkeys(names))
