"""What regions were found from, and whether that is still the same.

Each table remembers every column that its regions were found from, with a fingerprint of what the
column held. Each model remembers what kind of measurement it needs. Comparing them with what is
there now shows what is out of date, whatever caused it.
"""

import hashlib
import weakref
from collections.abc import Callable, Iterable, Mapping
from itertools import zip_longest
from typing import Any

import numpy as np

from cytomap.core.model import Model
from cytomap.core.neighbourhoods import labels_for_cells
from cytomap.core.prepare import IntensityNormalisation, Normalisation
from cytomap.core.sample import (
    AXES,
    CELL_COUNT,
    DataType,
    Input,
    Inputs,
    Neighbourhoods,
    Sample,
    Table,
)

WITHIN = ("within", "within_model")
PARENTS = (*WITHIN, "made_from")
"""Settings of a model that name others."""

SCALE = Input("cells", "scale", ("",))
FROM_CELLS = {"", "value", "total", "average"}
"""Measures that come from a channel of the cells. Blank is not known."""
_WORDS = {
    "value": "values of {0} for each cell",
    "own": "{0} worked out for the neighbourhoods themselves",
    "total": "the total of {0} over the cells",
    "average": "the average of {0} over the cells",
    "label": "the region numbers of {0}",
    "gate": "the number of {0} cells",
}
_ADDED_UP = {
    IntensityNormalisation.SUM,
    IntensityNormalisation.DENSITY,
    IntensityNormalisation.CORRECTED_DENSITY,
}


# What a model uses


def names_used(settings: Mapping[str, Any]) -> list[str]:
    """The channels that were compared, or the axes that were drawn on."""
    return list(settings.get("axes") or [c["name"] for c in settings.get("channels") or []])


def within(model: Model) -> list[str]:
    """Regions that these could not be found without."""
    named = [model.options[key] for key in WITHIN if model.options.get(key)]
    pairs = zip(names_used(model.options), model.measures, strict=False)
    named += [name for name, measure in pairs if measure == "label"]
    return [name for name in dict.fromkeys(named) if name != model.name]


def parents(model: Model) -> list[str]:
    """The names of the regions that these came from."""
    made = model.options.get("made_from") or []
    names = [*within(model), *([made] if isinstance(made, str) else made)]
    return [name for name in dict.fromkeys(names) if name != model.name]


def densities_of(model: Model) -> set[str]:
    """The kinds of density that a model was found from, if any."""
    return _densities(model.data, model.options)


def _densities(data: DataType, settings: Mapping[str, Any]) -> set[str]:
    if data == "cells":
        return set()
    used = {
        settings.get(how)
        for of, how in (("cell_types", "counts"), ("channels", "intensities"))
        if settings.get(of)
    }
    return {str(how) for how in used} & {Normalisation.DENSITY, Normalisation.CORRECTED_DENSITY}


def measures_in(sample: Sample, data: DataType, settings: Mapping[str, Any]) -> list[str]:
    """What each channel or axis means in a sample. Two things can have the same name."""
    table = sample.table(data)

    def measure(name: str) -> str:
        if name in table.labels:
            return "label"
        if isinstance(table, Neighbourhoods):
            if name in (*AXES, CELL_COUNT) or name in table.own:
                return "own"
            if name in table.channels and name not in sample.channels:
                return "own"
        if name in sample.channels:
            if not isinstance(table, Neighbourhoods):
                return "value"
            how = settings.get("intensities")
            averaged = table.averaged and how not in _ADDED_UP
            return "average" if averaged or how in (None, "Average per cell") else "total"
        drawn = settings.get("axes") and name in {"/".join(path) for path in sample.gates}
        return "gate" if drawn else ""

    return [measure(name) for name in names_used(settings)]


def mode_in(sample: Sample, data: DataType, settings: Mapping[str, Any]) -> str:
    """How the parts of neighbourhoods inside the tissue were measured, if that was used."""
    table = sample.table(data)
    if not isinstance(table, Neighbourhoods):
        return ""
    used = Normalisation.CORRECTED_DENSITY in _densities(data, settings)
    return (table.mode or "Corrected") if used else ""


def check_measures(
    first: str,
    names: list[str],
    measures: list[str],
    mode: str,
    samples: Iterable[Sample],
    data: DataType,
    settings: Mapping[str, Any],
) -> None:
    """Refuse samples where the same names or densities mean something else than they did."""
    for sample in samples:
        now = measures_in(sample, data, settings)
        for name, was, found in zip(names, measures, now, strict=False):
            if was and found and was != found:
                raise ValueError(
                    f"{first} {_WORDS[was].format(name)}, but {sample.name} has "
                    f"{_WORDS[found].format(name)}. Make {name} the same way there, or give one of "
                    "them another name and find the regions again"
                )
        found = mode_in(sample, data, settings)
        if mode and found != mode:
            raise ValueError(
                f"{first} densities in “{mode}” neighbourhoods, but {sample.name} has “{found}” "
                "ones, which measure the space inside the tissue differently. Make its "
                f"neighbourhoods again with “{mode}”, or find the regions again"
            )


def rename_used(model: Model, kinds: Iterable[str], names: Mapping[str, str]) -> bool:
    """Follow new names of what a model uses. Returns whether it used any of them."""
    options, kinds, changed = model.options, set(kinds), {}
    now = names_used(options)
    for i, (name, measure) in enumerate(zip_longest(now, model.measures[: len(now)], fillvalue="")):
        if measure in kinds and name in names:
            now[i] = changed[name] = names[name]
    if options.get("axes"):
        options["axes"] = now
    else:
        for chosen, name in zip(options.get("channels") or [], now, strict=True):
            chosen["name"] = name
    for old, new in changed.items():
        if options.get("order_name") == old:
            options["order_name"] = new
        if options.get("order_equation"):
            options["order_equation"] = options["order_equation"].replace(f"[{old}]", f"[{new}]")
    return bool(changed)


# What regions in a table were found from


_fingerprints: dict[tuple[int, str], tuple[Any, str]] = {}
"""Columns are replaced, never edited in place, so each needs to be read only once."""


def _fingerprint(values: np.ndarray, kind: str) -> str:
    key = (id(values), kind)
    if (known := _fingerprints.get(key)) and known[0]() is values:
        return known[1]
    if kind == "channel":  # There are many ways to write a blank or 0.
        same = np.where(np.isnan(values), np.nan, values) + 0.0
    else:
        same = values.astype(np.bool_ if kind == "gate" else np.int32)
    found = hashlib.blake2b(same.tobytes(), digest_size=16).hexdigest()
    _fingerprints[key] = weakref.ref(values, lambda _: _fingerprints.pop(key, None)), found
    return found


def _content(sample: Sample, used: Input) -> str:
    """A fingerprint of what a sample holds now, or blank if it has no such thing."""
    if used == SCALE:
        return repr(float(sample.microns))
    table = sample if used.place == "cells" else sample.neighbourhoods.get(used.place)
    if table is None:
        return ""
    held: Mapping[Any, np.ndarray] = table.channels
    if used.kind == "gate":
        held = table.gates
    elif used.kind == "label":
        held = table.labels
    elif isinstance(table, Neighbourhoods):
        held = {**table.channels, CELL_COUNT: table.counts}
    values = held.get(used.name if used.kind == "gate" else used.name[0])
    return "" if values is None else _fingerprint(values, used.kind)


def inputs_of(sample: Sample, model: Model) -> Inputs:
    """Everything that finding these regions in a sample uses, whether or not it is there."""
    data = model.data
    used = [Input("cells", "gate", tuple(c["path"])) for c in model.options.get("cell_types") or []]
    paths = {"/".join(path): path for path in sample.gates}
    for name, measure in zip_longest(names_used(model.options), model.measures, fillvalue=""):
        if measure == "gate":
            used.append(Input("cells", "gate", paths.get(name, (name,))))
        elif measure == "own":
            used.append(Input(data, "channel", (name,)))
        elif measure != "label":
            used.append(Input("cells", "channel", (name,)))
    used += [Input(data, "label", (name,)) for name in parents(model)]
    if data != "cells":
        used += [Input("cells", "channel", (axis,)) for axis in AXES]
    if densities_of(model):
        used.append(SCALE)
    return {each: _content(sample, each) for each in used}


def record(sample: Sample, model: Model, also: Inputs | None = None) -> None:
    """Remember what the regions in a sample are being found from, and all that those came from."""
    table = sample if model.data == "cells" else sample.neighbourhoods.get(model.data)
    if table is None or model.name not in table.labels:
        return
    inputs = {used: content for used, content in inputs_of(sample, model).items() if content}
    for parent in parents(model):
        inputs |= table.origins.get(parent, {})
    table.origins[model.name] = inputs | (also or {})
    if table is not sample and model.name in sample.labels:
        itself = Input(model.data, "label", (model.name,))
        sample.origins[model.name] = table.origins[model.name] | {itself: _content(sample, itself)}


def set_regions(sample: Sample, model: Model, labels: np.ndarray) -> None:
    """Give a table its regions, and the cells the regions of the neighbourhoods they are in."""
    table = sample.table(model.data)
    table.labels[model.name] = labels
    if isinstance(table, Neighbourhoods):
        sample.labels[model.name] = labels_for_cells(sample, table, labels)
    record(sample, model)


def rename_inputs(sample: Sample, moved: Callable[[Input], Input]) -> None:
    for table in _tables(sample).values():
        table.origins = {
            name: {moved(used): content for used, content in inputs.items()}
            for name, inputs in table.origins.items()
        }


def rename_column(sample: Sample, place: DataType, old: str, new: str) -> None:
    was, now = Input(place, "channel", (old,)), Input(place, "channel", (new,))
    rename_inputs(sample, lambda used: now if used == was else used)


def before_rows_change(sample: Sample) -> dict[str, Inputs]:
    """What regions of cells no longer match. The rest are blank. Give this to ``carry_over``."""
    return {
        name: {used: "" if _content(sample, used) == was else was for used, was in inputs.items()}
        for name, inputs in sample.origins.items()
    }


def carry_over(sample: Sample, *before: dict[str, Inputs]) -> None:
    """After adding, leaving out or joining rows, regions match just what they did before."""
    sample.origins = {}
    for name in sample.labels:
        found: Inputs = {}
        for held in before:
            for used, was in held.get(name, {}).items():
                # Nothing can change any more in a column that was left out.
                if was or (used not in found and (was := _content(sample, used))):
                    found[used] = was
        if any(name in held for held in before):
            sample.origins[name] = found


def settle(
    before: Mapping[int, Sample], after: Mapping[int, Sample], models: Mapping[str, Model]
) -> None:
    """Record regions that an extension put in a table itself, and forget those that are gone."""
    for key, sample in after.items():
        was = _tables(before[key]) if key in before else {}
        for data, table in _tables(sample).items():
            table.origins = {n: o for n, o in table.origins.items() if n in table.labels}
            for name, labels in table.labels.items():
                model, old = models.get(name), was.get(data)
                if model is None or model.data != data:
                    continue
                replaced = (
                    old is not None
                    and name in old.labels
                    and table.origins.get(name) is old.origins.get(name)
                    and not np.array_equal(old.labels[name], labels)
                )
                if name not in table.origins or replaced:
                    model.measures = model.measures or measures_in(sample, data, model.options)
                    record(sample, model)


# Whether it is still the same


def remember(model: Model, samples: Iterable[Sample], models: Mapping[str, Model]) -> None:
    """Record the scales and models that a new model is being found from."""
    model.trained_on = {sample.id: sample.microns for sample in samples}
    model.came_from = {p: models[p].signature for p in parents(model) if p in models}


def mark_outdated(samples: Iterable[Sample], models: Mapping[str, Model]) -> list[str]:
    """Mark models that no longer match what they came from. Returns a warning about each.

    Only finding or drawing regions again makes them current, by replacing the model.
    """
    samples = list(samples)
    current = [model for model in models.values() if not model.outdated]
    for model in current:
        model.outdated = _change(samples, models, model)
    spreading = True
    while spreading:
        spreading = False
        for model in current:
            stale = [p for p in parents(model) if p in models and models[p].outdated]
            if stale and not model.outdated:
                model.outdated = f"it came from {stale[0]}, which is out of date"
                spreading = True
    return [model.warning for model in current if model.outdated]


def _change(samples: list[Sample], models: Mapping[str, Model], model: Model) -> str:
    for name in within(model):
        if name not in models:
            return f"{name}, which it is within, is missing"
    scaled, divided = bool(densities_of(model)), False
    for sample in samples:
        if scaled and model.trained_on.get(sample.id, sample.microns) != sample.microns:
            return _what_changed(sample, SCALE, True)
        table = _tables(sample).get(model.data)
        if table is None or model.name not in table.labels:
            continue
        divided = True
        for used, was in table.origins.get(model.name, {}).items():
            if used.kind == "label" and used.name[0] not in models:
                continue  # Regions made from others are complete without them.
            if (now := _content(sample, used)) != was:
                return _what_changed(sample, used, bool(now))
    # Without any regions to compare, go by how the others would be found.
    for name, signature in model.came_from.items():
        if not divided and name in models and models[name].signature != signature:
            return f"{name}, which it came from, has changed"
    return ""


def _what_changed(sample: Sample, used: Input, there: bool) -> str:
    if used == SCALE:
        return f"it uses densities, and {sample.name} was calibrated after it was found"
    name = "/".join(used.name)
    if there:
        return f"{name}, which it came from, has changed in {sample.name}"
    return f"{sample.name} no longer has {name}, which it came from"


def _tables(sample: Sample) -> dict[DataType, Table]:
    tables: dict[DataType, Table] = {"cells": sample}
    for scan, table in sample.neighbourhoods.items():
        tables[scan] = table
    return tables
