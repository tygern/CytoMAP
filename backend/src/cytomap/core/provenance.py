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


type Measured = tuple[list[str], list[str], str]
"""The ``measures``, ``runs`` and ``mode`` of a model."""


def measured_in(sample: Sample, data: DataType, settings: Mapping[str, Any]) -> Measured:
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

    measures = [measure(name) for name in names_used(settings)]
    runs = [
        (table if kind == "own" else sample).runs.get(name, "") if kind in _WORDS else ""
        for name, kind in zip(names_used(settings), measures, strict=True)
    ]
    mode = ""
    if isinstance(table, Neighbourhoods):
        inside = Normalisation.CORRECTED_DENSITY in _densities(data, settings)
        mode = (table.mode or "Corrected") if inside else ""
    return measures, runs, mode


def check_measured(
    first: str,
    was: Measured,
    samples: Iterable[Sample],
    data: DataType,
    settings: Mapping[str, Any],
) -> list[str]:
    """Refuse samples where the same names or densities mean something else than they did.

    Returns notes about what cannot be known.
    """
    names, notes = names_used(settings), []
    for sample in samples:
        now = measured_in(sample, data, settings)
        for name, before, found in zip(names, was[0], now[0], strict=False):
            if before and found and before != found:
                raise ValueError(
                    f"{first} {_WORDS[before].format(name)}, but {sample.name} has "
                    f"{_WORDS[found].format(name)}. Make {name} the same way there, or give one of "
                    "them another name and find the regions again"
                )
        for name, before, found in zip(names, was[1], now[1], strict=False):
            if before != found:
                raise ValueError(
                    f"{first} {name} from another run than {sample.name} has, and the numbers of "
                    "separate runs do not mean the same. Make it for all of the samples together, "
                    "then find the regions again"
                )
            if found == "?":
                notes.append(
                    f"An earlier version did not keep which run {name} came from. If it was not "
                    "made for all of these samples together, make it again and find the regions "
                    "again, because the numbers of separate runs do not mean the same"
                )
        if was[2] and now[2] != was[2]:
            raise ValueError(
                f"{first} densities in “{was[2]}” neighbourhoods, but {sample.name} has “{now[2]}” "
                "ones, which measure the space inside the tissue differently. Make its "
                f"neighbourhoods again with “{was[2]}”, or find the regions again"
            )
    return list(dict.fromkeys(notes))


def _as_input(name: str, measure: str, data: DataType) -> Input:
    if measure == "gate":
        return Input("cells", "gate", tuple(name.split("/")))
    if measure == "label":
        return Input(data, "label", (name,))
    return Input(data if measure == "own" else "cells", "channel", (name,))


def uses(model: Model) -> list[Input]:
    """The cell types, channels and axes of a model, by the names that it has for them."""
    names = zip_longest(names_used(model.options), model.measures, fillvalue="")
    types = [tuple(chosen["path"]) for chosen in model.options.get("cell_types") or []]
    return [
        *(Input("cells", "gate", path) for path in types),
        *(_as_input(name, measure, model.data) for name, measure in names),
    ]


# New names


def renaming(old: Input, new: Input) -> Callable[[Input], Input]:
    """Gives something its new name, along with any cell types inside it."""

    def path(name: tuple[str, ...]) -> tuple[str, ...]:
        n = len(old.name)
        return new.name + name[n:] if name[:n] == old.name else name

    def moved(used: Input) -> Input:
        if old.kind == "gate":
            used = used._replace(among=tuple(map(path, used.among)))
        same = (used.place, used.kind) == (old.place, old.kind)
        return used._replace(name=path(used.name)) if same else used

    return moved


def rename_used(model: Model, moved: Callable[[Input], Input]) -> None:
    """Change the names that a model has for what it uses."""
    options = model.options
    for chosen in options.get("cell_types") or []:
        chosen["path"] = list(moved(Input("cells", "gate", tuple(chosen["path"]))).name)
    old = names_used(options)
    kinds = zip_longest(old, model.measures, fillvalue="")
    now = ["/".join(moved(_as_input(n, kind, model.data)).name) for n, kind in kinds]
    if options.get("axes"):
        options["axes"] = now
    for chosen, name in zip(options.get("channels") or [], now, strict=False):
        chosen["name"] = name
    for was, name in zip(old, now, strict=False):
        if options.get("order_name") == was:
            options["order_name"] = name
        if options.get("order_equation"):
            options["order_equation"] = options["order_equation"].replace(f"[{was}]", f"[{name}]")

    def parent(name: str) -> str:
        return moved(Input(model.data, "label", (name,))).name[0]

    for key in PARENTS:
        if isinstance(named := options.get(key), str) and named:
            options[key] = parent(named)
        elif isinstance(named, list):
            options[key] = [parent(name) for name in named]


def follow(
    models: Mapping[str, Model],
    samples: Iterable[Sample],
    changed: Iterable[Sample],
    old: Input,
    new: Input,
) -> list[str]:
    """Models go on using what was renamed in some samples, and use its new name if all agree.

    Returns a note about those that cannot use it yet.
    """
    moved, back, waiting = renaming(old, new), renaming(new, old), []
    for model in models.values():
        renamed = dict(model.renamed)
        for sample in changed:
            if was := model.trained_from.get(sample.id):
                now = {moved(used): content for used, content in was.items()}
                model.trained_from = model.trained_from | {sample.id: now}
            names = dict(renamed.get(sample.id, {}))
            for used in uses(model):
                here = names.get(used, used)
                if here != moved(here) and _has(sample, moved(here)):
                    names[used] = moved(here)
            renamed[sample.id] = {used: here for used, here in names.items() if used != here}
        model.renamed = {key: names for key, names in renamed.items() if names}
    _agree(samples, models)
    for model in models.values():
        for sample in changed:
            if any(back(here) != here for here in model.renamed.get(sample.id, {}).values()):
                waiting.append(model.name)
                break
    if not waiting:
        return []
    kind = "cell type" if old.kind == "gate" else "channel"
    return [
        f"{', '.join(waiting)} still uses the {kind} called {'/'.join(old.name)}, because not "
        "every sample has the new name for it"
    ]


def _agree(samples: Iterable[Sample], models: Mapping[str, Model]) -> None:
    """Use new names in models once every sample that has the old thing calls it the same."""
    samples = list(samples)
    if not any(model.renamed for model in models.values()):
        return
    before = {name: model.signature for name, model in models.items()}
    for model in models.values():
        for used in {used for names in model.renamed.values() for used in names}:
            here = {s.id: model.renamed.get(s.id, {}).get(used, used) for s in samples}
            found = {here[s.id] for s in samples if _has(s, here[s.id])}
            if len(found) != 1 or used in found:
                continue
            [new] = found
            rename_used(model, renaming(used, new))
            left = {
                key: {old: name for old, name in names.items() if old != used}
                for key, names in model.renamed.items()
            }
            model.renamed = {key: names for key, names in left.items() if names}
    # A new name does not make regions different from what others came from.
    same = [
        (model, parent)
        for model in models.values()
        for parent, was in model.came_from.items()
        if before.get(parent) == was
    ]
    for _ in models:
        for model, parent in same:
            model.came_from = model.came_from | {parent: models[parent].signature}


def _has(sample: Sample, used: Input) -> bool:
    if used.kind == "gate":
        return used.name in sample.gates
    if used.place == "cells":
        return used.name[0] in sample.channels
    table = sample.neighbourhoods.get(used.place)
    return table is not None and used.name[0] in table.own


# What regions in a table were found from


_fingerprints: dict[tuple[int, ...], tuple[Any, str]] = {}
"""Columns are replaced, never edited in place, so each needs to be read only once."""


def _fingerprint(kind: str, values: np.ndarray, *among: np.ndarray) -> str:
    columns = (values, *among)
    key = (*map(id, columns), ord(kind[0]))
    if (known := _fingerprints.get(key)) and all(
        ref() is column for ref, column in zip(known[0], columns, strict=True)
    ):
        return known[1]
    if among:
        values = values[np.any([member > 0 for member in among], axis=0)]
    if kind == "channel":  # There are many ways to write a blank or 0.
        same = np.where(np.isnan(values), np.nan, values) + 0.0
    else:
        same = values.astype(np.bool_ if kind == "gate" else np.int32)
    found = hashlib.blake2b(same.tobytes(), digest_size=16).hexdigest()

    def gone(_: object) -> None:
        _fingerprints.pop(key, None)

    _fingerprints[key] = [weakref.ref(column, gone) for column in columns], found
    return found


def content_of(sample: Sample, used: Input) -> str:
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
    if values is None or any(path not in sample.gates for path in used.among):
        return ""
    return _fingerprint(used.kind, values, *(sample.gates[path] for path in used.among))


def inputs_of(sample: Sample, model: Model) -> Inputs:
    """Everything that finding these regions in a sample uses, whether or not it is there."""
    data, renamed = model.data, model.renamed.get(sample.id, {})
    own = [renamed.get(each, each) for each in uses(model) if each.kind != "label"]
    if data == "cells":
        # Values for cells of other types make no difference, not even to how these are normalised.
        among = tuple(each.name for each in own if each.kind == "gate")
        own = [e._replace(among=among) if e.kind == "channel" else e for e in own]
    own += [Input(data, "label", (name,)) for name in parents(model)]
    if data != "cells":
        own += [Input("cells", "channel", (axis,)) for axis in AXES]
    if densities_of(model):
        own.append(SCALE)
    chosen = sample.neighbourhoods[data].centres if data in sample.neighbourhoods else {}
    return {each: content_of(sample, each) for each in own} | chosen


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
        sample.origins[model.name] = table.origins[model.name] | {
            itself: content_of(sample, itself)
        }
    if sample.id in model.trained_on and sample.id not in model.trained_from:
        of_cells = lasting(table.origins[model.name])
        model.trained_from = model.trained_from | {sample.id: of_cells}


def lasting(inputs: Inputs) -> Inputs:
    """What can still be compared after neighbourhoods are made again."""
    return {u: was for u, was in inputs.items() if u.place == "cells" and u.kind != "label"}


def set_regions(sample: Sample, model: Model, labels: np.ndarray) -> None:
    """Give a table its regions, and the cells the regions of the neighbourhoods they are in."""
    table = sample.table(model.data)
    table.labels[model.name] = labels
    if isinstance(table, Neighbourhoods):
        sample.labels[model.name] = labels_for_cells(sample, table, labels)
    record(sample, model)


def rename_inputs(sample: Sample, moved: Callable[[Input], Input]) -> None:
    def follow(inputs: Inputs) -> Inputs:
        return {moved(used): content for used, content in inputs.items()}

    for table in _tables(sample).values():
        table.origins = {name: follow(inputs) for name, inputs in table.origins.items()}
        if isinstance(table, Neighbourhoods):
            table.centres = follow(table.centres)


def before_rows_change(sample: Sample) -> dict[str, Inputs]:
    """What regions of cells no longer match. The rest are blank. Give this to ``carry_over``."""
    return {
        name: {used: "" if content_of(sample, used) == was else was for used, was in inputs.items()}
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
                if was or (used not in found and (was := content_of(sample, used))):
                    found[used] = was
        if any(name in held for held in before):
            sample.origins[name] = found


def settle(
    before: Mapping[int, Sample], after: Mapping[int, Sample], models: Mapping[str, Model]
) -> None:
    """Record regions that an extension put in a table itself, and forget those that are gone.

    Cells may have been added to samples or left out of them. What matched models still does.
    """
    for key, sample in after.items():
        was = _tables(before[key]) if key in before else {}
        if key in before and len(before[key]) != len(sample):
            for trained in models.values():
                inputs = {
                    used: content_of(sample, used) if content_of(before[key], used) == old else old
                    for used, old in trained.trained_from.get(sample.id, {}).items()
                }
                if inputs:
                    trained.trained_from = trained.trained_from | {sample.id: inputs}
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
                    if not model.measures:
                        model.measures, model.runs, model.mode = measured_in(
                            sample, data, model.options
                        )
                    record(sample, model)


# Whether it is still the same


def remember(model: Model, samples: Iterable[Sample], models: Mapping[str, Model]) -> None:
    """Record the scales and models that a new model is being found from."""
    model.trained_on = {sample.id: sample.microns for sample in samples}
    model.trained_from = {}
    model.came_from = {p: models[p].signature for p in parents(model) if p in models}


def mark_outdated(samples: Iterable[Sample], models: Mapping[str, Model]) -> list[str]:
    """Mark models that no longer match what they came from. Returns a warning about each.

    Only finding or drawing regions again makes them current, by replacing the model.
    """
    samples = list(samples)
    _agree(samples, models)
    notes = []
    for sample in samples:
        for scan, scanned in sample.neighbourhoods.items():
            changed = [u for u, was in scanned.centres.items() if content_of(sample, u) != was]
            if changed and not scanned.outdated:
                name = "/".join(changed[0].name)
                scanned.outdated = f"{name}, which chose their centres, has changed"
                notes.append(sample.scan_note(scan))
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
    return [*notes, *(model.warning for model in current if model.outdated)]


def _change(samples: list[Sample], models: Mapping[str, Model], model: Model) -> str:
    for name in within(model):
        if name not in models:
            return f"{name}, which it is within, is missing"
    divided = False
    for sample in samples:
        found_from = [model.trained_from.get(sample.id, {})]
        table = _tables(sample).get(model.data)
        if table is not None and model.name in table.labels:
            divided = True
            found_from.append(table.origins.get(model.name, {}))
        for used, was in [each for inputs in found_from for each in inputs.items()]:
            if used.kind == "label" and used.name[0] not in models:
                continue  # Regions made from others are complete without them.
            if (now := content_of(sample, used)) != was:
                return _what_changed(sample, used, bool(now))
    # Without any regions to compare, go by how the others would be found.
    for name, signature in model.came_from.items():
        if divided or name == model.name or name not in models:
            continue
        if models[name].signature != signature:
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
