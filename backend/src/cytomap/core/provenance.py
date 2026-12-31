"""What regions were found from, and whether that is still the same.

An ``Input`` names one column, such as a channel. ``content_of`` gives a fingerprint of what it
holds. These are kept in two places:

- ``Table.origins`` has the inputs of all the regions in a table.
- ``Model.trained_from`` has those of the samples that a model was found from. It lasts even when
  their regions are gone, such as when neighbourhoods are made again.

``mark_outdated`` compares both with what is there now, after every change, whatever caused it. A
model also goes out of date with those that it came from. When cells are added or left out,
``carry_over`` and ``settle`` bring the fingerprints of what still matched up to date.

Something has the same name in every sample, or it is not the same thing. ``rename_in_models`` says
what happens to models when a name changes.
"""

import hashlib
import re
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import combinations, zip_longest
from typing import Any

import numpy as np

from cytomap.core.model import Model
from cytomap.core.neighbourhoods import labels_for_cells
from cytomap.core.prepare import IntensityNormalisation, Normalisation
from cytomap.core.sample import (
    AXES,
    CELL_COUNT,
    DataType,
    GatePath,
    Input,
    Inputs,
    Neighbourhoods,
    Sample,
    Table,
)

WITHIN = ("within", "within_model")
"""Settings of a model that name the regions it was found inside."""

SCALE = Input("cells", "scale", ("",))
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

type Renaming = Callable[[Input], Input]


# What a model uses


def names_used(settings: Mapping[str, Any]) -> list[str]:
    """The channels that were compared, or the axes that were drawn on."""
    return list(settings.get("axes") or [c["name"] for c in settings.get("channels") or []])


def uses(model: Model) -> list[Input]:
    """The cell types, channels and axes of a model."""

    def used(name: str, measure: str) -> Input:
        if measure == "gate":
            return Input("cells", "gate", tuple(name.split("/")))
        if measure == "label":
            return Input(model.data, "label", (name,))
        return Input(model.data if measure == "own" else "cells", "channel", (name,))

    names = zip_longest(names_used(model.options), model.measures, fillvalue="")
    types = [tuple(chosen["path"]) for chosen in model.options.get("cell_types") or []]
    return [*(Input("cells", "gate", path) for path in types), *(used(*each) for each in names)]


def within(model: Model) -> list[str]:
    """Regions that these could not be found without."""
    named = [model.options[key] for key in WITHIN if model.options.get(key)]
    named += [used.name[0] for used in uses(model) if used.kind == "label"]
    return [name for name in dict.fromkeys(named) if name != model.name]


def parents(model: Model) -> list[str]:
    """The names of the regions that these came from."""
    names = [*within(model), *(model.options.get("made_from") or [])]
    return [name for name in dict.fromkeys(names) if name != model.name]


def _densities(data: DataType, settings: Mapping[str, Any]) -> set[str]:
    if data == "cells":
        return set()
    used = {
        settings.get(how)
        for of, how in (("cell_types", "counts"), ("channels", "intensities"))
        if settings.get(of)
    }
    return {str(how) for how in used} & {Normalisation.DENSITY, Normalisation.CORRECTED_DENSITY}


# What the same name means in different samples


type Measured = tuple[list[str], list[str], str]
"""The ``measures``, ``runs`` and ``mode`` of a model."""


def measured_in(sample: Sample, data: DataType, settings: Mapping[str, Any]) -> Measured:
    """What each channel or axis means in a sample. Two things can have the same name."""
    table = sample.table(data, stale=True)

    def measure(name: str) -> str:
        if name in table.labels:
            return "label"
        if isinstance(table, Neighbourhoods) and (name in (*AXES, CELL_COUNT) or name in table.own):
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
        (table if kind == "own" else sample).runs.get(name, "")
        if kind not in ("label", "gate")
        else ""
        for name, kind in zip(names_used(settings), measures, strict=True)
    ]
    mode = ""
    if isinstance(table, Neighbourhoods):
        inside = Normalisation.CORRECTED_DENSITY in _densities(data, settings)
        mode = table.mode if inside else ""
    return measures, runs, mode


def measured_alike(
    samples: Sequence[Sample], data: DataType, settings: Mapping[str, Any]
) -> Measured:
    """What each channel or axis means, which must be the same in all of the samples."""
    measured = [measured_in(sample, data, settings) for sample in samples]
    # Each with every other, since any of them may lack something that others have.
    for (first, was), (sample, _) in combinations(zip(samples, measured, strict=True), 2):
        check_measured(f"{first.name} has", was, sample, data, settings)
    return measured[0]


def check_measured(
    first: str, was: Measured, sample: Sample, data: DataType, settings: Mapping[str, Any]
) -> None:
    """Refuse a sample where the same names or densities mean something else than they did."""
    now = measured_in(sample, data, settings)
    for name, kind, run, kind_now, run_now in zip(
        names_used(settings), was[0], was[1], now[0], now[1], strict=True
    ):
        if not kind or not kind_now:
            continue  # Something that is missing is noticed when it is needed.
        if kind != kind_now:
            raise ValueError(
                f"{first} {_WORDS[kind].format(name)}, but {sample.name} has "
                f"{_WORDS[kind_now].format(name)}. Make {name} the same way there, or give one of "
                "them another name and find the regions again"
            )
        if run != run_now:
            raise ValueError(
                f"{first} {name} from another run than {sample.name} has, and the numbers of "
                "separate runs do not mean the same. Make it again for all of the samples "
                "together, along with anything found from it, or use one sample at a time"
            )
    if was[2] and now[2] != was[2]:
        raise ValueError(
            f"{first} densities in “{was[2]}” neighbourhoods, but {sample.name} has “{now[2]}” "
            "ones, which measure the space inside the tissue differently. Make its "
            f"neighbourhoods again with “{was[2]}”, or find the regions again"
        )


# New names


def renaming(old: Input, new: Input) -> Renaming:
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


def rename_inputs(sample: Sample, moved: Renaming) -> None:
    for table in _tables(sample).values():
        table.origins = {name: _moved(inputs, moved) for name, inputs in table.origins.items()}
        if isinstance(table, Neighbourhoods):
            table.centres = _moved(table.centres, moved)


def rename_in_models(
    models: Mapping[str, Model],
    samples: Iterable[Sample],
    chosen: Iterable[Sample],
    old: Input,
    new: Input,
) -> list[str]:
    """Call this before something gets a new name in the chosen samples.

    Models use the new name too if nothing goes on having the old one, and nothing had the new one
    before. Otherwise those that use the old name go out of date. Returns the names of those.
    """
    samples, ids = list(samples), {sample.id for sample in chosen}
    having = [sample for sample in samples if _has(sample, old)]
    where = [sample.name for sample in having if sample.id in ids]
    if not where:
        return []
    moved = renaming(old, new)
    if len(where) == len(having) and not any(_has(sample, new) for sample in samples):
        # A new name does not make regions different from what others came from.
        same = [
            (model, name)
            for model in models.values()
            for name, signature in model.came_from.items()
            if name in models and models[name].signature == signature
        ]
        for model in models.values():
            rename_in_model(model, moved)
        for _ in models:  # A signature depends on those of the models that it came from.
            for model, name in same:
                model.came_from = model.came_from | {name: models[name].signature}
        return []
    outdated = []
    for model in models.values():
        # Others may have been found from neighbourhoods centred on it, whatever it is called.
        model.trained_from = {
            key: _moved(held, moved) if key in ids else held
            for key, held in model.trained_from.items()
        }
        used = next((each for each in uses(model) if moved(each) != each), None)
        if used and not model.outdated:
            before, after = ("/".join(each.name) for each in (used, moved(used)))
            model.outdated = f"it uses {before}, which was renamed {after} in {', '.join(where)}"
            outdated.append(model.name)
    return outdated


def _has(sample: Sample, used: Input) -> bool:
    if used.kind == "gate":  # Or anything inside it.
        return any(path[: len(used.name)] == used.name for path in sample.gates)
    if used.place == "cells":
        return used.name[0] in sample.channels
    table = sample.neighbourhoods.get(used.place)
    return table is not None and used.name[0] in table.own


def rename_in_model(model: Model, moved: Renaming) -> None:
    """Change a name wherever a model uses it, all at once."""

    def region(name: str) -> str:
        return moved(Input(model.data, "label", (name,))).name[0]

    options, old = model.options, uses(model)
    new = list(map(moved, old))
    became = {"/".join(a.name): "/".join(b.name) for a, b in zip(old, new, strict=True)}
    types = options.get("cell_types") or []
    for chosen, used in zip(types, new, strict=False):
        chosen["path"] = list(used.name)
    names = ["/".join(used.name) for used in new[len(types) :]]
    if options.get("axes"):
        options["axes"] = names
    for chosen, name in zip(options.get("channels") or [], names, strict=False):
        chosen["name"] = name
    if options.get("order_name"):
        options["order_name"] = became.get(options["order_name"], options["order_name"])
    if options.get("order_equation"):
        options["order_equation"] = re.sub(
            r"\[([^\]]*)\]",
            lambda found: f"[{became.get(found[1], found[1])}]",
            options["order_equation"],
        )
    for key in WITHIN:
        if options.get(key):
            options[key] = region(options[key])
    if options.get("made_from"):
        options["made_from"] = list(map(region, options["made_from"]))
    model.came_from = {region(name): signature for name, signature in model.came_from.items()}
    model.trained_from = {key: _moved(held, moved) for key, held in model.trained_from.items()}


def _moved(inputs: Inputs, moved: Renaming) -> Inputs:
    return {moved(used): content for used, content in inputs.items()}


# What regions in a table were found from


_fingerprints: dict[tuple[object, ...], tuple[Any, str]] = {}
"""Columns are replaced, never edited in place, so each needs to be read only once."""


def _fingerprint(kind: str, *columns: np.ndarray) -> str:
    """Of the first column, for the rows where any others are not 0. For centres, of those rows."""
    key = (kind, *map(id, columns))
    if (known := _fingerprints.get(key)) and all(
        ref() is column for ref, column in zip(known[0], columns, strict=True)
    ):
        return known[1]
    values, *among = columns
    if kind == "centres":
        values, among = np.any([member > 0 for member in columns], axis=0), []
    if among:
        values = values[np.any([member > 0 for member in among], axis=0)]
    if kind == "channel":  # There are many ways to write a blank or 0.
        same = np.where(np.isnan(values), np.nan, values) + 0.0
    else:
        same = values.astype(np.int32 if kind == "label" else np.bool_)
    found = hashlib.blake2b(same.tobytes(), digest_size=16).hexdigest()

    def gone(_: object) -> None:
        _fingerprints.pop(key, None)

    _fingerprints[key] = [weakref.ref(column, gone) for column in columns], found
    return found


def content_of(sample: Sample, used: Input) -> str:
    """A fingerprint of what a sample holds now, or blank if it has no such thing."""
    if used == SCALE:
        return repr(float(sample.microns))
    table = _tables(sample).get(used.place)
    if table is None or any(path not in sample.gates for path in used.among):
        return ""
    among = [sample.gates[path] for path in used.among]
    if used.kind == "centres":
        return _fingerprint(used.kind, *among)
    if used.kind == "gate":
        values = table.gates.get(used.name)
    elif used.kind == "label":
        values = table.labels.get(used.name[0])
    elif isinstance(table, Neighbourhoods) and used.name[0] == CELL_COUNT:
        values = table.counts
    else:
        values = table.channels.get(used.name[0])
    return "" if values is None else _fingerprint(used.kind, values, *among)


def centred_on(sample: Sample, gates: Sequence[GatePath]) -> Inputs:
    """The cells that neighbourhoods are put around, whichever of the types each belongs to."""
    chosen = Input("cells", "centres", ("",), tuple(gates))
    return {chosen: content_of(sample, chosen)} if gates else {}


def _inputs_of(sample: Sample, model: Model) -> Inputs:
    """Everything that finding these regions in a sample uses."""
    data = model.data
    own = [each for each in uses(model) if each.kind != "label"]
    if data == "cells":
        # Values for cells of other types make no difference, not even to how these are normalised.
        among = tuple(each.name for each in own if each.kind == "gate")
        own = [e._replace(among=among) if e.kind == "channel" else e for e in own]
    else:
        own += [Input("cells", "channel", (axis,)) for axis in AXES]
    own += [Input(data, "label", (name,)) for name in parents(model)]
    if _densities(data, model.options):
        own.append(SCALE)
    chosen = sample.neighbourhoods[data].centres if data != "cells" else {}
    return {each: content for each in own if (content := content_of(sample, each))} | chosen


def _lasting(inputs: Inputs) -> Inputs:
    """What still matters after neighbourhoods are made again, perhaps of another size."""

    def lasts(used: Input) -> bool:
        of_scan = used.place != "cells" and used.name[0] in (*AXES, CELL_COUNT)
        return used.kind != "label" and not of_scan

    return {used: was for used, was in inputs.items() if lasts(used)}


def remember(model: Model, samples: Iterable[Sample], models: Mapping[str, Model]) -> None:
    """Record the samples and models that a new model is being found from."""
    model.trained_from = {sample.id: {} for sample in samples}  # Filled in by ``record``.
    model.came_from = {p: models[p].signature for p in parents(model) if p in models}


def record(sample: Sample, model: Model, also: Inputs | None = None) -> None:
    """Remember what the regions in a sample are being found from, and all that those came from."""
    table = _tables(sample).get(model.data)
    if table is None or model.name not in table.labels:
        return
    inputs = _inputs_of(sample, model)
    for parent in parents(model):
        inputs |= table.origins.get(parent, {})
    table.origins[model.name] = inputs | (also or {})
    if table is not sample and model.name in sample.labels:
        itself = Input(model.data, "label", (model.name,))
        sample.origins[model.name] = table.origins[model.name] | {
            itself: content_of(sample, itself)
        }
    if model.trained_from.get(sample.id) == {}:
        held = _lasting(table.origins[model.name])
        model.trained_from = model.trained_from | {sample.id: held}


def set_regions(sample: Sample, model: Model, labels: np.ndarray) -> None:
    """Give a table its regions, and the cells the regions of the neighbourhoods they are in."""
    table = sample.table(model.data)
    table.labels[model.name] = labels
    if isinstance(table, Neighbourhoods):
        sample.labels[model.name] = labels_for_cells(sample, table, labels)
    record(sample, model)


# When the rows of samples change


def carry_over(sample: Sample, *before: Sample) -> None:
    """After adding, leaving out or joining rows, regions match just what they did before."""
    sample.origins = {}
    for name in sample.labels:
        found: Inputs = {}
        for old in before:
            for used, was in old.origins.get(name, {}).items():
                if content_of(old, used) != was:
                    found[used] = was
                elif now := content_of(sample, used):  # What was left out can never change.
                    found.setdefault(used, now)
        if any(name in old.origins for old in before):
            sample.origins[name] = found


def settle(before: Iterable[Sample], after: Iterable[Sample], models: Mapping[str, Model]) -> None:
    """Models follow samples whose cells were added to or left out.

    Also record regions that an extension put in a table itself, and forget those that are gone.
    """
    known = {sample.id: sample for sample in before}
    for sample in after:
        old = known.get(sample.id)
        if old is not None and len(old) != len(sample):
            for model in models.values():
                if held := model.trained_from.get(sample.id):
                    matching = {
                        u: content_of(sample, u) for u in held if content_of(old, u) == held[u]
                    }
                    now = held | {used: content for used, content in matching.items() if content}
                    model.trained_from = model.trained_from | {sample.id: now}
        for data, table in _tables(sample).items():
            table.origins = {n: o for n, o in table.origins.items() if n in table.labels}
            _record_new(sample, table, _tables(old).get(data) if old else None, data, models)


def _record_new(
    sample: Sample, table: Table, old: Table | None, data: DataType, models: Mapping[str, Model]
) -> None:
    for name, labels in table.labels.items():
        model = models.get(name)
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
                model.measures, model.runs, model.mode = measured_in(sample, data, model.options)
            record(sample, model)


# Whether it is still the same


def mark_outdated(samples: Iterable[Sample], models: Mapping[str, Model]) -> list[str]:
    """Mark models that no longer match what they came from. Returns a warning about each.

    Only finding or drawing regions again makes them current, by replacing the model.
    """
    samples, notes = list(samples), []
    for sample in samples:
        for scan, scanned in sample.neighbourhoods.items():
            changed = any(content_of(sample, u) != was for u, was in scanned.centres.items())
            if changed and not scanned.outdated:
                [chosen] = scanned.centres
                names = ", ".join(map("/".join, chosen.among))
                scanned.outdated = f"the cells that were at their centres ({names}) have changed"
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
    for name, signature in model.came_from.items():
        if name in models and models[name].signature != signature:
            return f"{name}, which it came from, has changed"
    for sample in samples:
        for used, was in model.trained_from.get(sample.id, {}).items():
            now = content_of(sample, used)
            # Neighbourhoods that were made again may not have all of their channels yet.
            if now != was and (now or used.place == "cells"):
                return _what_changed(sample, used, bool(now))
        table = _tables(sample).get(model.data)
        if table is None or model.name not in table.labels:
            continue
        for used, was in table.origins.get(model.name, {}).items():
            if used.kind == "label" and used.name[0] not in models:
                continue  # Regions made from others are complete without them.
            if (now := content_of(sample, used)) != was:
                return _what_changed(sample, used, bool(now))
    return ""


def _what_changed(sample: Sample, used: Input, there: bool) -> str:
    if used == SCALE:
        return f"it uses densities, and {sample.name} was calibrated after it was found"
    name = "/".join(used.name)
    if used.kind == "centres":
        return f"the cells at the centres of its neighbourhoods have changed in {sample.name}"
    if there:
        return f"{name}, which it came from, has changed in {sample.name}"
    return f"{sample.name} no longer has {name}, which it came from"


def _tables(sample: Sample) -> dict[DataType, Table]:
    tables: dict[DataType, Table] = {"cells": sample}
    for scan, table in sample.neighbourhoods.items():
        tables[scan] = table
    return tables
