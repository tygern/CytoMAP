"""What regions were found from, and whether that is still the same.

Each table remembers which version of the regions it holds. Each model remembers the samples and
regions that it was found from. Comparing them shows what is out of date, whatever caused it.
"""

import hashlib
from collections.abc import Iterable, Mapping

import numpy as np

from cytomap.core.model import Model
from cytomap.core.neighbourhoods import labels_for_cells
from cytomap.core.prepare import Normalisation
from cytomap.core.sample import DataType, Neighbourhoods, Origin, Sample, Table

WITHIN = ("within", "within_model")
PARENTS = (*WITHIN, "made_from")
"""Settings of a model that name others."""


def parents(model: Model, keys: Iterable[str] = PARENTS) -> list[str]:
    """The names of the regions that these came from."""
    found = [model.options.get(key) or [] for key in keys]
    names = [n for used in found for n in ([used] if isinstance(used, str) else used)]
    return [name for name in dict.fromkeys(names) if name != model.name]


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


def version_of(labels: np.ndarray) -> str:
    """Differs for different regions. It is kept when cells are later added or left out."""
    return hashlib.blake2b(np.asarray(labels, np.int32).tobytes(), digest_size=16).hexdigest()


def remember(model: Model, samples: Iterable[Sample], models: Mapping[str, Model]) -> None:
    """Record what a new model is being found from."""
    model.trained_on = {sample.id: sample.microns for sample in samples}
    model.came_from = {p: models[p].signature for p in parents(model) if p in models}


def set_regions(sample: Sample, model: Model, labels: np.ndarray) -> None:
    """Give a table its regions, and the cells the regions of the neighbourhoods they are in."""
    table = sample.table(model.data)
    set_labels(sample, table, model, labels)
    if isinstance(table, Neighbourhoods):
        set_labels(sample, sample, model, labels_for_cells(sample, table, labels))


def set_labels(sample: Sample, table: Table, model: Model, labels: np.ndarray) -> None:
    table.labels[model.name] = labels
    used = {}
    for name in parents(model):
        if name in table.labels:
            origin = table.origins.get(name)
            used[name] = origin.version if origin else version_of(table.labels[name])
    table.origins[model.name] = Origin(version_of(labels), used, sample.microns)


def settle(before: Mapping[int, Sample], after: Mapping[int, Sample]) -> None:
    """Notice regions that an extension put in a table itself."""
    for key, sample in after.items():
        old = before.get(key)
        for data, table in _tables(sample):
            was = dict(_tables(old)).get(data) if old else None
            for name, labels in table.labels.items():
                origin = table.origins.get(name)
                known = was.labels.get(name) if was else None
                same = origin is not None and (
                    known is None
                    or was is None
                    or origin is not was.origins.get(name)
                    or len(known) != len(labels)
                    or known is labels
                    or np.array_equal(known, labels)
                )
                if not same:
                    table.origins[name] = Origin(version_of(labels), {}, sample.microns)
            table.origins = {n: o for n, o in table.origins.items() if n in table.labels}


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
    for name in parents(model, WITHIN):
        if name not in models:
            return f"{name}, which it is within, is missing"
    for name, signature in model.came_from.items():
        if name in models and models[name].signature != signature:
            return f"{name}, which it came from, has changed"
    scaled = bool(densities_of(model))
    for sample in samples:
        if scaled and model.trained_on.get(sample.id, sample.microns) != sample.microns:
            return _calibrated(sample)
        table = sample if model.data == "cells" else sample.neighbourhoods.get(model.data)
        origin = table.origins.get(model.name) if table else None
        if table is None or origin is None or model.name not in table.labels:
            continue
        if scaled and origin.microns != sample.microns:
            return _calibrated(sample)
        for name, version in origin.parents.items():
            if name not in models:  # Regions made from others are complete without them.
                continue
            if name not in table.labels:
                return f"{sample.name} no longer has {name}, which it came from"
            now = table.origins.get(name)
            if (now.version if now else version_of(table.labels[name])) != version:
                return f"{name}, which it came from, has changed in {sample.name}"
    return ""


def _calibrated(sample: Sample) -> str:
    return f"it uses densities, and {sample.name} was calibrated after it was found"


def _tables(sample: Sample) -> list[tuple[DataType, Table]]:
    return [("cells", sample), *sample.neighbourhoods.items()]
