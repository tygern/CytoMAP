"""The samples currently open, and where they were last saved."""

import copy
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import RLock
from typing import Any

from cytomap.core.model import Model
from cytomap.core.sample import Drawing, Neighbourhoods, Sample, Table
from cytomap.io import workspace


class Project:
    def __init__(self, samples: Iterable[Sample] = ()) -> None:
        self.lock = RLock()
        self.samples: dict[int, Sample] = {}
        self.models: dict[str, Model] = {}
        self.drawings: dict[str, Drawing] = {}
        self.path: Path | None = None
        self.unsaved = False
        self.revision = 0
        self._next_id = 0
        self.add(samples)

    def add(self, samples: Iterable[Sample]) -> None:
        with self.lock:
            for sample in samples:
                sample.name = _free_name(sample.name, {s.name for s in self.samples.values()})
                self.samples[self._next_id] = sample
                self._next_id += 1
                self.changed()

    def remove(self, sample_id: int) -> None:
        with self.lock:
            if self.samples.pop(sample_id, None) is not None:
                self.changed()

    def changed(self) -> None:
        self.unsaved = True
        self.revision += 1

    @contextmanager
    def all_or_nothing(self) -> Iterator[None]:
        """Put everything back as it was if the work inside fails or is stopped.

        Columns must be replaced, not edited in place. Copying the lists of them is instant.
        """
        order, models, drawings = dict(self.samples), dict(self.models), dict(self.drawings)
        model_options = {name: copy.deepcopy(m.options) for name, m in models.items()}
        before = {key: copy_columns(sample) for key, sample in order.items()}
        try:
            yield
            for sample in self.samples.values():
                check_lengths(sample)
        except BaseException:
            with self.lock:
                for key, sample in order.items():
                    vars(sample).update(vars(before[key]))
                for name, options in model_options.items():
                    models[name].options = options
                self.samples, self.models, self.drawings = order, models, drawings
            raise

    def save(self, path: Path) -> None:
        with self.lock:
            workspace.save(path, list(self.samples.values()), self.models, self.drawings)
            self.path = path
            self.unsaved = False

    def open(self, path: Path) -> None:
        contents = workspace.load(path)
        with self.lock:
            self.samples.clear()
            self.add(contents.samples)
            self.models = contents.models
            self.drawings = contents.drawings
            self.path = path
            self.changed()
            self.unsaved = False

    def combine(self, path: Path) -> list[str]:
        """Add everything in another workspace, renaming whatever would clash. Returns notes."""
        contents = workspace.load(path)
        notes = []
        with self.lock:
            for model in contents.models.values():
                old, model.name = model.name, _free_name(model.name, self.models)
                if model.name != old:
                    notes.append(f"{old} was added as {model.name}")
                    for sample in contents.samples:
                        for table in (sample, *sample.neighbourhoods.values()):
                            table.labels = {
                                model.name if k == old else k: v for k, v in table.labels.items()
                            }
                self.models[model.name] = model
            for name, drawing in contents.drawings.items():
                self.drawings[_free_name(name, self.drawings)] = drawing
            self.add(contents.samples)
        return notes

    def import_models(self, path: str) -> list[str]:
        """Add the regions saved in another workspace, ready to use on these samples."""
        added = []
        for model in workspace.load(Path(path)).models.values():
            model.name = _free_name(model.name, self.models)
            self.models[model.name] = model
            added.append(model.name)
        if added:
            self.changed()
        return added


def copy_columns(sample: Sample) -> Sample:
    """The same columns in new dictionaries, so that changing one does not change the other."""

    def own[T: Table](table: T) -> T:
        extra = (
            {"measured": dict(table.measured), "own": set(table.own)}
            if isinstance(table, Neighbourhoods)
            else {}
        )
        return replace(
            table,
            channels=dict(table.channels),
            gates=dict(table.gates),
            labels=dict(table.labels),
            **extra,
        )

    copied = own(sample)
    copied.shapes, copied.surfaces = dict(sample.shapes), dict(sample.surfaces)
    copied.neighbourhoods = {scan: own(table) for scan, table in sample.neighbourhoods.items()}
    return copied


def altered(before: dict[int, Sample], after: dict[int, Sample]) -> bool:
    """Whether any cell data were replaced. Neighbourhood counts are only a cache."""
    if list(before) != list(after):
        return True
    for key, old in before.items():
        new = after[key]
        pairs: list[tuple[dict[Any, Any], dict[Any, Any]]]
        pairs = [(old.channels, new.channels), (old.gates, new.gates), (old.labels, new.labels)]
        if any(list(a) != list(b) or any(a[k] is not b[k] for k in a) for a, b in pairs):
            return True
    return False


def check_lengths(sample: Sample) -> None:
    for table in (sample, *sample.neighbourhoods.values()):
        for kind in (table.channels, table.gates, table.labels):
            for name, values in kind.items():
                if len(values) != len(table):
                    label = "/".join(name) if isinstance(name, tuple) else name
                    raise ValueError(
                        f"{label} has {len(values):,} values, "
                        f"but {sample.name} needs {len(table):,}"
                    )


def _free_name(name: str, taken: Iterable[str]) -> str:
    taken = set(taken)
    candidate, number = name, 2
    while candidate in taken:
        candidate, number = f"{name} ({number})", number + 1
    return candidate
