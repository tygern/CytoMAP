"""The samples currently open, and where they were last saved."""

import copy
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

import numpy as np

from cytomap.core.model import Model
from cytomap.core.provenance import (
    mark_outdated,
    parents,
    rename_inputs,
    rename_used,
    settle,
    within,
)
from cytomap.core.sample import AXES, Drawing, Input, Neighbourhoods, Sample, Table
from cytomap.io import workspace

ABSENT = " (not in the file)"


class Conflict(Exception):
    """Going ahead would lose something that the person has not seen."""

    def __init__(self, message: str, can_replace: bool = False, stale: bool = False) -> None:
        super().__init__(message)
        self.stale = stale
        """Whether the page shows something older, so it should load the project again."""
        self.can_replace = can_replace
        """Whether to go ahead if they ask for the file to be replaced."""


@dataclass(frozen=True)
class Note:
    """Something to know about the files that the samples came from. Two can say the same."""

    text: str
    id: str = field(default_factory=lambda: uuid4().hex)


def call_it(name: str, before: str, note: str) -> str:
    """A note about a sample, which starts with the name that it had, using its name now."""
    if name == before:
        return note
    rest = note.removeprefix(before)
    return name + rest if rest.startswith((": ", " is ")) else f"{name}: {note}"


@dataclass
class Draft:
    """A copy to work on, which nobody else sees until it is committed."""

    samples: dict[int, Sample]
    models: dict[str, Model]
    drawings: dict[str, Drawing]
    added: list[Sample] = field(default_factory=list)


class Project:
    def __init__(self, samples: Iterable[Sample] = ()) -> None:
        self.lock = RLock()
        self.samples: dict[int, Sample] = {}
        self.models: dict[str, Model] = {}
        self.drawings: dict[str, Drawing] = {}
        self.path: Path | None = None
        self.unsaved = False
        self.revision = 0
        self.instance = uuid4().hex
        """Changes when another workspace is opened, but not when one is added to this."""
        self.notes: list[Note] = []
        """Kept until somebody dismisses them."""
        self._on_disk: object = None
        """What the file held when it was last opened or saved here."""
        self._views: dict[int, tuple[int, Sample]] = {}
        self._next_id = 0
        self.add(samples)

    def add(self, samples: Iterable[Sample]) -> None:
        with self.lock:
            for sample in samples:
                sample.name = _free_name(sample.name, {s.name for s in self.samples.values()})
                self.samples[self._next_id] = sample
                self._next_id += 1
                self.changed()

    def keep(self, notes: Iterable[str]) -> None:
        """Go on showing these until somebody dismisses them."""
        with self.lock:
            self.notes = [*self.notes, *map(Note, notes)]

    def remove(self, sample_id: int) -> None:
        with self.lock:
            if self.samples.pop(sample_id, None) is not None:
                self.changed()

    def must_be_at(self, seen: int | None) -> None:
        """Refuse a change by someone who was looking at an earlier revision. Hold the lock."""
        if seen is not None and seen != self.revision:
            raise Conflict(
                "The samples have changed since this was shown, so nothing was changed. "
                "Look at them again, then choose again",
                stale=True,
            )

    def changed(self) -> None:
        self.unsaved = True
        self.revision += 1

    @contextmanager
    def all_or_nothing(self) -> Iterator[None]:
        """Put everything back as it was if the work inside fails or is stopped.

        Columns must be replaced, not edited in place. Copying the lists of them is instant.
        """
        order, models, drawings = dict(self.samples), dict(self.models), dict(self.drawings)
        unchanged = {name: _copy_model(model) for name, model in models.items()}
        before = {key: copy_columns(sample) for key, sample in order.items()}
        try:
            yield
            for sample in self.samples.values():
                check_lengths(sample)
        except BaseException:
            with self.lock:
                for key, sample in order.items():
                    vars(sample).update(vars(before[key]))
                for name, model in models.items():
                    vars(model).update(vars(unchanged[name]))
                self.samples, self.models, self.drawings = order, models, drawings
            raise

    def draft(self) -> Draft:
        """Columns must be replaced, not edited in place. Copying the lists of them is instant."""
        with self.lock:
            return Draft(
                {key: copy_columns(sample) for key, sample in self.samples.items()},
                {name: _copy_model(model) for name, model in self.models.items()},
                dict(self.drawings),
            )

    def commit(self, draft: Draft, changed: bool) -> None:
        """Make a checked draft current. Samples stay the same objects, with new contents."""
        with self.lock:
            changed = changed or altered(self.samples, draft.samples)
            settle(self.samples, draft.samples, draft.models)
            settle({}, dict(enumerate(draft.added)), draft.models)
            mark_outdated([*draft.samples.values(), *draft.added], draft.models)
            samples = {}
            for key, sample in draft.samples.items():
                samples[key] = self.samples.get(key, sample)
                if samples[key] is not sample:
                    vars(samples[key]).update(vars(sample))
            self.samples, self.models, self.drawings = samples, draft.models, draft.drawings
            if changed or draft.added:
                self.changed()
            self.add(draft.added)

    def view(self, sample_id: int) -> Sample | None:
        """A copy for drawing, so that a change made meanwhile is seen as a whole or not at all."""
        with self.lock:
            for key in self._views.keys() - self.samples.keys():
                del self._views[key]
            if (sample := self.samples.get(sample_id)) is None:
                return None
            revision, view = self._views.get(sample_id, (-1, sample))
            if view is not sample:
                _keep_counts(view, sample)
            if revision != self.revision:
                view = copy_columns(sample)
                self._views[sample_id] = self.revision, view
            return view

    def save(self, path: Path, overwrite: bool = False, seen: int | None = None) -> None:
        """``seen`` is the revision that the person was looking at when they asked to save."""

        def check() -> None:
            if overwrite or not path.exists():
                return
            if self.path is None or not (path == self.path or _same_file(path, self.path)):
                raise Conflict(f"{path.name} already exists", can_replace=True)
            if workspace.fingerprint(path) != self._on_disk:
                raise Conflict(
                    f"{path.name} was changed by another program or another copy of CytoMAP "
                    "since it was opened here",
                    can_replace=True,
                )

        with self.lock:
            self.must_be_at(seen)
            check()
            contents = list(self.samples.values()), self.models, self.drawings
            workspace.save(path, *contents, before_replacing=check)
            self.path, self._on_disk = path, workspace.fingerprint(path)
            self.unsaved = False

    def open(
        self, path: Path, check: Callable[["Project"], object] = lambda new: None
    ) -> list[str]:
        """``check`` may refuse the new contents before they take the place of the old ones.

        Returns notes about results that were brought up to date.
        """
        on_disk = workspace.fingerprint(path)
        contents = workspace.load(path)
        new = _checked(contents, check, path)
        with self.lock:
            first = self._next_id
            self.samples = {first + key: sample for key, sample in new.samples.items()}
            self._next_id += len(new.samples)
            self.models, self.drawings = contents.models, contents.drawings
            self.path, self._on_disk = path, on_disk
            self.changed()
            self.instance = uuid4().hex
            self.unsaved = False
        stale = [m.warning for m in contents.models.values() if m.outdated and contents.older]
        notes = _update_notes(path, [*contents.notes, *stale]) + _sample_warnings(contents)
        self.notes = [Note(text) for text in notes]
        return notes

    def combine(
        self, path: Path, check: Callable[["Project"], object] = lambda new: None
    ) -> list[str]:
        """Add everything in another workspace, renaming whatever would clash. Returns notes."""
        contents = workspace.load(path)
        _checked(contents, check, path)
        updated = _update_notes(path, contents.notes)
        with self.lock:
            self._own_ids(contents)
            models, notes = self._renamed(contents)
            drawings = dict(self.drawings)
            for name, drawing in contents.drawings.items():
                drawings[_free_name(name, drawings)] = drawing
            self.models, self.drawings = self.models | models, drawings
            self.changed()
            self.add(contents.samples)
        return [*updated, *_sample_warnings(contents), *notes]

    def import_models(self, path: str) -> tuple[list[str], list[str]]:
        """Add the regions saved in another workspace, ready to use on these samples.

        Returns their names and any notes.
        """
        contents = workspace.load(Path(path))
        with self.lock:
            models, notes = self._renamed(contents)
            self.models = self.models | models
            notes += mark_outdated(self.samples.values(), self.models)
            if models:
                self.changed()
        return list(models), notes

    def _own_ids(self, contents: workspace.Contents) -> None:
        """A workspace can be added twice, and each copy of a sample can then change."""
        taken = {sample.id for sample in self.samples.values()}
        fresh = {s.id: uuid4().hex for s in contents.samples if s.id in taken}
        for sample in contents.samples:
            sample.id = fresh.get(sample.id, sample.id)
        for model in contents.models.values():
            model.trained_on = {fresh.get(k, k): v for k, v in model.trained_on.items()}
            model.trained_from = {fresh.get(k, k): v for k, v in model.trained_from.items()}
            model.renamed = {fresh.get(k, k): v for k, v in model.renamed.items()}

    def _renamed(self, contents: workspace.Contents) -> tuple[dict[str, Model], list[str]]:
        """Give incoming regions names that nothing else has, wherever those names are used."""
        incoming = contents.models
        taken = {*self.models, *incoming}
        for sample in contents.samples:
            for table in (sample, *sample.neighbourhoods.values()):
                taken |= {*table.column_names()}
        names = {}
        for name in incoming:
            names[name] = _free_name(name, taken) if name in self.models else name
            taken.add(names[name])
        # Something else here may have the name of regions that the file lacks, so do not use it.
        absent = {}
        for model in incoming.values():
            for name in parents(model):
                if name not in incoming and name not in absent:
                    plain = name.removesuffix(ABSENT)
                    absent[name] = _free_name(f"{plain}{ABSENT}", taken)
        # Every name changes at once, or one might be renamed again because of another.
        renamed = names | absent

        def moved(used: Input) -> Input:
            if used.kind != "label" or used.name[0] not in renamed:
                return used
            return used._replace(name=(renamed[used.name[0]],))

        for sample in contents.samples:
            rename_inputs(sample, moved)
            for table in (sample, *sample.neighbourhoods.values()):
                table.labels = {names.get(name, name): v for name, v in table.labels.items()}
                table.origins = {names.get(name, name): o for name, o in table.origins.items()}
        for model in incoming.values():
            model.name = names[model.name]
            model.came_from = {renamed.get(k, k): v for k, v in model.came_from.items()}
            rename_used(model, moved)
        notes = [f"{old} was added as {new}" for old, new in names.items() if old != new]
        notes += [model.warning for model in incoming.values() if model.outdated]
        return {model.name: model for model in incoming.values()}, notes


def outdate_within(models: dict[str, Model], name: str, happened: str) -> None:
    """Regions within others cannot be found the same way once those are gone."""
    for model in models.values():
        if name in within(model):
            model.outdated = model.outdated or f"{name}, which it is within, was {happened}"
    mark_outdated([], models)


def _sample_warnings(contents: workspace.Contents) -> list[str]:
    return [warning for sample in contents.samples for warning in sample.warnings]


def _checked(
    contents: workspace.Contents, check: Callable[[Project], object], path: Path
) -> Project:
    new = Project(contents.samples)
    new.models, new.drawings = contents.models, contents.drawings
    try:
        check(new)
    except ValueError as error:
        raise ValueError(f"{path.name} is damaged or is not a CytoMAP workspace") from error
    return new


def _update_notes(path: Path, notes: list[str]) -> list[str]:
    if not notes:
        return []
    start = f"{path.name} was saved by an earlier version, so some results were brought up to date"
    return [f"{start}. The file itself is unchanged until you save", *notes]


def check_draft(draft: Draft) -> None:
    """Refuse anything that could not be shown or saved, before any of it is committed."""
    for sample in [*draft.samples.values(), *draft.added]:
        if not isinstance(sample, Sample):
            raise ValueError("Only samples can be added to the workspace")
        if not isinstance(sample.name, str) or not sample.name.strip():
            raise ValueError("A sample has no name")
        check_lengths(sample)
    for sample in draft.added:
        if missing := [axis for axis in AXES if axis not in sample.channels]:
            raise ValueError(f"{sample.name} has no {', '.join(missing)}")
    workspace.check([*draft.samples.values(), *draft.added], draft.models, draft.drawings)
    # Extensions may go on using what they added, so keep a copy.
    draft.added = [copy_columns(sample) for sample in draft.added]


def _copy_model(model: Model) -> Model:
    return replace(
        model,
        options=copy.deepcopy(model.options),
        colours=list(model.colours),
        names=list(model.names),
    )


def _keep_counts(view: Sample, sample: Sample) -> None:
    """Keep what was counted in neighbourhoods for a plot, unless it has changed since."""
    for scan, counted in view.neighbourhoods.items():
        table = sample.neighbourhoods.get(scan)
        if table is None or table.counts is not counted.counts:
            continue
        for path, values in list(counted.gates.items()):
            if path not in table.gates and _same(view.gates, sample.gates, path):
                table.gates[path] = values
        for name, values in list(counted.channels.items()):
            if name in table.channels or not _same(view.channels, sample.channels, name):
                continue
            if name in counted.measured:
                table.measured[name] = counted.measured[name]
            elif not counted.averaged and not np.isfinite(sample.channels[name]).all():
                continue  # Still being counted.
            table.channels[name] = values


def _same(before: dict[Any, Any], after: dict[Any, Any], key: object) -> bool:
    return key in before and key in after and before[key] is after[key]


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:
        return False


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
            origins=dict(table.origins),
            unchecked=set(table.unchecked),
            runs=dict(table.runs),
            **extra,
        )

    copied = own(sample)
    copied.shapes, copied.surfaces = dict(sample.shapes), dict(sample.surfaces)
    copied.notes = list(sample.notes)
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
    for hoods in sample.neighbourhoods.values():
        if len(hoods.counts) != len(hoods):
            raise ValueError(f"The neighbourhoods of {sample.name} have the wrong number of counts")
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
