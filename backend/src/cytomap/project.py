"""The samples currently open, and where they were last saved."""

from collections.abc import Iterable
from pathlib import Path
from threading import RLock

from cytomap.core.model import Model
from cytomap.core.sample import Sample
from cytomap.io import workspace


class Project:
    def __init__(self, samples: Iterable[Sample] = ()) -> None:
        self.lock = RLock()
        self.samples: dict[int, Sample] = {}
        self.models: dict[str, Model] = {}
        self.path: Path | None = None
        self.unsaved = False
        self._next_id = 0
        self.add(samples)

    def add(self, samples: Iterable[Sample]) -> None:
        with self.lock:
            for sample in samples:
                sample.name = self._free_name(sample.name)
                self.samples[self._next_id] = sample
                self._next_id += 1
                self.unsaved = True

    def remove(self, sample_id: int) -> None:
        with self.lock:
            del self.samples[sample_id]
            self.unsaved = True

    def save(self, path: Path) -> None:
        with self.lock:
            workspace.save(path, list(self.samples.values()), self.models)
            self.path = path
            self.unsaved = False

    def open(self, path: Path) -> None:
        contents = workspace.load(path)
        with self.lock:
            self.samples.clear()
            self.add(contents.samples)
            self.models = contents.models
            self.path = path
            self.unsaved = False

    def _free_name(self, name: str) -> str:
        taken = {sample.name for sample in self.samples.values()}
        candidate, number = name, 2
        while candidate in taken:
            candidate, number = f"{name} ({number})", number + 1
        return candidate
