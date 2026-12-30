"""Run one analysis at a time in the background."""

import itertools
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Event, Lock, Thread
from typing import Literal

import joblib

from cytomap.analyses.base import Result
from cytomap.core.progress import Cancelled
from cytomap.io.problems import explain

log = logging.getLogger(__name__)
KEPT = 50


@dataclass(frozen=True)
class Source:
    """The workspace that a job started from, as it was then."""

    instance: str = ""
    path: str | None = None
    unsaved: bool = False


@dataclass
class Job:
    id: int
    title: str
    source: Source = Source()
    status: Literal["running", "done", "failed", "cancelled"] = "running"
    fraction: float = 0
    message: str = ""
    result: Result | None = None
    stop: Event = field(default_factory=Event)
    too_late: bool = False
    """Somebody asked to stop it after its changes had been made."""
    revisions: tuple[int, int] | None = None
    """The project's revision before and after its changes, with nobody else's in between."""
    _committed: bool = False
    _lock: Lock = field(default_factory=Lock)

    def progress(self, fraction: float, message: str = "") -> None:
        if self.stop.is_set():
            raise Cancelled
        self.fraction, self.message = fraction, message or self.message

    def ready_to_commit(self) -> None:
        """Call just before making changes that others can see. Stopping is refused from then on."""
        with self._lock:
            if self.stop.is_set():
                raise Cancelled
            self._committed = True

    def cancel(self) -> None:
        with self._lock:
            if self._committed:
                self.too_late = True
            else:
                self.stop.set()


class Busy(Exception):
    """Something else is changing the samples."""


class Jobs:
    def __init__(self, patience: float = 1) -> None:
        """``patience`` is how many seconds to wait for a turn, or -1 to wait for ever."""
        self.patience = patience
        self.jobs: dict[int, Job] = {}
        self._ids = itertools.count(1)
        self._working = Lock()

    def running(self) -> Job | None:
        return next((j for j in reversed(list(self.jobs.values())) if j.status == "running"), None)

    def exclusively[T](self, action: Callable[[], T]) -> T:
        """Do something quick that must not overlap with an analysis."""
        if not self._working.acquire(timeout=self.patience):
            raise Busy("Wait for the current analysis to finish, or stop it")
        try:
            return action()
        finally:
            self._working.release()

    def start(
        self, title: str, work: Callable[[Job], Result], check: Callable[[], Source] = Source
    ) -> Job:
        """``check`` may refuse to start, or says where it starts from. Nothing else can change the
        samples between it and ``work``."""
        if not self._working.acquire(timeout=self.patience):
            raise Busy("Another analysis is still running")
        try:
            source = check()
        except BaseException:
            self._working.release()
            raise
        job = Job(next(self._ids), title, source)
        self.jobs[job.id] = job
        for old in list(self.jobs)[:-KEPT]:
            del self.jobs[old]
        Thread(target=self._run, args=(job, work), daemon=True).start()
        return job

    def _run(self, job: Job, work: Callable[[Job], Result]) -> None:
        status: Literal["done", "failed", "cancelled"] = "failed"
        try:
            # Extra processes would each start another copy of the packaged app, so use threads.
            with joblib.parallel_config(backend="threading"):
                job.result = work(job)
            status = "done"
        except Cancelled:
            status = "cancelled"
        except ValueError as error:
            log.info("%s stopped", job.title, exc_info=True)
            job.message = str(error)
        except MemoryError:
            job.message = "This computer ran out of memory. Try fewer samples or a smaller radius"
        except OSError as error:
            log.exception("%s failed", job.title)
            job.message = explain(error)
        except BaseException as error:  # An extension may even try to quit CytoMAP.
            log.exception("%s failed", job.title)
            job.message = f"Something went wrong: {type(error).__name__}: {error}"
        finally:
            # Release first, so that whoever sees the job finish can start another.
            self._working.release()
            job.status = status
