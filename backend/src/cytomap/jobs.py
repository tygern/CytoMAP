"""Run one analysis at a time in the background."""

import itertools
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Event, Lock, Thread
from typing import Literal

import joblib

from cytomap.analyses.base import Result
from cytomap.core.progress import Cancelled, Progress
from cytomap.io.problems import explain

log = logging.getLogger(__name__)
KEPT = 50


@dataclass
class Job:
    id: int
    title: str
    status: Literal["running", "done", "failed", "cancelled"] = "running"
    fraction: float = 0
    message: str = ""
    result: Result | None = None
    stop: Event = field(default_factory=Event)

    def progress(self, fraction: float, message: str = "") -> None:
        if self.stop.is_set():
            raise Cancelled
        self.fraction, self.message = fraction, message or self.message


class Busy(Exception):
    """Something else is changing the samples."""


class Jobs:
    def __init__(self) -> None:
        self.jobs: dict[int, Job] = {}
        self._ids = itertools.count(1)
        self._working = Lock()

    def running(self) -> Job | None:
        return next((j for j in reversed(list(self.jobs.values())) if j.status == "running"), None)

    def exclusively[T](self, action: Callable[[], T]) -> T:
        """Do something quick that must not overlap with an analysis."""
        if not self._working.acquire(timeout=1):
            raise Busy("Wait for the current analysis to finish, or stop it")
        try:
            return action()
        finally:
            self._working.release()

    def start(self, title: str, work: Callable[[Progress], Result]) -> Job:
        if not self._working.acquire(timeout=1):
            raise Busy("Another analysis is still running")
        job = Job(next(self._ids), title)
        self.jobs[job.id] = job
        for old in list(self.jobs)[:-KEPT]:
            del self.jobs[old]
        Thread(target=self._run, args=(job, work), daemon=True).start()
        return job

    def _run(self, job: Job, work: Callable[[Progress], Result]) -> None:
        status: Literal["done", "failed", "cancelled"] = "failed"
        try:
            # Extra processes would each start another copy of the packaged app, so use threads.
            with joblib.parallel_config(backend="threading"):
                job.result = work(job.progress)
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
