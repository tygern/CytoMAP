"""Analyses in the background: nothing unfinished is shown, and what fails changes nothing."""

import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from helpers import App, cells, one_marker, points

from cytomap.analyses.base import REGISTRY, Context, Options, Result, SampleIds, analysis
from cytomap.analyses.extensions import PREFIX
from cytomap.core.editing import set_channel, set_gate
from cytomap.core.model import Model
from cytomap.jobs import Jobs
from cytomap.project import Project


class Nothing(Options):
    samples: SampleIds = []


@pytest.fixture
def register() -> Iterator[Callable[[Callable[[Context], Result]], str]]:
    """Add an analysis for one test, as an extension would."""
    before = dict(REGISTRY)

    def add(work: Callable[[Context], Result]) -> str:
        def run(context: Context, options: Nothing) -> Result:
            return work(context)

        run.__module__ = f"{PREFIX}test"
        analysis("Test", "Test")(run)
        return f"{PREFIX}test.run"

    yield add
    REGISTRY.clear()
    REGISTRY.update(before)


def test_stopping_and_looking_at_unfinished_changes(
    register: Callable[[Callable[[Context], Result]], str],
) -> None:
    app = App(cells(X=[1, 2, 3], M=[4, 5, 6]))
    started, carry_on = threading.Event(), threading.Event()

    def work(context: Context) -> Result:
        set_channel(context.samples[0], "M", np.zeros(3))
        context.models["Half"] = Model("Half", "Drawn", "cells", {}, 1)
        started.set()
        carry_on.wait(5)
        return Result(changed=True)

    name = register(work)
    before = app.client.get("/api/project").json()
    job = app.client.post(f"/api/analyses/{name}/run", json={"options": {}}).json()
    started.wait(5)
    during = app.client.get("/api/project").json()
    assert during.pop("job") and before.pop("job") is None
    assert during == before and points(app, "M") == [[4, 5, 6]]
    assert app.client.delete(f"/api/jobs/{job['id']}").status_code == 200
    carry_on.set()
    while (job := app.client.get(f"/api/jobs/{job['id']}").json())["status"] == "running":
        time.sleep(0.01)
    assert job["status"] == "cancelled"
    assert app.project.revision == before["revision"] and not app.project.models
    assert points(app, "M") == [[4, 5, 6]]


def test_a_plot_can_count_neighbourhoods_during_an_analysis(
    register: Callable[[Callable[[Context], Result]], str],
) -> None:
    app = App(cells(X=[0, 1, 2], M=[1, 2, 6]))
    app.ok("neighbourhoods.neighbourhoods", radius=50)
    app.ok("manage.equation", name="N", equation="[M] * 2")
    started, carry_on = threading.Event(), threading.Event()

    def work(context: Context) -> Result:
        started.set()
        carry_on.wait(5)
        return Result()

    job = app.client.post(f"/api/analyses/{register(work)}/run", json={"options": {}}).json()
    started.wait(5)
    assert set(points(app, "N", data="raster")[0]) == {6}
    carry_on.set()
    while app.client.get(f"/api/jobs/{job['id']}").json()["status"] == "running":
        time.sleep(0.01)
    # What was counted for the plot is kept, so the next plot is quick.
    points(app, "N", data="raster")
    points(app, "N", data="raster")
    assert "N" in app.project.samples[0].neighbourhoods["raster"].channels


def test_a_late_stop_is_admitted(monkeypatch: pytest.MonkeyPatch) -> None:
    app = App(cells(X=[1, 2, 3], gates={"T": [1, 0, 1]}))
    committing, carry_on, commit = threading.Event(), threading.Event(), app.project.commit

    def slow(*given: Any) -> None:
        committing.set()
        carry_on.wait(5)
        commit(*given)

    monkeypatch.setattr(app.project, "commit", slow)
    url = "/api/analyses/manage.remove_unclassified/run"
    job = app.client.post(url, json={"options": {"samples": [0]}}).json()
    committing.wait(5)
    app.client.delete(f"/api/jobs/{job['id']}")
    carry_on.set()
    while (job := app.client.get(f"/api/jobs/{job['id']}").json())["status"] == "running":
        time.sleep(0.01)
    assert job["status"] == "done" and "too late to stop" in job["result"]["notes"][0]
    assert len(app.project.samples[0]) == 2


def test_bad_additions_undo_everything_else(
    register: Callable[[Callable[[Context], Result]], str],
) -> None:
    app = App(cells(X=[1, 2, 3]))

    def work(context: Context) -> Result:
        set_channel(context.samples[0], "X2", np.zeros(3))
        context.add_samples([cells("New", X=[1]), None])  # type: ignore[list-item]
        return Result(changed=True)

    revision = app.project.revision
    job = app.run(register(work))
    assert job["status"] == "failed" and "Only samples" in job["message"]
    assert len(app.project.samples) == 1 and "X2" not in app.project.samples[0].channels
    assert app.project.revision == revision


@pytest.mark.parametrize("bad", ["words", "no gates"])
def test_additions_that_could_not_be_saved_are_refused(
    register: Callable[[Callable[[Context], Result]], str], bad: str
) -> None:
    app = App(cells(X=[1, 2, 3]))

    def work(context: Context) -> Result:
        set_channel(context.samples[0], "X2", np.zeros(3))
        new = cells("New", X=[1, 2])
        if bad == "words":
            new.channels["M"] = np.array(["a", "b"])
        else:
            new.gates = None  # type: ignore[assignment]
        context.add_samples([new])
        return Result(changed=True)

    revision = app.project.revision
    assert app.run(register(work))["status"] == "failed"
    assert app.project.revision == revision and len(app.project.samples) == 1
    assert "X2" not in app.project.samples[0].channels
    assert app.client.get("/api/project").status_code == 200


def test_failed_work_changes_nothing() -> None:
    project = Project([one_marker()])
    s = project.samples[0]
    before = dict(s.gates), dict(s.channels)
    with pytest.raises(ValueError, match="3 values"), project.all_or_nothing():
        set_gate(s, ("T",), np.zeros(len(s), bool))
        del project.samples[0]
        s.channels["Bad"] = np.zeros(3)
        project.samples[0] = s
    assert (s.gates, s.channels) == before and project.samples[0] is s


def test_file_problems_in_analyses_are_plain(tmp_path: Path) -> None:
    def work(progress: object) -> Result:
        (tmp_path / "gone" / "a.csv").open("w")
        return Result()

    jobs = Jobs()
    job = jobs.start("Export", work)
    while job.status == "running":
        time.sleep(0.01)
    assert (job.status, job.message) == ("failed", "a.csv no longer exists")
