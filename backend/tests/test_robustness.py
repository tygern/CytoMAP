"""Files that are damaged, missing or read-only, and running more than one copy."""

import importlib.util
import json
import os
import shutil
import stat
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cytomap.analyses.base import REGISTRY, Result
from cytomap.analyses.extensions import load_extensions
from cytomap.api.app import create_app
from cytomap.core.model import Model
from cytomap.core.sample import Drawing, GateShape, Sample
from cytomap.io import workspace
from cytomap.jobs import Jobs
from cytomap.launcher import reason_to_stay
from cytomap.project import Project

posix = pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 0)() == 0, reason="needs file permissions"
)


def example(name: str = "S") -> Sample:
    place = np.arange(4.0)
    sample = Sample(name=name, channels={"X": place, "Y": place, "Z": place * 0})
    sample.labels["Regions"] = np.array([1, 2, 1, 0], np.int32)
    return sample


def client_for(project: Project, port: int = 80) -> TestClient:
    client = TestClient(create_app(project, f"key{port}"), base_url=f"http://127.0.0.1:{port}")
    client.get(f"/launch?key=key{port}", follow_redirects=False)
    return client


@posix
def test_saved_files_can_be_shared(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.touch()
    path = tmp_path / "a.cytomap"
    workspace.save(path, [example()])
    assert stat.S_IMODE(path.stat().st_mode) == stat.S_IMODE(plain.stat().st_mode)
    path.chmod(0o664)
    workspace.save(path, [example()])
    assert stat.S_IMODE(path.stat().st_mode) == 0o664


@posix
def test_saving_through_a_link_keeps_the_link(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    link = tmp_path / "a.cytomap"
    link.symlink_to(tmp_path / "real" / "b.cytomap")
    workspace.save(link, [example()])
    assert link.is_symlink() and len(workspace.load(tmp_path / "real" / "b.cytomap").samples) == 1


@posix
def test_save_problems_name_the_right_file(tmp_path: Path) -> None:
    client = client_for(Project([example()]))
    folder = tmp_path / "locked"
    folder.mkdir(mode=0o500)
    for place, reason in ((folder, "not allowed"), (tmp_path / "gone", "gone no longer exists")):
        response = client.post("/api/project/save", json={"folder": str(place), "name": "a"})
        assert response.status_code == 422
        assert reason in response.json()["detail"] and ".tmp" not in response.text


def test_saving_waits_for_a_file_that_windows_has_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, tries = os.replace, []

    def replace(old: Path, new: Path) -> None:
        tries.append(new)
        if len(tries) < 3:
            raise PermissionError(13, "in use", str(old))
        real(old, new)

    (tmp_path / "new").touch()
    monkeypatch.setattr(workspace, "BUSY_FILES", True)
    monkeypatch.setattr(workspace.os, "replace", replace)
    workspace._replace(tmp_path / "new", tmp_path / "old")
    assert len(tries) == 3 and (tmp_path / "old").exists()


@pytest.mark.parametrize(
    "manifest",
    [
        [],
        {},
        {"format_version": "one", "samples": []},
        {"format_version": 1, "samples": 3},
        {"format_version": 1, "samples": [{"name": "S"}]},
        {"format_version": 1, "samples": [], "drawings": [1]},
        None,
    ],
)
def test_damaged_workspaces(tmp_path: Path, manifest: object) -> None:
    path = tmp_path / "a.cytomap"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
    with pytest.raises(ValueError, match="is damaged or is not"):
        workspace.load(path)


def test_any_damaged_byte_is_explained(tmp_path: Path) -> None:
    path = tmp_path / "a.cytomap"
    workspace.save(path, [example()])
    whole = path.read_bytes()
    random = np.random.default_rng(0)
    for at in random.integers(0, len(whole), 150):
        broken = bytearray(whole)
        broken[at] ^= int(random.integers(1, 255))
        path.write_bytes(broken)
        try:
            workspace.load(path)
        except ValueError as error:
            assert "a.cytomap" in str(error)


def test_details_from_later_versions_are_ignored(tmp_path: Path) -> None:
    path, newer = tmp_path / "a.cytomap", tmp_path / "b.cytomap"
    model = Model("Regions", "k-means", "cells", {}, 2)
    workspace.save(path, [example()], {"Regions": model}, {"D": Drawing("spots", [[[1.0, 2.0]]])})
    with zipfile.ZipFile(path) as old, zipfile.ZipFile(newer, "w") as new:
        for name in old.namelist():
            content = old.read(name)
            if name == "manifest.json":
                manifest = json.loads(content)
                manifest["models"][0]["future"] = manifest["drawings"]["D"]["future"] = 1
                content = json.dumps(manifest).encode()
            new.writestr(name, content)
    assert workspace.load(newer).models["Regions"].n_clusters == 2


def test_combining_workspaces(tmp_path: Path) -> None:
    path = tmp_path / "a.cytomap"
    model = Model("Regions", "k-means", "cells", {}, 2)
    workspace.save(path, [example()], {"Regions": model}, {"D": Drawing("spots", [[[1.0, 2.0]]])})
    client = client_for(Project([example()]))
    for _ in range(2):
        found = client.post("/api/project/add", json={"path": str(path)}).json()
    assert [s["name"] for s in found["samples"]] == ["S", "S (2)", "S (3)"]
    assert [m["name"] for m in found["models"]] == ["Regions", "Regions (2)"]
    assert [s["labels"] for s in found["samples"]] == [["Regions"], ["Regions"], ["Regions (2)"]]
    assert set(found["drawings"]) == {"D", "D (2)"} and found["unsaved"] and not found["path"]
    assert found["warnings"] == ["Regions was added as Regions (2)"]


def test_two_copies_do_not_lock_each_other_out() -> None:
    first, second = client_for(Project(), 5001), client_for(Project(), 5002)
    # A browser would send both cookies to both.
    for client, other in ((first, second), (second, first)):
        both = "; ".join(f"{k}={v}" for c in (other, client) for k, v in c.cookies.items())
        client.cookies.clear()
        assert client.get("/api/project", headers={"cookie": both}).status_code == 200
        assert client.get("/api/project").status_code == 401


def test_removing_a_sample_twice() -> None:
    client = client_for(Project([example()]))
    codes = [client.delete("/api/samples/0").status_code for _ in range(2)]
    assert codes == [200, 404]


def test_deleting_a_channel_reports_gates_drawn_on_it() -> None:
    sample = example()
    sample.channels["CD3"] = np.ones(4)
    sample.gates[("T",)] = np.ones(4) > 0
    sample.shapes[("T",)] = GateShape(("X", "CD3"), [(0, 0), (9, 0), (9, 9)])
    client = client_for(Project([sample]))
    found = client.post("/api/channels", json={"samples": [0], "name": "CD3"}).json()
    assert "T kept the same cells" in found["warnings"][0]
    assert sample.gates[("T",)].all()


def test_quitting_asks_first() -> None:
    assert reason_to_stay(False, False) == ""
    assert "unsaved" in reason_to_stay(True, False)
    assert "still running" in reason_to_stay(False, True)
    jobs, stop = Jobs(), threading.Event()
    jobs.start("Slow", lambda progress: Result(notes=[str(stop.wait(10))]))
    assert jobs.running()
    stop.set()
    while jobs.running():
        time.sleep(0.01)


def test_file_problems_in_analyses_are_plain(tmp_path: Path) -> None:
    def work(progress: object) -> Result:
        (tmp_path / "gone" / "a.csv").open("w")
        return Result()

    jobs = Jobs()
    job = jobs.start("Export", work)
    while job.status == "running":
        time.sleep(0.01)
    assert (job.status, job.message) == ("failed", "a.csv no longer exists")


EXTENSION = """
{first}
from cytomap.analyses.base import Context, Options, Result, SampleIds, analysis
{imports}
class MyOptions(Options):
    samples: SampleIds = []
    {field}

@analysis("Mine", "Mine")
def mine(context: Context, options: MyOptions) -> Result:
    {body}
"""


def test_broken_extensions_do_not_stop_anything_else(tmp_path: Path) -> None:
    def write(
        name: str, first: str = "", imports: str = "", field: str = "", body: str = ""
    ) -> None:
        text = EXTENSION.format(first=first, imports=imports, field=field, body=body or "pass")
        (tmp_path / name).write_text(text)

    write("leaves.py", imports="import sys; sys.exit()")
    write("form.py", imports="from typing import Callable", field="odd: Callable[[int], int]")
    write("future.py", first="from __future__ import annotations", body="return Result()")
    write("a.manage.py", body="sys.exit()", imports="import sys")
    write("nothing.py")
    write("odd.py", body="return Result(notes=[object()])")
    (tmp_path / "bare.py").write_text(
        "from cytomap.analyses.base import analysis\n@analysis('A', 'B')\ndef f(): pass\n"
    )
    before = set(REGISTRY)
    try:
        problems = load_extensions(tmp_path)
        assert sorted(p.split(":")[0] for p in problems) == [
            "Extension bare.py", "Extension form.py", "Extension leaves.py",
        ]  # fmt: skip
        client = client_for(Project([example()]))
        assert client.get("/api/analyses").status_code == 200

        def run(name: str) -> tuple[str, str]:
            path = f"/api/analyses/cytomap_extension_{name}.mine/run"
            job = client.post(path, json={"options": {}}).json()
            while job["status"] == "running":
                job = client.get(f"/api/jobs/{job['id']}").json()
            return job["status"], job["message"]

        assert run("future")[0] == "done"
        assert "SystemExit" in run("a_manage")[1]
        assert "did not return a Result" in run("nothing")[1]
        assert "cannot be shown" in run("odd")[1]
    finally:
        for key in set(REGISTRY) - before:
            del REGISTRY[key]


def test_log_keeps_earlier_messages(tmp_path: Path) -> None:
    place = Path(__file__).parents[1] / "packaging" / "launch.py"
    spec = importlib.util.spec_from_file_location("launch", place)
    assert spec and spec.loader
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    for message in ("first", "second"):
        log, path = launch.open_log(tmp_path)
        log.write(message)
        log.close()
    text = (tmp_path / "CytoMAP" / "log.txt").read_text()
    assert "first" in text and "second" in text
    (tmp_path / "CytoMAP" / "log.txt").write_text("x" * (launch.LARGEST_LOG + 1))
    launch.open_log(tmp_path)[0].close()
    assert (tmp_path / "CytoMAP" / "log (older).txt").exists()
    shutil.rmtree(tmp_path / "CytoMAP")
    (tmp_path / "CytoMAP").write_text("a file, not a folder")
    log, path = launch.open_log(tmp_path)
    log.close()
    assert path == tmp_path / "CytoMAP log.txt" and sys.stdout


def test_excel_and_tabs_can_be_chosen(tmp_path: Path) -> None:
    for name in ("a.xlsx", "b.XLS", "c.tsv", "d.txt", "~$a.xlsx", "e.doc"):
        (tmp_path / name).touch()
    listing = client_for(Project()).get("/api/files", params={"path": str(tmp_path)}).json()
    assert [(e["name"], e["kind"]) for e in listing["entries"]] == [
        (name, "csv") for name in ("a.xlsx", "b.XLS", "c.tsv", "d.txt")
    ]
