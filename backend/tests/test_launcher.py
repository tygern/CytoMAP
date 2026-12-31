"""Starting and quitting the app, its log, and running more than one copy."""

import importlib.util
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest
from helpers import client_for

from cytomap import cli
from cytomap.analyses.base import Result
from cytomap.jobs import Jobs
from cytomap.launcher import reason_to_stay
from cytomap.project import Project


def test_two_copies_do_not_lock_each_other_out() -> None:
    first, second = client_for(Project(), 5001), client_for(Project(), 5002)
    # A browser would send both cookies to both.
    for client, other in ((first, second), (second, first)):
        both = "; ".join(f"{k}={v}" for c in (other, client) for k, v in c.cookies.items())
        client.cookies.clear()
        assert client.get("/api/project", headers={"cookie": both}).status_code == 200
        assert client.get("/api/project").status_code == 401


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


def test_the_key_is_not_written_to_a_log(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """The packaged app has no terminal, so what it prints goes to a file that people send."""
    monkeypatch.setattr(cli, "static_dir", lambda: tmp_path)
    monkeypatch.setattr(cli, "load_extensions", list)
    monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda n: "very-secret")
    monkeypatch.setattr(cli.uvicorn.Server, "run", lambda *_, **__: None)
    monkeypatch.setattr("sys.argv", ["cytomap", "--no-browser", "--url-file", str(tmp_path / "u")])
    cli.main(window=True, logged=True)
    said = capsys.readouterr().out
    assert "running at http://127.0.0.1:" in said and "very-secret" not in said
    assert (tmp_path / "u").read_text().endswith("very-secret")
    cli.main()
    assert "very-secret" in capsys.readouterr().out
