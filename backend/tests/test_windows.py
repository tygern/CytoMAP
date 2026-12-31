"""Only the newest window can use the workspace."""

from collections.abc import Iterator
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cytomap import launcher
from cytomap.api.app import WINDOW, create_app
from cytomap.core.sample import Sample
from cytomap.project import Project


@pytest.fixture
def client() -> Iterator[TestClient]:
    sample = Sample(name="s", channels={axis: np.arange(3.0) for axis in "XYZ"})
    app = create_app(Project([sample]), "secret")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.get("/launch?key=secret", follow_redirects=False)
        yield client


def rename(client: TestClient, window: str | None, name: str) -> int:
    headers = {WINDOW: window} if window else {}
    return client.patch("/api/samples/0", json={"name": name}, headers=headers).status_code


def name(client: TestClient) -> str:
    return client.get("/api/project").json()["samples"][0]["name"]


def test_the_newest_window_takes_over(client: TestClient) -> None:
    assert rename(client, "first", "A") == 200
    assert client.get("/api/project", headers={WINDOW: "second"}).status_code == 200
    assert rename(client, "first", "B") == 423
    assert client.get("/api/window", headers={WINDOW: "first"}).status_code == 423
    assert name(client) == "A"
    assert rename(client, "second", "C") == 200
    # Taking it back loads the page again, which makes it another window.
    assert rename(client, "first again", "D") == 200
    assert [rename(client, window, "E") for window in ("first", "second")] == [423, 423]
    assert name(client) == "D"


def test_scripts_need_not_say_which_window_they_are(client: TestClient) -> None:
    assert client.get("/api/window", headers={WINDOW: "first"}).status_code == 204
    assert rename(client, None, "A") == 200
    assert rename(client, "first", "B") == 200


def test_a_page_without_the_key_does_not_take_over(client: TestClient) -> None:
    assert rename(client, "first", "A") == 200
    client.cookies.clear()
    assert client.get("/api/project", headers={WINDOW: "stranger"}).status_code == 401
    client.get("/launch?key=secret", follow_redirects=False)
    assert rename(client, "first", "B") == 200


def test_the_small_window_opens_a_page_that_takes_over(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    tk, browser = MagicMock(), MagicMock()
    monkeypatch.setattr(launcher, "tk", tk)
    monkeypatch.setattr(launcher, "webbrowser", browser)
    launcher.show_window("http://127.0.0.1/launch?key=secret", Project(), lambda: False)
    buttons = {call.kwargs["text"]: call.kwargs["command"] for call in tk.Button.call_args_list}
    buttons["Open CytoMAP"]()
    [opened] = browser.open.call_args.args
    assert rename(client, "first", "A") == 200
    # The address loads the page afresh, whatever was open before.
    answer = client.get(opened, follow_redirects=False)
    assert (answer.status_code, answer.headers["location"]) == (303, "/")
