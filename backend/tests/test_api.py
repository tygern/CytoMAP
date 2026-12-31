"""Requests to the server, and what it answers when they cannot be met."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from fastapi.testclient import TestClient
from helpers import client_for, four_cells

from cytomap.api.app import as_tree, create_app
from cytomap.core.sample import Sample
from cytomap.project import Project


@pytest.fixture
def client() -> TestClient:
    sample = Sample(name="s", channels={axis: np.array([1.0, 5, 20]) for axis in "XYZ"})
    sample.gates[("T",)] = np.array([True, False, True])
    return TestClient(create_app(Project([sample]), "secret"), base_url="http://127.0.0.1")


@pytest.fixture
def signed_in(client: TestClient) -> TestClient:
    assert client.get("/launch?key=secret", follow_redirects=False).status_code == 303
    return client


def test_api_requires_launch_token(client: TestClient) -> None:
    assert client.get("/api/project").status_code == 401
    assert client.get("/launch?key=wrong").status_code == 401
    assert client.get("/api/project").status_code == 401


def test_rejects_other_hosts(signed_in: TestClient) -> None:
    assert signed_in.get("/api/project", headers={"host": "evil.example"}).status_code == 400


def test_points_are_arrow_float32(signed_in: TestClient) -> None:
    response = signed_in.post(
        "/api/samples/0/points", json={"columns": [{"name": "X"}, {"name": "Y"}]}
    )
    table = pa.ipc.open_stream(response.content).read_all()
    assert table.schema.types == [pa.float32(), pa.float32(), pa.uint32()]
    assert table["c0"].to_pylist() == [1, 5, 20]


def test_gate_preview(signed_in: TestClient) -> None:
    gate = {
        "x": {"name": "X"},
        "y": {"name": "Y"},
        "vertices": [[0, 0], [10, 0], [10, 10], [0, 10]],
    }
    response = signed_in.post("/api/samples/0/gate-preview", json=gate)
    assert response.json() == {"inside": 2, "total": 3}
    # Only the first and last cells are T cells.
    response = signed_in.post("/api/samples/0/gate-preview", json={**gate, "parents": [["T"]]})
    assert response.json() == {"inside": 1, "total": 2}


def test_bad_requests(signed_in: TestClient) -> None:
    assert (
        signed_in.post("/api/samples/9/points", json={"columns": [{"name": "X"}]}).status_code
        == 404
    )
    assert (
        signed_in.post("/api/samples/0/points", json={"columns": [{"name": "nope"}]}).status_code
        == 404
    )
    line = {"x": {"name": "X"}, "y": {"name": "Y"}, "vertices": [[0, 0], [10, 0]]}
    assert signed_in.post("/api/samples/0/gate-preview", json=line).status_code == 422


def test_points_in_a_gate(signed_in: TestClient) -> None:
    request = {"columns": [{"name": "X"}], "gate": ["T"]}
    response = signed_in.post("/api/samples/0/points", json=request)
    assert pa.ipc.open_stream(response.content).read_all()["c0"].to_pylist() == [1, 20]
    request["gate"] = ["nope"]
    assert signed_in.post("/api/samples/0/points", json=request).status_code == 404


def test_import_save_and_reopen(signed_in: TestClient, tmp_path: Path) -> None:
    (tmp_path / "S1").mkdir()
    (tmp_path / "S1" / "T.csv").write_text("Position X,Position Y,CD3\n1,2,3\n")
    listing = signed_in.get("/api/files", params={"path": str(tmp_path)}).json()
    assert [(e["name"], e["kind"]) for e in listing["entries"]] == [("S1", "folder")]

    found = signed_in.post("/api/import/csv/inspect", json={"path": str(tmp_path)}).json()
    assert found["positions"] == {"X": "Position X", "Y": "Position Y", "Z": None}
    request = {
        "path": found["path"],
        "samples": [{"path": found["samples"][0]["path"], "name": "Mine", "group": 3}],
        "cell_types": {"All": "T cells"},
        "channels": {"CD3": "CD3"},
        "positions": found["positions"],
    }
    imported = signed_in.post("/api/import/csv", json=request).json()
    assert imported["unsaved"]
    assert [(s["name"], s["group"]) for s in imported["samples"]] == [("s", 1), ("Mine", 3)]

    assert len(signed_in.delete("/api/samples/0").json()["samples"]) == 1
    save = {"folder": str(tmp_path), "name": "study"}
    saved = signed_in.post("/api/project/save", json=save).json()
    assert saved["path"].endswith("study.cytomap") and not saved["unsaved"]
    opened = signed_in.post("/api/project/open", json={"path": saved["path"]}).json()
    assert opened["samples"][0]["name"] == "Mine"
    assert opened["samples"][0]["channels"] == ["X", "Y", "Z", "CD3"]


def test_save_does_not_silently_replace_files(signed_in: TestClient, tmp_path: Path) -> None:
    (tmp_path / "other.cytomap").write_text("precious")
    save = {"folder": str(tmp_path), "name": "other"}
    assert signed_in.post("/api/project/save", json=save).status_code == 409
    assert (tmp_path / "other.cytomap").read_text() == "precious"
    assert signed_in.post("/api/project/save", json=save | {"overwrite": True}).status_code == 200
    bad = signed_in.post("/api/project/save", json=save | {"name": "../x"})
    assert bad.status_code == 422


def test_file_problems_are_explained(signed_in: TestClient, tmp_path: Path) -> None:
    missing = {"path": str(tmp_path / "gone.cytomap")}
    response = signed_in.post("/api/project/open", json=missing | {"discard": True})
    assert (response.status_code, response.json()["detail"]) == (
        404,
        "gone.cytomap no longer exists",
    )
    (tmp_path / "bad.cytomap").write_text("x")
    response = signed_in.post(
        "/api/project/open", json={"path": str(tmp_path / "bad.cytomap"), "discard": True}
    )
    assert response.status_code == 422
    assert len(signed_in.get("/api/project").json()["samples"]) == 1


def test_cell_types_are_listed_as_a_tree() -> None:
    paths = [("B",), ("A",), ("B", "C"), ("A", "D"), ("B", "C", "E"), ("Gone", "F")]
    assert as_tree(paths) == [
        ("B",), ("B", "C"), ("B", "C", "E"), ("A",), ("A", "D"), ("Gone", "F"),
    ]  # fmt: skip


def test_a_started_analysis_always_says_it_is_running(signed_in: TestClient) -> None:
    for _ in range(20):
        request = {"options": {"samples": [0]}}
        started = signed_in.post("/api/analyses/spatial.surface_sizes/run", json=request).json()
        assert started["status"] == "running"
        while (job := signed_in.get(f"/api/jobs/{started['id']}").json())["status"] == "running":
            pass
        assert job["result"] is not None


def test_removing_a_sample_twice() -> None:
    client = client_for(Project([four_cells()]))
    codes = [client.delete("/api/samples/0").status_code for _ in range(2)]
    assert codes == [200, 404]


def test_excel_and_tabs_can_be_chosen(tmp_path: Path) -> None:
    for name in ("a.xlsx", "b.XLS", "c.tsv", "d.txt", "~$a.xlsx", "e.doc"):
        (tmp_path / name).touch()
    listing = client_for(Project()).get("/api/files", params={"path": str(tmp_path)}).json()
    assert [(e["name"], e["kind"]) for e in listing["entries"]] == [
        (name, "csv") for name in ("a.xlsx", "b.XLS", "c.tsv", "d.txt")
    ]
