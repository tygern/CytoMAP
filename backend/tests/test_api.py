import numpy as np
import pyarrow as pa
import pytest
from fastapi.testclient import TestClient

from cytomap.api.app import create_app
from cytomap.core.sample import Sample


@pytest.fixture
def client() -> TestClient:
    sample = Sample("s", {"X": np.array([1.0, 5, 20]), "Y": np.array([1.0, 5, 20])})
    return TestClient(create_app([sample], "secret"), base_url="http://127.0.0.1")


@pytest.fixture
def signed_in(client: TestClient) -> TestClient:
    assert client.get("/launch?key=secret", follow_redirects=False).status_code == 303
    return client


def test_api_requires_launch_token(client: TestClient) -> None:
    assert client.get("/api/samples").status_code == 401
    assert client.get("/launch?key=wrong").status_code == 401
    assert client.get("/api/samples").status_code == 401


def test_rejects_other_hosts(signed_in: TestClient) -> None:
    assert signed_in.get("/api/samples", headers={"host": "evil.example"}).status_code == 400


def test_points_are_arrow_float32(signed_in: TestClient) -> None:
    response = signed_in.get("/api/samples/0/points", params={"x": "X", "y": "Y"})
    table = pa.ipc.open_stream(response.content).read_all()
    assert table.schema.types == [pa.float32(), pa.float32()]
    assert table["x"].to_pylist() == [1, 5, 20]


def test_gate_preview(signed_in: TestClient) -> None:
    gate = {"x": "X", "y": "Y", "vertices": [[0, 0], [10, 0], [10, 10], [0, 10]]}
    response = signed_in.post("/api/samples/0/gate-preview", json=gate)
    assert pa.ipc.open_stream(response.content).read_all()["member"].to_pylist() == [1, 1, 0]


def test_bad_requests(signed_in: TestClient) -> None:
    assert signed_in.get("/api/samples/9/points?x=X&y=Y").status_code == 404
    assert signed_in.get("/api/samples/0/points?x=X&y=nope").status_code == 404
    line = {"x": "X", "y": "Y", "vertices": [[0, 0], [10, 0]]}
    assert signed_in.post("/api/samples/0/gate-preview", json=line).status_code == 422
