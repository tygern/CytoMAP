import json
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cytomap.core.model import Model
from cytomap.core.neighbourhoods import cell_centred, effective_size
from cytomap.core.progress import silent
from cytomap.core.sample import GateShape, Sample, Surface
from cytomap.io import workspace
from cytomap.project import Project


def example() -> Sample:
    return Sample(
        name="Tissue é/1",
        channels={a: np.array([1.0, np.nan]) for a in "XYZ"} | {"c0": np.array([0.1, 2])},
        gates={("T",): np.array([True, False]), ("T", "Ki67+"): np.array([False, False])},
        group=2,
        annotation=1.5,
    )


def test_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "a.cytomap"
    workspace.save(
        path, [example(), Sample(name="Empty", channels={a: np.array([]) for a in "XYZ"})]
    )
    loaded, empty = workspace.load(path).samples
    original = example()
    assert (loaded.name, loaded.group, loaded.annotation) == ("Tissue é/1", 2, 1.5)
    assert list(loaded.channels) == ["X", "Y", "Z", "c0"]
    for name, values in original.channels.items():
        np.testing.assert_array_equal(loaded.channels[name], values)
    for gate, members in original.gates.items():
        np.testing.assert_array_equal(loaded.gates[gate], members)
    assert empty.n_cells == 0


def test_keeps_analysis_results(tmp_path: Path) -> None:
    sample = Sample(
        name="s",
        channels={axis: np.arange(6.0) for axis in "XYZ"},
        gates={("T",): np.ones(6, dtype=bool)},
        labels={"Regions": np.arange(6, dtype=np.int32)},
        shapes={("T",): GateShape(("X", "Y"), [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)])},
        surfaces={
            "S": Surface(np.eye(3), np.array([[0, 1, 2]], np.int32), 1.5, 2.5, 20.0, source="T")
        },
    )
    hoods = sample.neighbourhoods["cell"] = cell_centred(sample, [], 2, silent)
    effective_size(sample, hoods, silent)
    model = Model("Regions", "k-means", "cell", {"a": [1]}, 2, centres=np.eye(2), names=["x", "y"])
    path = tmp_path / "a.cytomap"
    workspace.save(path, [sample], {"Regions": model})
    contents = workspace.load(path)
    # Saving what was loaded gives the same thing, so nothing was dropped.
    again = tmp_path / "b.cytomap"
    workspace.save(again, contents.samples, contents.models)
    with zipfile.ZipFile(path) as a, zipfile.ZipFile(again) as b:
        assert a.namelist() == b.namelist()
        for name in a.namelist():
            if name.endswith(".parquet"):
                one, two = (pq.read_table(pa.BufferReader(z.read(name))) for z in (a, b))
                assert one.equals(two), name
            else:
                assert a.read(name) == b.read(name), name
    [loaded] = contents.samples
    assert loaded.shapes == sample.shapes and loaded.surfaces["S"].size == 1.5
    np.testing.assert_array_equal(loaded.neighbourhoods["cell"].counts, hoods.counts)
    assert loaded.neighbourhoods["cell"].effective_size is not None
    loaded.labels["Regions"][0] = 5


def test_failed_save_keeps_the_previous_file(tmp_path: Path) -> None:
    path = tmp_path / "a.cytomap"
    workspace.save(path, [example()])
    before = path.read_bytes()
    broken = example()
    broken.channels["bad"] = np.array([1.0])
    with pytest.raises(ValueError):
        workspace.save(path, [broken])
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_rejects_other_files(tmp_path: Path) -> None:
    path = tmp_path / "a.cytomap"
    path.write_text("hello")
    with pytest.raises(ValueError, match="not a CytoMAP workspace"):
        workspace.load(path)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({"format_version": 99}))
    with pytest.raises(ValueError, match="newer version"):
        workspace.load(path)


def test_project_tracks_unsaved_changes(tmp_path: Path) -> None:
    project = Project()
    assert not project.unsaved
    project.add([example(), example()])
    assert [s.name for s in project.samples.values()] == ["Tissue é/1", "Tissue é/1 (2)"]
    assert project.unsaved
    project.save(tmp_path / "a.cytomap")
    assert not project.unsaved
    project.remove(0)
    assert project.unsaved
    project.open(tmp_path / "a.cytomap")
    assert len(project.samples) == 2 and 0 not in project.samples and not project.unsaved
