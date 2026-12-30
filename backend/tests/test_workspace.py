import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from cytomap.core.sample import Sample
from cytomap.io import workspace
from cytomap.project import Project


def example() -> Sample:
    return Sample(
        "Tissue é/1",
        {"X": np.array([1.0, np.nan]), "c0": np.array([0.1, 2])},
        {("T",): np.array([True, False]), ("T", "Ki67+"): np.array([False, False])},
        group=2,
        annotation=1.5,
    )


def test_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "a.cytomap"
    workspace.save(path, [example(), Sample("Empty", {"X": np.array([])})])
    loaded, empty = workspace.load(path)
    original = example()
    assert (loaded.name, loaded.group, loaded.annotation) == ("Tissue é/1", 2, 1.5)
    assert list(loaded.channels) == ["X", "c0"]
    for name, values in original.channels.items():
        np.testing.assert_array_equal(loaded.channels[name], values)
    for gate, members in original.gates.items():
        np.testing.assert_array_equal(loaded.gates[gate], members)
    assert empty.n_cells == 0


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
