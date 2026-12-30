"""Editing and exporting, where names clash or samples overlap."""

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cytomap.analyses import manage
from cytomap.analyses.base import Context, Result
from cytomap.core.editing import inside_shape, merge
from cytomap.core.equations import evaluate, names_in
from cytomap.core.neighbourhoods import raster_scan
from cytomap.core.sample import GateShape, Sample


def silent(fraction: float, message: str = "") -> None:
    pass


def small(name: str = "S", **channels: list[float]) -> Sample:
    given = {"X": [0, 10, 20, 30], "Y": [0, 0, 5, 5], "Z": [0] * 4, "CD3": [1, 10, 10, 1]}
    arrays = {k: np.array(v, dtype=np.float64) for k, v in (given | channels).items()}
    gates = {("CD3",): np.array([True, True, False, False]), ("T",): np.array([1, 1, 0, 0]) > 0}
    return Sample(name=name, channels=arrays, gates=gates)


def run(function: Any, options: Any, *samples: Sample) -> tuple[Result, list[Sample]]:
    made: list[Sample] = []
    context = Context(dict(enumerate(samples)), {}, silent, add_samples=made.extend)
    chosen = options(list(range(len(samples))))
    return function(context, chosen), made


@pytest.mark.parametrize(
    ("equation", "expected"),
    [
        ("[a] > 5 & [b]", [0, 1, 0, 0]),
        ("[a] > 5 | [b]", [1, 1, 1, 0]),
        ("[a] > 5 && ~[b]", [0, 0, 1, 0]),
        ("2 ^ 3 ^ 2", [64] * 4),
        ("-2 ^ 2", [-4] * 4),
        ("2 ^ -1", [0.5] * 4),
        ("2 ^ -1 ^ 2", [0.25] * 4),
        ("1 | 0 & 0", [1] * 4),
        ("8 / 2 * 4 - 1 - 1", [14] * 4),
        ("~[b] == 0", [1, 1, 0, 0]),
        ("1 + 1 == 2", [1] * 4),
        ("[a] ~= 10", [1, 0, 0, 1]),
        ("[Area [µm²]] * 2.", [2, 4, 6, 8]),
        ("2.*[b]", [2, 2, 0, 0]),
        ("1e1 + .5", [10.5] * 4),
    ],
)
def test_matlab_order(equation: str, expected: list[float]) -> None:
    columns = {"a": [1, 10, 10, 1], "b": [1, 1, 0, 0], "Area [µm²]": [1, 2, 3, 4]}
    found = evaluate(equation, {k: np.array(v, float) for k, v in columns.items()}, 4)
    np.testing.assert_allclose(found, expected)


def test_unclear_equations_are_refused() -> None:
    assert names_in("[a] + [b [c]] + [a]") == ["a", "b [c]"]
    for equation in ("1 < 2 < 3", "[a", "", "(" * 1500, "1 2", "min(1, 2, 3)", "sqrt"):
        with pytest.raises(ValueError):
            evaluate(equation, {"a": np.ones(1)}, 1)


def test_a_cell_type_and_channel_with_one_name(tmp_path: Path) -> None:
    sample = small()

    def options(text: str) -> Any:
        return lambda samples: manage.EquationOptions(samples=samples, name="New", equation=text)

    with pytest.raises(ValueError, match=r"Write \[CD3 \(channel\)\] or \[CD3 \(cell type\)\]"):
        run(manage.equation, options("[CD3]"), sample)
    run(manage.equation, options("[CD3 (channel)] * 10 + [CD3 (cell type)]"), sample)
    assert sample.channels["New"].tolist() == [11, 101, 100, 10]

    everything = {
        "channels": [{"name": "CD3"}],
        "cell_types": [{"path": ["CD3"]}],
        "folder": str(tmp_path),
    }
    run(manage.export, lambda samples: manage.ExportOptions(samples=samples, **everything), sample)
    with (tmp_path / "S.csv").open() as file:
        assert list(csv.DictReader(file)) == [
            {"CD3": "1", "CD3 (cell type)": "1"},
            {"CD3": "10", "CD3 (cell type)": "1"},
        ]


@pytest.mark.parametrize("data", ["cells", "raster"])
def test_equations_cannot_replace_positions(data: Any) -> None:
    sample = small()
    sample.neighbourhoods["raster"] = raster_scan(sample, 10, silent)
    for name in ("X", "Z", "Cells per neighbourhood"):
        with pytest.raises(ValueError, match="cannot be replaced"):
            run(
                manage.equation,
                lambda samples, name=name: manage.EquationOptions(
                    samples=samples, data=data, name=name, equation="1", replace=True
                ),
                sample,
            )


def test_neighbourhood_equations_are_not_averaged_again() -> None:
    sample = small()
    hoods = sample.neighbourhoods["raster"] = raster_scan(sample, 10, silent)
    share = "[T] / [Cells per neighbourhood]"
    run(
        manage.equation,
        lambda s: manage.EquationOptions(samples=s, data="raster", name="Share", equation=share),
        sample,
    )
    np.testing.assert_array_equal(hoods.average("Share"), hoods.channels["Share"])


def test_replacing_a_channel_reports_lost_outlines() -> None:
    sample = small()
    sample.shapes[("T",)] = GateShape(("X", "CD3"), [(0, 0), (1, 0), (1, 1)])
    result, _ = run(
        manage.equation,
        lambda s: manage.EquationOptions(samples=s, name="CD3", equation="1", replace=True),
        sample,
    )
    assert "T kept the same cells" in result.notes[0] and not sample.shapes


def test_merging_overlapping_samples() -> None:
    first = small(CD3=[1, 10, np.nan, 1], X=[0, 10, 20, 0], Y=[0, 0, 5, 0])
    second = small("S2", CD3=[1, 10, np.nan, 1], X=[7, 10, 20, 0], Y=[0, 0, 5, 0])
    second.gates = {("T",): np.array([False, False, True, False])}
    second.channels["Extra"] = np.zeros(4)
    # The first sample has two cells at 0, 0 and the second has one. The rest are 10, 20 and 7.
    merged, notes = merge([first, second], "M")
    assert sorted(merged.channels["X"].tolist()) == [0, 0, 7, 10, 20]
    at = {x: i for i, x in enumerate(merged.channels["X"].tolist()) if x}
    assert [bool(merged.gates[("T",)][at[x]]) for x in (7, 10, 20)] == [False, True, True]
    text = " ".join(notes)
    assert "3 cells were in more than one sample" in text
    assert "Left out channels that some samples do not have: Extra" in text
    assert "CD3 is not in S2" in text


def test_adding_cells_from_a_file_clears_neighbourhoods(tmp_path: Path) -> None:
    sample = small()
    sample.neighbourhoods["raster"] = raster_scan(sample, 10, silent)
    (tmp_path / "a.csv").write_text("X;Y\n0;0\n99,5;3\n")

    def options(name: str) -> Any:
        return lambda s: manage.AddTypeOptions(samples=s, file=str(tmp_path / "a.csv"), name=name)

    result, _ = run(manage.add_type, options("Listed"), sample)
    assert sample.channels["X"].tolist() == [0, 10, 20, 30, 99.5]
    assert sample.channels["Z"][-1] == 0 and np.isnan(sample.channels["CD3"][-1])
    assert not sample.neighbourhoods
    assert "New cells have no value for CD3" in result.notes[1]
    assert "were cleared" in result.notes[2]
    result, _ = run(manage.add_type, options("Again"), sample)
    assert len(result.notes) == 1 and len(sample) == 5
    with pytest.raises(ValueError, match="already has"):
        run(manage.add_type, options("T"), sample)


def test_export_names_and_folders(tmp_path: Path) -> None:
    sample = small("con")
    sample.gates = {("A_B",): np.ones(4) > 0, ("A",): np.ones(4) > 0, ("A", "B"): np.eye(4)[0] > 0}
    types = [{"path": ["A_B"]}, {"path": ["A", "B"]}]
    options = {"cell_types": types, "layout": "One file per cell type"}

    def export(folder: Path | str) -> None:
        run(
            manage.export,
            lambda s: manage.ExportOptions(samples=s, channels=[], folder=str(folder), **options),
            sample,
        )

    export(tmp_path)
    lengths = {p.name: len(p.read_text().splitlines()) for p in tmp_path.iterdir()}
    assert lengths == {"con A_B.csv": 5, "con A_B (2).csv": 2}
    assert manage.free_path(tmp_path, "con").name == "con_.csv"
    for folder in ("", "  ", tmp_path / "gone", tmp_path / "con A_B.csv"):
        with pytest.raises(ValueError, match="Choose a folder"):
            export(folder)


def test_rotate_and_move() -> None:
    sample = small()
    sample.neighbourhoods["raster"] = raster_scan(sample, 10, silent)
    corners = [(-1.0, -1.0), (12.0, -1.0), (12.0, 2.0), (-1.0, 2.0)]
    sample.shapes[("T",)] = GateShape(("X", "Y"), corners)
    sample.shapes[("CD3",)] = GateShape(("X", "CD3"), corners)
    result, _ = run(manage.move, lambda s: manage.MoveOptions(samples=s, angle=90, x=100), sample)
    # Anticlockwise about 15, 2.5: what was to the left is now below.
    np.testing.assert_allclose(sample.channels["X"], [117.5, 117.5, 112.5, 112.5])
    np.testing.assert_allclose(sample.channels["Y"], [-12.5, -2.5, 7.5, 17.5])
    inside = inside_shape(sample, sample.shapes[("T",)])
    np.testing.assert_array_equal(inside, sample.gates[("T",)])
    assert ("CD3",) not in sample.shapes and not sample.neighbourhoods
    text = " ".join(result.notes)
    assert "CD3 kept the same cells" in text and "neighbourhoods of S were cleared" in text
    with pytest.raises(ValueError, match="Enter an angle"):
        run(manage.move, lambda s: manage.MoveOptions(samples=s), sample)
