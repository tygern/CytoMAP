"""Importing tables of cells: what is one cell, and what the columns mean."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import App, cells

from cytomap.core.sample import Sample
from cytomap.io import csv_import
from cytomap.io.csv_import import CsvOptions, inspect, load_sample

SAMPLE_DATA = Path(__file__).parents[2] / "sample-data"


LEGACY_2D = Path(__file__).parents[2] / "legacy/Tests/test_data/2D/csv"


def write(folder: Path, **files: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (folder / f"{name}.csv").write_text(text)
    return folder


def load(path: Path, **changes: object) -> tuple:
    found = inspect(path)
    options = found.default_options()
    options = CsvOptions(**{**options.__dict__, **changes})  # type: ignore[arg-type]
    return load_sample(found.samples[0], options)


def test_rows_shared_between_files_are_one_cell(tmp_path: Path) -> None:
    write(
        tmp_path / "S1",
        export_S1_T="X,Y,Z,CD3\n1,1,0,5\n2,2,0,6\n",
        # Different column order, and one cell in common.
        export_S1_T_Ki67="CD3,Z,Y,X\n6,0,2,2\n",
        export_S1_B="X,Y,Z,CD3\n3,3,0,1\n",
    )
    sample, warnings = load(tmp_path / "S1")
    assert sample.name == "S1"
    assert {k[0]: int(v.sum()) for k, v in sample.gates.items()} == {"T": 2, "T_Ki67": 1, "B": 1}
    assert sample.n_cells == 3
    both = sample.gates[("T",)] & sample.gates[("T_Ki67",)]
    assert sample.channels["CD3"][both].tolist() == [6]
    assert warnings == []


def test_column_missing_from_one_file_is_kept(tmp_path: Path) -> None:
    write(tmp_path, a="X,Y,CD3,CD4\n1,1,5,7\n", b="X,Y,CD3\n1,1,5\n2,2,6\n")
    sample, _ = load(tmp_path)
    np.testing.assert_array_equal(sample.channels["CD4"], [7, np.nan])
    assert "has no CD4" in inspect(tmp_path).samples[0].warnings[0]
    filled, _ = load(tmp_path, missing_value=0.0)
    assert filled.channels["CD4"].tolist() == [7, 0]


def test_repeated_and_unnamed_columns_are_reported(tmp_path: Path) -> None:
    write(tmp_path, a=",X,Y,CD3,CD3\n0,1,1,5,99\n")
    sample, _ = load(tmp_path)
    assert sample.channels["CD3"].tolist() == [5]
    notes = inspect(tmp_path).samples[0].warnings
    assert len(notes) == 2 and "no name" in notes[0] and "two columns called 'CD3'" in notes[1]


def test_blank_values_still_match(tmp_path: Path) -> None:
    write(tmp_path, a="X,Y,CD3\n1,1,\n", b="X,Y,CD3\n1,1,\n")
    assert load(tmp_path)[0].n_cells == 1


def test_text_is_reported(tmp_path: Path) -> None:
    write(tmp_path, a="X,Y,Label,CD3\n1,1,foo,5\n2,2,bar,oops\n")
    sample, warnings = load(tmp_path)
    assert "Label" not in sample.channels
    np.testing.assert_array_equal(sample.channels["CD3"], [5, np.nan])
    assert len(warnings) == 2


def test_repeated_rows_are_reported(tmp_path: Path) -> None:
    write(tmp_path, a="X,Y\n1,1\n1,1\n")
    sample, warnings = load(tmp_path)
    assert sample.n_cells == 1
    assert "1 rows repeated" in warnings[0]


def test_file_without_cells(tmp_path: Path) -> None:
    write(tmp_path, a="X,Y,CD3\n1,1,5\n", b="X,Y,CD3\n")
    sample, _ = load(tmp_path)
    assert sample.gates[("b",)].tolist() == [False]


def test_flat_sample_gets_zero_z_and_position_can_be_chosen(tmp_path: Path) -> None:
    write(tmp_path, a="X,Y,Real X\n1,2,3\n")
    sample, _ = load(
        tmp_path,
        positions={"X": "Real X", "Y": "Y", "Z": None},
        channels={"X": "Old X"},
    )
    assert {k: v.tolist() for k, v in sample.channels.items()} == {
        "X": [3],
        "Y": [2],
        "Z": [0],
        "Old X": [1],
    }


def test_choices_and_renames(tmp_path: Path) -> None:
    write(tmp_path, a="X,Y,CD3,CD4\n1,1,5,6\n", b="X,Y,CD3,CD4\n2,2,5,6\n")
    sample, _ = load(tmp_path, cell_types={"a": "T cells"}, channels={"CD3": "CD3e"})
    assert list(sample.gates) == [("T cells",)]
    assert list(sample.channels) == ["X", "Y", "Z", "CD3e"]
    assert sample.n_cells == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"channels": {"CD3": "same", "CD4": "same"}},
        {"channels": {"CD3": "X"}},
        {"channels": {"CD3": " "}},
        {"cell_types": {"a": "same", "b": "same"}},
        {"cell_types": {}},
        {"positions": {"X": None, "Y": "Y", "Z": None}},
    ],
)
def test_unusable_choices(tmp_path: Path, changes: dict) -> None:
    write(tmp_path, a="X,Y,CD3,CD4\n1,1,5,6\n", b="X,Y,CD3,CD4\n2,2,5,6\n")
    with pytest.raises(ValueError):
        load(tmp_path, **changes)


def test_similar_names_keep_their_meaning(tmp_path: Path) -> None:
    folder = write(tmp_path, **{"export_CD4+": "X,Y\n1,1\n", "export_CD4-": "X,Y\n2,2\n"})
    assert set(inspect(folder).cell_types) == {"CD4+", "CD4-"}


def test_folder_of_samples_and_single_file(tmp_path: Path) -> None:
    write(tmp_path / "A", a="X,Y\n1,1\n")
    write(tmp_path / "B", b="X,Y\n1,1\n")
    (tmp_path / "empty").mkdir()
    assert [s.name for s in inspect(tmp_path).samples] == ["A", "B"]
    single = inspect(tmp_path / "A" / "a.csv")
    assert ([s.name for s in single.samples], single.cell_types) == (["a"], ["All"])


@pytest.mark.parametrize("content", [b"", b"X,Y\n1,1\n1,5,2,5\n"])
def test_broken_file(tmp_path: Path, content: bytes) -> None:
    (tmp_path / "a.csv").write_bytes(content)
    with pytest.raises(ValueError, match=r"a\.csv"):
        load(tmp_path)


def test_other_text_encodings(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_bytes("X,Y,Size µm,Day\n1,1,5,2020-01-01\n".encode("cp1252"))
    sample, warnings = load(tmp_path)
    assert sample.channels["Size µm"].tolist() == [5]
    assert "'Day', which contains text" in warnings[0]


def test_no_csv_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no .csv files"):
        inspect(tmp_path)


@pytest.mark.parametrize(
    "content",
    [
        b"X;Y;CD3\n1,5;2;5,25\n3;4;6\n",
        "X\tY\tCD3\n1.5\t2\t5.25\n3\t4\t6\n".encode("utf-16"),
        "Position\n=======\n\nX,Y,CD3\nµm,µm,\n1.5,2,5.25\n3,4,6\n".encode(),
        b"\nMy cells,,\nX,Y,CD3\r\n1.5,2,5.25\r\n3,4,6\r\n",
    ],
    ids=["semicolons and decimal commas", "tabs in UTF-16", "title and units", "padded title"],
)
def test_other_layouts(tmp_path: Path, content: bytes) -> None:
    (tmp_path / "a.csv").write_bytes(content)
    sample, _ = load(tmp_path)
    assert sample.channels["X"].tolist() == [1.5, 3]
    assert sample.channels["CD3"].tolist() == [5.25, 6]


def test_accents_far_down_the_file(tmp_path: Path) -> None:
    rows = "1,1,a\n" * 200 + "2,2,µ\n"
    (tmp_path / "a.csv").write_bytes(f"X,Y,Label\n{rows}".encode("cp1252"))
    assert load(tmp_path)[0].n_cells == 2


def test_excel(tmp_path: Path) -> None:
    from openpyxl import Workbook

    book = Workbook()
    book.active.append(["My cells"])
    for row in (["X", "Y", "CD3"], [1.5, 2, 5], [3, 4, None]):
        book.active.append(row)
    book.create_sheet("More").append(["ignored"])
    book.save(tmp_path / "T.xlsx")
    write(tmp_path, B="X,Y,CD3\n3,4,\n")
    sample, _ = load(tmp_path)
    assert sample.n_cells == 2 and sample.gates[("B",)].sum() == 1
    np.testing.assert_array_equal(sample.channels["CD3"], [np.nan, 5])
    assert "read only the first sheet" in " ".join(inspect(tmp_path).samples[0].warnings)
    (tmp_path / "bad.xlsx").write_text("no")
    with pytest.raises(ValueError, match="not an Excel file"):
        inspect(tmp_path)


def test_cells_in_the_same_place_stay_apart(tmp_path: Path) -> None:
    write(
        tmp_path,
        B="X,Y,CD19\n1,1,7\n",
        T="X,Y,CD3\n1,1,5\n1,1,9\n2,2,5\n",
        T_active="X,Y,CD3\n1,1,9\n",
    )
    sample, warnings = load(tmp_path)
    assert sample.n_cells == 3
    assert sorted(sample.channels["CD3"].tolist()) == [5, 5, 9]
    assert sample.channels["CD3"][sample.gates[("T_active",)]].tolist() == [9]
    assert len(warnings) == 1 and "was a guess" in warnings[0]


def test_ambiguous_names_and_ignored_folders_are_reported(tmp_path: Path) -> None:
    row = "X,Y\n1,1\n"
    write(tmp_path / "S1", CD4_Ki67=row, CD4_PD1=row)
    write(tmp_path / "S2", CD8_Ki67=row, CD8_PD1=row)
    notes = [w for s in inspect(tmp_path).samples for w in s.warnings]
    assert len(notes) == 2 and "'CD4' was left out" in notes[0]
    write(tmp_path, a=row)
    assert "not the folders S1, S2" in inspect(tmp_path).samples[0].warnings[0]


def test_blank_positions_are_reported(tmp_path: Path) -> None:
    write(tmp_path, a="X,Y,CD3\n1,1,5\n,2,6\n")
    assert "1 cells have no position" in load(tmp_path)[1][0]


def test_legacy_sample_counts() -> None:
    sample, _ = load(LEGACY_2D)
    for path in LEGACY_2D.glob("*.csv"):
        rows = len(set(path.read_text().splitlines()[1:]))
        cell_type = path.stem.removeprefix("20170110 ")
        assert sample.gates[(cell_type,)].sum() == rows
    assert sample.channels["X"].min() > 0


@pytest.mark.skipif(not SAMPLE_DATA.is_dir(), reason="local sample data is not in the repository")
def test_sample_data() -> None:
    """Counts were worked out separately, by dropping duplicate rows across each folder."""
    found = inspect(SAMPLE_DATA)
    counts = {s.name: load_sample(s, found.default_options())[0].n_cells for s in found.samples}
    assert counts == {
        "C1_1": 119597,
        "C1_2": 129670,
        "C2_2": 405657,
        "C3_1a": 220135,
        "C3_1b": 136229,
        "C4_1": 174648,
        "C5_2": 238040,
    }


def imported(folder: Path, **files: str) -> tuple[Sample, list[str]]:
    folder.mkdir()
    for name, text in files.items():
        (folder / f"{name}.csv").write_text(text)
    found = csv_import.inspect(folder)
    sample, notes = csv_import.load_sample(found.samples[0], found.default_options())
    return sample, found.samples[0].warnings + notes


def test_rows_that_disagree_are_different_cells(tmp_path: Path) -> None:
    files = {"A": "X,Y,CD3\n1,2,10\n", "B": "X,Y,CD3,CD8\n1,2,90,5\n", "C": "X,Y\n7,8\n"}
    sample, notes = imported(tmp_path / "S", **files)
    assert len(sample) == 3
    np.testing.assert_equal(sample.channels["CD3"], [10, 90, np.nan])
    assert not (sample.gates[("A",)] & sample.gates[("B",)]).any()
    assert "was a guess" in " ".join(notes)
    # Listed in another order, each still finds the row that it agrees with.
    files = {
        "A": "X,Y,CD3\n1,2,10\n1,2,90\n",
        "B": "X,Y,CD3,CD8\n1,2,90,5\n1,2,10,6\n",
        "C": "X,Y\n1,2\n",
    }
    sample, _ = imported(tmp_path / "T", **files)
    assert len(sample) == 2 and sample.gates[("C",)].sum() == 1
    assert dict(zip(sample.channels["CD3"], sample.channels["CD8"], strict=True)) == {10: 6, 90: 5}


def test_different_rows_are_never_one_cell(tmp_path: Path) -> None:
    file = tmp_path / "t.csv"
    app = App(cells(X=[0, 10], Y=[0, 10], M=[np.nan, 3]))
    file.write_text("X,Y,Z,M\n0,0,0,1\n0,0,0,2\n")
    notes = app.ok("manage.add_type", file=str(file), name="New")["notes"]
    sample = app.project.samples[0]
    assert "Marked 1 existing cells and added 1 new ones" in notes[0]
    assert len(notes) == 1  # Whichever row it was, the same cells are marked.
    assert len(sample) == 3 and sample.gates[("New",)].tolist() == [True, False, True]
    assert sample.channels["M"][2] in (1, 2)

    # Two cells that the file cannot tell apart, listed once and then twice.
    app = App(cells(X=[5, 5], M=[1, 2]))
    file.write_text("X,Y,Z\n5,0,0\n")
    notes = app.ok("manage.add_type", file=str(file), name="One")["notes"]
    assert "Marked 1 existing" in notes[0] and "a guess" in " ".join(notes)
    file.write_text("X,Y,Z\n5,0,0\n5,0,0\n")
    notes = app.ok("manage.add_type", file=str(file), name="Two")["notes"]
    assert "Marked 2 existing cells and added 0 new ones" in notes[0] and len(notes) == 1


def test_a_csv_and_an_excel_file_with_one_name(tmp_path: Path) -> None:
    (tmp_path / "CD4.csv").write_text("X,Y,M\n1,2,10\n")
    pd.DataFrame({"X": [3], "Y": [4], "M": [50]}).to_excel(tmp_path / "CD4.xlsx", index=False)
    found = csv_import.inspect(tmp_path)
    assert found.cell_types == ["CD4", "CD4 (xlsx)"]
    assert "CD4.csv is already called CD4" in " ".join(found.samples[0].warnings)
    sample, _ = csv_import.load_sample(found.samples[0], found.default_options())
    assert [g.tolist() for g in sample.gates.values()] == [[True, False], [False, True]]


def test_guesses_made_when_importing_last(tmp_path: Path) -> None:
    folder = tmp_path / "S"
    folder.mkdir()
    (folder / "S_All.csv").write_text("X,Y,Z,M\n1,1,0,5\n1,1,0,6\n9,9,,7\n")
    (folder / "S_T.csv").write_text("X,Y,Z,N\n1,1,0,5\n")
    [source] = csv_import.inspect(folder).samples
    sample, notes = csv_import.load_sample(source, csv_import.inspect(folder).default_options())
    assert len(sample.warnings) == 2 and set(sample.warnings) <= {*notes}
    assert "no Z position" in sample.warnings[0] and "a guess" in sample.warnings[1]
