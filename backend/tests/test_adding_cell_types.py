"""Adding a cell type from a file, whose rows have to be matched to cells."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from helpers import App, cells, overlapping_tissue, rename, reopened, run_on, scan, small

from cytomap.analyses import manage
from cytomap.analyses.manage import match_rows
from cytomap.analyses.spatial import add_cells
from cytomap.core.neighbourhoods import raster_scan
from cytomap.core.progress import silent
from cytomap.core.sample import GateShape, Sample


def add(folder: Path, sample: Sample, text: str) -> tuple[Sample, list[str]]:
    (folder / "t.csv").write_text(text)
    app = App(sample)
    notes = app.ok("manage.add_type", file=str(folder / "t.csv"), name="New")["notes"]
    return app.project.samples[0], notes


def test_two_rows_and_two_cells_are_no_guess(tmp_path: Path) -> None:
    both = cells(X=[5, 5, 9], M=[2, 7, 1])
    sample, notes = add(tmp_path, both, "X,Y,Z,M\n5,0,0,\n5,0,0,\n")
    assert sample.gates[("New",)].tolist() == [True, True, False]
    assert notes == ["Marked 2 existing cells and added 0 new ones"]


def test_rows_that_differ_elsewhere_are_all_counted(tmp_path: Path) -> None:
    rows = "X,Y,Z,M,N\n5,0,0,,21\n5,0,0,,35\n"
    sample, notes = add(tmp_path, cells(X=[5, 5, 9], M=[2, 7, 1]), rows)
    assert sample.gates[("New",)].tolist() == [True, True, False] and len(notes) == 1

    sample, notes = add(tmp_path, cells(X=[5, 9], M=[1, 1]), rows.replace(",,", ",1,"))
    assert "Marked 1 existing cells and added 1 new ones" in notes[0]
    assert sample.gates[("New",)].tolist() == [True, False, True]


def test_one_row_and_two_cells_is_a_guess(tmp_path: Path) -> None:
    sample, notes = add(tmp_path, cells(X=[5, 5], M=[2, 7]), "X,Y,Z,M\n5,0,0,\n")
    assert sample.gates[("New",)].sum() == 1 and "a guess" in notes[1]


def test_only_a_choice_between_cells_is_a_guess(tmp_path: Path) -> None:
    rows = "X,Y,Z,M\n1,0,0,7\n1,0,0,\n"
    sample, notes = add(tmp_path, cells(X=[1, 1, 5], M=[7, 7, 9]), rows)
    assert len(notes) == 1 and not sample.warnings


def test_types_are_only_added_to_cells_that_can_be_counted(tmp_path: Path) -> None:
    def tried(sample: Sample, rows: str) -> tuple[App, dict[str, Any]]:
        (tmp_path / "t.csv").write_text(f"X,Y,Z,M\n{rows}")
        app = App(sample)
        return app, app.run("manage.add_type", file=str(tmp_path / "t.csv"), name="New")

    nan = np.nan
    refusals = [
        # The cell that this is has no depth in the sample.
        (cells(X=[0, 10, 20], Z=[nan, 10, 0], M=[1, 2, 3]), "0,0,0,1\n10,0,10,2\n"),
        # The file has cells at another depth, so the sample is not flat.
        (cells(X=[0, 1], M=[1, 2]), "5,0,,1\n6,0,5,2\n"),
        # Either of two cells would fit, whatever else is in the file.
        (cells(X=[0, 0, 8], Z=[0, 5, 9], M=[1, nan, 2]), "0,0,,1\n8,0,,2\n"),
        (cells(X=[0, 0, 8], Z=[0, 5, 9], M=[1, nan, 2]), "0,0,,1\n8,0,9,2\n"),
    ]
    for sample, rows in refusals:
        app, done = tried(sample, rows)
        assert done["status"] == "failed" and "no Z position" in done["message"], rows
        [after] = app.project.samples.values()
        assert len(after) == len(sample) and not after.gates and not after.guesses
    app, done = tried(cells(X=[0, 1], M=[1, 2]), "5,0,,1\n1,0,0,2\n")
    assert done["status"] == "done"
    assert app.project.samples[0].channels["Z"].tolist() == [0, 0, 0]


def test_matching_rows_is_as_good_as_trying_everything() -> None:
    random = np.random.default_rng(1)
    for _ in range(400):
        sizes = random.integers(1, 5, 2)
        known, given = (
            pd.DataFrame(
                {"X": random.integers(0, 2, n), "Y": 0.0}
                | {c: random.choice([1, 2, np.nan], n) for c in "ZMN"}
            )
            for n in sizes
        )
        a, b = known.to_numpy()[:, None], given.to_numpy()[None]
        blank = np.isnan(a) | np.isnan(b)
        fits = ((a == b) | blank).all(axis=2)
        exact = ((a == b) | (np.isnan(a) & np.isnan(b))).all(axis=2)

        def best(row: int, left: frozenset[int], fits: Any = fits, exact: Any = exact) -> Any:
            if row == fits.shape[1]:
                return 0, 0
            ways = [best(row + 1, left)]
            for cell in left:
                if fits[cell, row]:
                    more, same = best(row + 1, left - {cell})
                    ways.append((more + 1, same + int(exact[cell, row])))
            return max(ways)

        found, _ = match_rows(known, given)
        rows = np.flatnonzero(found >= 0)
        assert len(set(found[rows])) == len(rows) and fits[found[rows], rows].all()
        assert (len(rows), exact[found[rows], rows].sum()) == best(0, frozenset(range(sizes[0])))


def test_blank_rows_use_up_the_cells_that_others_cannot(tmp_path: Path) -> None:
    for rows in ("5,0,0,\n5,0,0,2\n", "5,0,0,2\n5,0,0,\n"):
        sample, notes = add(tmp_path, cells(X=[5, 5], M=[np.nan, 7]), f"X,Y,Z,M\n{rows}")
        assert sample.gates[("New",)].tolist() == [True, True] and len(notes) == 1


def test_a_cell_without_a_depth_is_placed_or_refused(tmp_path: Path) -> None:
    deep: dict[str, Any] = {"X": [0, 1, 1], "Z": [0, 5, 9], "M": [1, 2, 2]}
    sample, notes = add(tmp_path, cells(**deep), "X,Y,Z,M\n0,0,,1\n1,0,5,2\n")
    assert sample.gates[("New",)].tolist() == [True, True, False] and len(notes) == 1
    sample, _ = add(tmp_path, cells(**deep), "X,Y,Z,M\n1,0,,2\n1,0,,2\n")
    assert sample.gates[("New",)].tolist() == [False, True, True]
    for row in ("1,0,,2", "7,0,,1", "0,0,,9"):
        (tmp_path / "t.csv").write_text(f"X,Y,Z,M\n0,0,0,1\n{row}\n")
        app = App(cells(**deep))
        scan(app)
        failed = app.run("manage.add_type", file=str(tmp_path / "t.csv"), name="New")
        assert failed["status"] == "failed" and "no Z position" in failed["message"], row
        [sample] = app.project.samples.values()
        assert len(sample) == 3 and sample.neighbourhoods and not sample.gates
    # In a flat sample there is only one place it could be.
    sample, _ = add(tmp_path, cells(X=[0, 1], M=[1, 2]), "X,Y,Z,M\n7,0,,1\n1,0,0,2\n")
    assert sample.gates[("New",)].tolist() == [False, True, True]
    assert sample.channels["Z"].tolist() == [0, 0, 0]


def test_adding_a_cell_type_says_what_it_cannot_tell(tmp_path: Path) -> None:
    file = tmp_path / "t.csv"
    app = App(cells(X=[1, 1, 5], Y=[2, 2, 5], Z=[0, 10, 0], M=[10, 10, 3]))
    add = {"file": str(file), "name": "New"}
    file.write_text("X,Y,M\n1,2,10\n")
    refused = app.run("manage.add_type", **add)
    assert refused["status"] == "failed" and "no Z positions" in refused["message"]
    assert ("New",) not in app.project.samples[0].gates
    file.write_text("X,Y,M\n5,5,3\n")
    app.ok("manage.add_type", **add)
    assert app.project.samples[0].gates[("New",)].tolist() == [False, False, True]

    file.write_text("X,Y,Z,M,M\n8.123456789,5,0,3,4\n")
    notes = app.ok("manage.add_type", **add | {"name": "More"})["notes"]
    assert "two columns called 'M'" in " ".join(notes)
    assert app.project.samples[0].channels["X"][-1] == 8.123456789


def test_blanks_filled_during_import_still_match(tmp_path: Path) -> None:
    file = tmp_path / "t.csv"
    file.write_text("X,Y,Z,M,N\n0,0,0,,4\n1,1,0,5,4\n9,9,0,5,\n")
    # The blank M was filled with 0. The cell at 9 has another M, so it is a different one.
    app = App(cells(X=[0, 1, 9], Y=[0, 1, 9], M=[0, 5, 6], N=[4, 4, 4]))
    app.ok("manage.add_type", file=str(file), name="New")
    sample = app.project.samples[0]
    assert sample.gates[("New",)].tolist() == [True, True, False, True]


# What it changes


def test_adding_a_cell_type_updates_drawn_gates(tmp_path: Path) -> None:
    app = App(cells(X=[1, 9], Y=[1, 9]))
    box = {
        "samples": [0], "name": "Box", "x": {"name": "X"}, "y": {"name": "Y"},
        "vertices": [[0, 0], [5, 0], [5, 5], [0, 5]],
    }  # fmt: skip
    assert app.client.post("/api/gates", json=box).status_code == 200
    (tmp_path / "t.csv").write_text("X,Y,Z\n2,2,0\n")
    app.ok("manage.add_type", file=str(tmp_path / "t.csv"), name="New")
    assert app.project.samples[0].gates[("Box",)].tolist() == [True, False, True]


def test_added_cells_join_drawn_types_and_not_others() -> None:
    sample = overlapping_tissue()
    box = GateShape(("X", "Y"), [(-1, -1), (50, -1), (50, 101), (-1, 101)])
    low = GateShape(("X", "Y"), [(-1, -1), (101, -1), (101, 50), (-1, 50)])
    x, y = sample.channels["X"], sample.channels["Y"]
    sample.gates |= {("Box",): x < 50, ("Box", "Low"): (x < 50) & (y < 50)}
    sample.shapes = {("Box",): box, ("Box", "Low"): low}
    spots = {"X": np.array([10.0, 10, 80]), "Y": np.array([10.0, 80, 10]), "Z": np.zeros(3)}
    add_cells(sample, spots, ("New",))
    assert sample.gates[("Box",)][-3:].tolist() == [True, True, False]
    assert sample.gates[("Box", "Low")][-3:].tolist() == [True, False, False]
    assert not sample.gates[("T",)][-3:].any()


def test_adding_cells_from_a_file_clears_neighbourhoods(tmp_path: Path) -> None:
    sample = small()
    sample.neighbourhoods["raster"] = raster_scan(sample, 10, silent)
    (tmp_path / "a.csv").write_text("X;Y\n0;0\n99,5;3\n")

    def options(name: str) -> Any:
        return lambda s: manage.AddTypeOptions(samples=s, file=str(tmp_path / "a.csv"), name=name)

    result, _ = run_on(manage.add_type, options("Listed"), sample)
    assert sample.channels["X"].tolist() == [0, 10, 20, 30, 99.5]
    assert sample.channels["Z"][-1] == 0 and np.isnan(sample.channels["CD3"][-1])
    assert not sample.neighbourhoods
    assert "New cells have no value for CD3" in result.notes[1]
    assert "were cleared" in result.notes[2]
    result, _ = run_on(manage.add_type, options("Again"), sample)
    assert len(result.notes) == 1 and len(sample) == 5
    with pytest.raises(ValueError, match="already has"):
        run_on(manage.add_type, options("T"), sample)


# Notes about cells


def test_a_guess_is_remembered_with_the_sample(tmp_path: Path) -> None:
    text = "X,Y,Z\n10,20,0\n"
    sample, notes = add(tmp_path, cells(X=[10, 10, 30], Y=[20, 20, 20]), text)
    assert "a guess" in notes[1] and "keep it when importing" in notes[1]
    app = App(sample)
    app = reopened(app, tmp_path)
    app.client.patch(f"/api/samples/{next(iter(app.project.samples))}", json={"name": "Tumour"})
    ids = [note["id"] for note in app.client.get("/api/project").json()["notes"]]
    assert app.client.post("/api/project/notes/dismiss", json={"ids": ids}).status_code == 200
    app.ok("manage.new_sample", cell_types=[{"path": ["New"]}], name="Part")
    app.ok("manage.merge_samples", name="All")
    app = reopened(app, tmp_path)
    for each in app.client.get("/api/project").json()["samples"]:
        [warning] = each["warnings"]
        assert warning.startswith(f"{each['name']}: ") and "are New was a guess" in warning


def test_a_guess_belongs_to_its_cell_type(tmp_path: Path) -> None:
    sample, _ = add(tmp_path, cells(X=[0, 0, 20], M=[1, 2, 3]), "X,Y,Z\n0,0,0\n")
    app = App(sample)
    rename(app, [0], "New", "CD3")
    (tmp_path / "t.csv").write_text("X,Y,Z\n20,0,0\n")
    app.ok("manage.add_type", file=str(tmp_path / "t.csv"), name="New")
    app = reopened(app, tmp_path)
    [number] = app.project.samples
    [warning] = app.project.samples[number].warnings
    assert "are CD3 was a guess" in warning
    body = {"samples": [number], "path": ["CD3"]}
    assert app.client.post("/api/gates/remove", json=body).status_code == 200
    assert not app.project.samples[number].warnings


def test_cells_without_a_depth_are_counted_when_shown(tmp_path: Path) -> None:
    app = App(cells(X=[0, 1, 2], Z=[np.nan, np.nan, 0], gates={"T": [0, 1, 1]}))
    assert "2 cells have no Z position" in app.project.samples[0].warnings[0]
    app.ok("manage.new_sample", cell_types=[{"path": ["T"]}], name="Part")
    app = reopened(app, tmp_path)
    first, part = app.project.samples.values()
    assert "2 cells" in first.warnings[0] and "1 cells" in part.warnings[0]
