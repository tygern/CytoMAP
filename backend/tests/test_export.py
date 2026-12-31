"""Tables that are written to files hold what their headings say."""

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from helpers import App, T, cells, points, run_on, small, tissue, two_places

from cytomap.analyses import manage


def test_a_cell_type_and_channel_with_one_name(tmp_path: Path) -> None:
    sample = small()

    def options(text: str) -> Any:
        return lambda samples: manage.EquationOptions(samples=samples, name="New", equation=text)

    with pytest.raises(ValueError, match=r"\[CD3 \(channel\)\] .* \[CD3 \(cell type\)\]"):
        run_on(manage.equation, options("[CD3]"), sample)
    run_on(manage.equation, options("[CD3 (channel)] * 10 + [CD3 (cell type)]"), sample)
    assert sample.channels["New"].tolist() == [11, 101, 100, 10]

    everything = {
        "channels": [{"name": "CD3"}],
        "cell_types": [{"path": ["CD3"]}],
        "folder": str(tmp_path),
    }
    run_on(
        manage.export, lambda samples: manage.ExportOptions(samples=samples, **everything), sample
    )
    with (tmp_path / "S.csv").open() as file:
        assert list(csv.DictReader(file)) == [
            {"CD3": "1", "CD3 (cell type)": "1"},
            {"CD3": "10", "CD3 (cell type)": "1"},
        ]


def test_export_names_and_folders(tmp_path: Path) -> None:
    sample = small("con")
    sample.gates = {("A_B",): np.ones(4) > 0, ("A",): np.ones(4) > 0, ("A", "B"): np.eye(4)[0] > 0}
    types = [{"path": ["A_B"]}, {"path": ["A", "B"]}]
    options = {"cell_types": types, "layout": "One file per cell type"}

    def export(folder: Path | str) -> None:
        run_on(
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


@pytest.mark.parametrize("calculation", ["Corrected", "MATLAB slow"])
def test_totals_and_averages_are_named_and_right(tmp_path: Path, calculation: str) -> None:
    whole = calculation == "MATLAB slow"  # It has no way to leave out blank values.
    values = [10, 20, 30, 40] if whole else [10, 20, np.nan, np.nan]
    app = App(cells(X=[0, 1, 2, 3], M=values))
    app.ok("neighbourhoods.neighbourhoods", radius=50, calculation=calculation)
    total, average = np.nansum(values), np.nanmean(values)
    for name, equation, expected in (
        ("Plain", "[M]", total),
        ("Total", "[M (total)]", total),
        ("Average", "[M (average)]", average),
        ("Marked", "[M (channel) (average)]", average),
    ):
        app.ok("manage.equation", data="raster", name=name, equation=equation)
        assert set(points(app, name, data="raster")[0]) == {expected}, name
    for choice, heading, expected in (
        ("Total over the cells", "M (total)", total),
        ("Average over the cells", "M (average)", average),
    ):
        folder = tmp_path / heading
        folder.mkdir()
        chosen = {"channels": [{"name": n} for n in ("X", "M", "Average")]}
        app.ok("manage.export", data="raster", folder=str(folder), channel_values=choice, **chosen)
        [file] = folder.iterdir()
        table = pd.read_csv(file)
        assert list(table) == ["X", heading, "Average", "Cells per neighbourhood"]
        assert set(table[heading]) == {expected} and set(table["Average"]) == {average}
    refused = app.run("manage.equation", name="Q", equation="[M (average)]")
    assert "only one value each" in refused["message"]


def test_exported_headings_never_replace_each_other(tmp_path: Path) -> None:
    app = App(cells(X=[0, 1], M=[1, 2], gates={"M": [1, 1]}, **{"M (cell type)": [7, 8]}))
    wanted = {"channels": [{"name": "M"}, {"name": "M (cell type)"}]}
    app.ok("manage.export", cell_types=[{"path": ["M"]}], folder=str(tmp_path), **wanted)
    [file] = tmp_path.iterdir()
    table = pd.read_csv(file)
    assert list(table) == ["M", "M (cell type)", "M (cell type) (2)"]
    assert table["M (cell type)"].tolist() == [7, 8]


def test_own_channels_are_not_labelled_as_totals(tmp_path: Path) -> None:
    app = App(two_places(M=range(8)))
    app.ok("neighbourhoods.neighbourhoods", radius=20)
    table = app.project.samples[0].neighbourhoods["raster"]
    table.set_own("M", np.arange(len(table), dtype=np.float64))
    app.ok(
        "manage.export", data="raster", folder=str(tmp_path),
        channels=[{"name": "M"}], cell_types=[], include_types=False,
    )  # fmt: skip
    [file] = tmp_path.glob("*.csv")
    frame = pd.read_csv(file)
    assert "M" in frame and not [c for c in frame if c.startswith("M (")]
    np.testing.assert_array_equal(frame["M"], table.channels["M"][table.counts > 0])


def test_exporting_an_unknown_region_is_refused(tmp_path: Path) -> None:
    app = App(tissue())
    app.ok("neighbourhoods.neighbourhoods", radius=40)
    how = {"number": "Choose myself", "n_clusters": 2, "cell_types": [T], "data": "raster"}
    app.ok("neighbourhoods.cluster", name="R", **how)
    wanted = {"channels": [{"name": "CD3"}], "data": "raster", "model": "R", "regions": "7"}
    job = app.run("manage.export", folder=str(tmp_path), **wanted)
    assert job["status"] == "failed" and "no region 7" in job["message"]
