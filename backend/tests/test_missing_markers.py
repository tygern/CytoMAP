"""Samples without a marker or cell type that others have. Nothing there is not a zero."""

import numpy as np
import pytest
from helpers import App, cells, column, kinds, mixed_tissue, named, put_regions, run, table

from cytomap.core import clustering


@pytest.mark.parametrize("how", ["Fraction of maximum", "Fold change from mean"])
def test_a_marker_that_is_absent_is_blank_not_zero(how: str) -> None:
    app = App(
        cells("One", {"T": [1, 1]}, M=[0, 0], X=[0, 1]),
        cells("Two", {"T": [1, 1]}, M=[1, 3], X=[0, 1]),
    )
    options = {"cell_types": kinds("T"), "channels": named("M"), "values": how}
    result = app.ok("statistics.compare", **options)
    means = column(result["tables"][0], "Mean")
    assert means[0] is None and means[1] > 0
    assert any("M in One is 0 everywhere" in note for note in result["notes"])
    heatmap = app.ok("statistics.cell_heatmap", **options)
    assert column(heatmap["tables"][0], "M") == [None]
    # Over both samples together, 0 is a real fraction of something.
    whole = app.ok("statistics.compare", **options, normalise_per="Dataset")
    assert column(whole["tables"][0], "Mean")[0] == 0


def test_dbscan_can_use_a_marker_that_most_cells_lack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clustering, "MOST_PAIRS", 100_000)
    values = np.concatenate([np.zeros(5000), np.arange(1, 101)])[:, None]
    found = clustering.dbscan(values, 1e-8, 5)
    assert found.n_clusters == 1 and (found.labels == np.repeat([0, -1], [5000, 100])).all()


HALVED = ["Fraction of maximum", "Fold change from mean"]


def absent_in_one() -> App:
    m = [1, 1, 1, 2, 2, 2]
    types = {"V": [0] * 6, "All": [1] * 6}, {"V": [0, 0, 1, 1, 1, 1], "All": [1] * 6}
    names = ("One", "Two")
    app = App(
        *[
            cells(name, own, M=m, W=[1, 2, 3, 5, 4, 6], V=v, X=range(6))
            for name, own, v in zip(names, types, ([0] * 6, m), strict=True)
        ]
    )
    put_regions(app, np.repeat([1, 2], 3), np.repeat([1, 2], 3))
    return app


@pytest.mark.parametrize("how", HALVED)
def test_a_marker_absent_from_one_sample_does_not_halve_the_regions(how: str) -> None:
    app = absent_in_one()
    result = app.ok("regions.statistics", model="R", channels=named("V"), intensities=how)
    each = table(result, "Mean of each region in each sample")
    divide_by = 2 if how == "Fraction of maximum" else 1.5
    assert column(each, "V") == pytest.approx([None, None, 1 / divide_by, 2 / divide_by])
    means = [
        figure for figure in result["figures"] if "Region" in figure["layout"]["title"]["text"]
    ]
    drawn = [figure["data"][-1]["y"][0] for figure in means[:2]]
    assert drawn == pytest.approx([1 / divide_by, 2 / divide_by])
    assert any("V in One is 0 everywhere" in note for note in result["notes"])


@pytest.mark.parametrize("how", HALVED)
def test_a_cell_type_absent_from_one_sample_does_not_halve_the_regions(how: str) -> None:
    options = {"model": "R", "cell_types": kinds("V"), "counts": how}
    result = absent_in_one().ok("regions.statistics", **options)
    each = column(table(result, "Mean of each region in each sample"), "V")
    whole = 1 if how == "Fraction of maximum" else 2 / 3
    assert each == pytest.approx([None, None, 1 / 3 / whole, 1 / whole])
    assert any("V in One is 0 everywhere" in note for note in result["notes"])


@pytest.mark.parametrize("how", HALVED)
def test_correlations_leave_out_samples_without_a_marker(how: str) -> None:
    app = absent_in_one()
    options = {"model": "R", "channels": named("V", "W"), "intensities": how}
    alone = app.ok("statistics.correlation", samples=[1], **options)
    expected = table(alone, "Pearson")["rows"][0][2]
    pooled = app.ok("statistics.correlation", handling="All samples together", **options)
    assert table(pooled, "Pearson")["rows"][0][2] == pytest.approx(expected)
    assert table(pooled, "p-values")["rows"] == table(alone, "p-values")["rows"]
    assert any("V in One is 0 everywhere" in note for note in pooled["notes"])


@pytest.mark.parametrize(
    "method", ["Pearson", "Spearman", "Kendall", "Covariance", "Average in each region"]
)
def test_an_absent_marker_does_not_stop_the_others_being_compared(method: str) -> None:
    app = absent_in_one()
    names = named("M", "V", "W")
    options = {"model": "R", "samples": [0], "intensities": HALVED[0], "method": method}
    found = app.ok("statistics.correlation", channels=names, **options)
    without = app.ok("statistics.correlation", channels=named("M", "W"), **options)
    for full, part in zip(found["tables"], without["tables"], strict=True):
        assert column(full, "V") == [None] * len(full["rows"])
        for name in ("M", "W"):
            own = [
                v for row, v in zip(full["rows"], column(full, name), strict=True) if row[0] != "V"
            ]
            assert own == column(part, name)
    pairs = app.ok("statistics.correlation", channels=names, **options | {"method": "Pair plots"})
    assert len(pairs["figures"]) == 1


def test_pseudospace_does_not_mix_in_samples_without_a_marker() -> None:
    app = absent_in_one()
    options = {"data": "cells", "channels": named("V"), "sort_channels": named("X"), "smoothing": 1}
    result = app.ok(
        "statistics.pseudospace", layout="All samples together", intensities=HALVED[0], **options
    )
    line = [row[1] for row in result["tables"][0]["rows"]]
    assert line[::2] == [None] * 6 and line[1::2] == [0.5] * 3 + [1] * 3


def test_maps_of_a_type_that_a_sample_lacks_are_blank() -> None:
    app = absent_in_one()
    app.ok("neighbourhoods.neighbourhoods", radius=2)
    result = app.ok("simple_plots.cells_per_neighbourhood", cell_types=kinds("V"), counts=HALVED[0])
    first, second = (np.array(f["data"][0]["z"], dtype=float) for f in result["figures"])
    assert np.isnan(first).all() and np.nanmax(second) == 1
    assert any("V in One is 0 everywhere" in note for note in result["notes"])


def test_samples_without_a_cell_type() -> None:
    whole, part = mixed_tissue(1), mixed_tissue(2)
    del part.gates[("B",)]
    both = kinds("T", "B")
    result = run("statistics.cellularity", [whole, part], cell_types=both)
    row = result.tables[0].rows[1]
    assert row[2] == part.gates[("T",)].sum() and np.isnan(row[3])
    assert "No B in S2" in result.notes[0]
    for analysis in ("compare", "cell_heatmap", "binned", "tree"):
        more = {"x": "X"} if analysis == "binned" else {}
        found = run(
            f"statistics.{analysis}", [whole, part], cell_types=both, channels=named("CD3"),
            **more,
        )  # fmt: skip
        assert any("No B in S2" in note for note in found.notes)
    with pytest.raises(ValueError, match="no cell type called C"):
        run("statistics.cellularity", [whole, part], cell_types=kinds("C"))
