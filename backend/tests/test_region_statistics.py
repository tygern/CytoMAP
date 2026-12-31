"""What regions are made of, how they touch, and how common they are."""

from typing import Any

import numpy as np
import pytest
from helpers import (
    App,
    cells,
    column,
    kinds,
    mixed_tissue,
    model,
    named,
    places,
    put_regions,
    run,
    table,
)
from scipy import stats

from cytomap.core.neighbourhoods import raster_scan
from cytomap.core.progress import silent


def test_both_region_reports_name_the_same_enriched_type() -> None:
    # Region 2 is missing from the second sample, so the order of averaging matters.
    t, b = [1, 1, 1, 0, 0, 0, 0, 1], [0, 1, 0, 0, 1, 1, 1, 1]
    app = App(
        cells("One", {"T": t, "B": b}, X=range(8)), cells("Two", {"T": b, "B": t}, X=range(8))
    )
    put_regions(app, [1, 1, 1, 1, 2, 2, 2, 2], [1, 1, 1, 0, 0, 0, 0, 0])
    first = app.ok("manage.enriched", model="R")
    full = app.ok("regions.statistics", model="R", cell_types=kinds("T", "B"))
    fold = table(full, "Fold change")
    for region, best, value, *_ in first["tables"][0]["rows"]:
        own = dict(zip(column(fold, ""), column(fold, region), strict=True))
        assert value == pytest.approx(max(own.values())) == pytest.approx(own[best])
    # One: T is 3/4 and 1/4, so 1/2. Two: 1/3. Overall 5/12. Region 2 has only 1/4.
    assert column(fold, "Region 2")[0] == pytest.approx((1 / 4) / (5 / 12))
    assert any("every sample counts equally" in note for note in first["notes"])


def test_region_reports_do_not_divide_by_rounding_errors_or_negatives() -> None:
    v = np.repeat([0.1, 0.2], 3)
    channels = {"Centred": v - v.mean(), "Negative": -v, "Absent": 0 * v, "Good": v}
    app = App(cells(gates={"T": [1] * 6, "None": [0] * 6}, **channels))
    put_regions(app, np.repeat([1, 2], 3))
    result = app.ok("regions.statistics", model="R", channels=named(*channels))
    fold, fraction = table(result, "Fold change"), table(result, "Fraction of maximum")
    for row in range(3):
        assert fold["rows"][row][1:] == [None, None]
    assert fold["rows"][3][1:] == pytest.approx([2 / 3, 4 / 3])
    assert fraction["rows"][0][1:] == pytest.approx([-1, 1])
    assert fraction["rows"][1][1:] == fraction["rows"][2][1:] == [None, None]
    assert fraction["rows"][3][1:] == pytest.approx([0.5, 1])
    notes = " ".join(result["notes"])
    assert "Fold change is blank for Centred, Negative, Absent," in notes
    assert "Fraction of maximum is blank for Negative, Absent," in notes
    enriched = app.ok("manage.enriched", model="R")
    assert any("blank for None," in note for note in enriched["notes"])


def test_averages_that_are_only_rounding_errors_are_not_compared() -> None:
    # Each region averages to about 0, so only the size of the rows shows that this is rounding.
    values = np.array([0.1, 0.2, -0.3, 0.7, -0.1, -0.6])
    app = App(cells(M=values))
    put_regions(app, np.repeat([1, 2], 3))
    result = app.ok("regions.statistics", model="R", channels=named("M"))
    assert table(result, "Fold change")["rows"][0][1:] == [None, None]
    assert table(result, "Fraction of maximum")["rows"][0][1:] == [None, None]


@pytest.mark.parametrize(
    ("settings", "label", "blank"),
    [
        ({"channels": named("A"), "intensities": "Standardised"}, "Standardised", False),
        ({"channels": named("A"), "intensities": "Sum"}, "log(Sum)", False),
        ({"channels": named("Low"), "intensities": "Sum"}, "log(Sum)", True),
    ],
)
def test_region_heatmaps_name_the_scale_they_use(
    settings: dict[str, Any], label: str, blank: bool
) -> None:
    app = App(cells(A=[1, 2, 3, 4], Low=[-1, 1, 2, 3]))
    put_regions(app, [1, 1, 2, 2])
    result = app.ok("regions.heatmap", model="R", **settings)
    trace = result["figures"][0]["data"][0]
    assert trace["colorbar"]["title"]["text"] == label
    assert (None in trace["z"][0]) == blank
    assert any("below 0 are blank" in note for note in result["notes"]) == blank
    assert ("zmin" in trace) and (label != "Standardised" or trace["zmin"] == -trace["zmax"])


def test_channel_heatmaps_keep_negative_standardised_values() -> None:
    sample = cells(gates={"T": [1, 1, 0, 0], "B": [0, 0, 1, 1]}, A=[1, 2, 3, 4])
    options = {"cell_types": kinds("T", "B"), "channels": named("A"), "values": "Standardised"}
    result = App(sample).ok("statistics.cell_heatmap", scale="Log", **options)
    z = [row[0] for row in result["figures"][0]["data"][0]["z"]]
    assert z[0] < 0 < z[1] and z[0] == pytest.approx(-z[1])
    assert any("log scale was not used" in note for note in result["notes"])


def test_channel_heatmap_says_what_was_left_out() -> None:
    first, second = mixed_tissue(1), mixed_tissue(2)
    first.labels["M"] = np.where(first.gates[("T",)], 1, 0).astype(np.int32)
    more = {"model": "M", "channels": named("CD3")}
    result = run("statistics.cell_heatmap", [first, second], model(1), **more)
    assert len(result.figures) == 1 and "S2" in result.notes[0]
    result = run("statistics.cell_heatmap", [first], cell_types=kinds("T"), channels=named("CD3"))
    assert result.tables[0].columns[1] == "% of the chosen cells"


def test_cells_outside_every_region() -> None:
    first, second = mixed_tissue(1), mixed_tissue(2)
    first.labels["M"] = np.where(first.channels["X"] < 100, 1, 0).astype(np.int32)
    more = {"model": "M", "regions": "0", "cell_types": kinds("T")}
    result = run("statistics.cells_in_regions", [first, second], model(1), **more)
    assert "Outside every region" in result.figures[0]["layout"]["title"]["text"]
    assert "S2" in result.notes[0]
    outside = first.gates[("T",)] & (first.channels["X"] >= 100)
    assert result.tables[0].rows[0][4] == outside.sum()
    with pytest.raises(ValueError, match="no region 7"):
        run("statistics.cells_in_regions", [first], model(1), **{**more, "regions": "7"})


def test_region_averages_leave_out_empty_neighbourhoods() -> None:
    sample = mixed_tissue(n=60)
    table = raster_scan(sample, 20, silent)
    sample.neighbourhoods["raster"] = table
    table.labels["M"] = np.ones(len(table), dtype=np.int32)
    assert (table.counts == 0).any()
    result = run(
        "regions.statistics", [sample], model(1, "raster"), model="M", channels=named("CD3")
    )
    used = table.counts > 0
    expected = (table.channels["CD3"][used] / table.counts[used]).mean()
    np.testing.assert_allclose(result.tables[-1].rows[0][2], expected)


def test_region_heatmap_rows_can_be_arranged() -> None:
    sample = mixed_tissue()
    sample.labels["M"] = np.ones(len(sample), dtype=np.int32)
    result = run(
        "regions.heatmap", [sample], model(1), model="M", cell_types=kinds("T", "B"),
        channels=named("CD3"), row_order="3, 1", scale="Linear", intensities="Sum",
    )  # fmt: skip
    figure = result.figures[0]
    assert figure["layout"]["yaxis"]["ticktext"] == ["CD3", "T", "B"]
    np.testing.assert_allclose(figure["data"][0]["z"][0], sample.channels["CD3"])


# Interactions


@pytest.mark.parametrize(("dimensions", "together"), [(2, True), (3, False)])
def test_whole_depth_columns_are_neighbours_whatever_their_depth(
    dimensions: int, together: bool
) -> None:
    sample = cells(X=[0, 1])
    sample.neighbourhoods["raster"] = places([[0, 0, 0], [1, 0, 90]], dimensions)
    app = App(sample)
    put_regions(app, [1, 2], data="raster")
    found = table(app.ok("regions.interactions", model="R"), "(%)")
    assert column(found, "Region 1") == ([0, 100] if together else [None, None])


def test_isolated_neighbourhoods_do_not_dilute_interactions() -> None:
    sample = cells(X=[0, 1])
    # Region 1 has a pair and two far away. Region 3 is only ever alone.
    points = [[0, 0, 0], [1, 0, 0], [50, 0, 0], [90, 0, 0], [200, 0, 0]]
    sample.neighbourhoods["raster"] = places(points)
    app = App(sample)
    put_regions(app, [1, 2, 1, 1, 3], data="raster")
    result = app.ok("regions.interactions", model="R")
    shares = table(result, "(%)")
    assert column(shares, "Region 1") == [0, 100, 0]
    assert column(shares, "Region 3") == [None, None, None]
    assert table(result, "neighbourhoods used")["rows"] == [
        ["Region 1", 3, 1, 2],
        ["Region 2", 1, 1, 0],
        ["Region 3", 1, 0, 1],
    ]
    assert any("left out 3 of 5" in note for note in result["notes"])


# Prevalence


def test_prevalence_says_which_rows_it_is_a_percentage_of() -> None:
    sample = cells(X=[0, 1])
    sample.neighbourhoods["raster"] = places(np.zeros((6, 3)))
    sample.neighbourhoods["raster"].counts[:] = [1, 1, 1, 1, 0, 0]
    app = App(sample)
    put_regions(app, [1, 2, 2, 0, 0, 0], data="raster")
    for analysis in ("regions.statistics", "statistics.prevalence"):
        more = {"channels": named("X")} if analysis.startswith("regions") else {}
        result = app.ok(analysis, model="R", **more)
        found = table(result, "Prevalence (% of assigned rows)")
        assert found["rows"][0][-5:] == pytest.approx([100 / 3, 200 / 3, 3, 4, 6])
        assert found["columns"][-3:] == ["Assigned rows", "Rows with cells", "All rows"]
        assert any("S 3 of 6" in note for note in result["notes"])
        assert '% of rows"' not in str(result).replace("'", '"')


def test_equal_prevalence_has_no_correlation() -> None:
    each = [(1, 10, 1), (1, 1, 10), (2, 8, 2)]
    app = App(*[cells(f"S{i}", X=range(12)) for i in range(3)])
    put_regions(app, *[np.repeat([1, 2, 3], m) for m in each])
    for i, sample in enumerate(app.project.samples.values()):
        sample.annotation = i + 1.0
    result = app.ok("statistics.prevalence", model="R", divide_by="1-3")
    rows = {row[0]: row for row in table(result, "Correlation")["rows"]}
    together = "Region 1, Region 2, Region 3"
    for title in (together, f"({together}) ÷ ({together})"):
        assert rows[title][2:] == [None, None, None]
    assert rows["Region 1"][2] is not None


def test_prevalence_leaves_out_samples_without_regions_or_values() -> None:
    samples = [mixed_tissue(i, 1000) for i in range(6)]
    share = [40, 38, 41, 39, 0, 90]
    value: list[float | None] = [1, 2, 3, 5, 9, None]
    for sample, percent, own in zip(samples, share, value, strict=True):
        sample.labels["M"] = np.where(np.arange(1000) < 10 * percent, 1, 2).astype(np.int32)
        sample.annotation = own
    samples[4].labels["M"][:] = 0
    result = run("statistics.prevalence", samples, model(2), model="M", regions="1")
    [[_, n, r, _, p]] = result.tables[0].rows
    expected = stats.pearsonr([1, 2, 3, 5], share[:4])
    assert n == 4
    np.testing.assert_allclose([r, p], [expected.statistic, expected.pvalue])
    notes = " ".join(result.notes)
    assert "S4" in notes and "S5" in notes
    for option in ("regions", "divide_by"):
        with pytest.raises(ValueError, match="no region 9"):
            run("statistics.prevalence", samples, model(2), model="M", **{option: "9"})
