"""Faults that a second review found in the statistics, region reports and everyday plots."""

import itertools
import math
from typing import Any

import numpy as np
import pytest
from scipy import stats
from sklearn.cluster import DBSCAN
from test_out_of_date import App

from cytomap.analyses import plots
from cytomap.analyses.base import CellType
from cytomap.analyses.common import cell_type_groups
from cytomap.analyses.statistics import smooth_rows
from cytomap.core import clustering
from cytomap.core.model import Model
from cytomap.core.sample import Neighbourhoods, Sample


def cells(name: str = "S", gates: dict[Any, Any] | None = None, **channels: Any) -> Sample:
    n = len(next(iter(channels.values())))
    every = {axis: np.zeros(n) for axis in "XYZ"} | channels
    found = {(k,) if isinstance(k, str) else k: v for k, v in (gates or {}).items()}
    return Sample(
        name=name,
        channels={k: np.asarray(v, dtype=float) for k, v in every.items()},
        gates={k: np.asarray(v, dtype=np.bool_) for k, v in found.items()},
    )


def scan(points: Any, dimensions: Any = 2, radius: float = 2, **more: Any) -> Neighbourhoods:
    points = np.asarray(points, dtype=float)
    return Neighbourhoods(
        channels=dict(zip("XYZ", points.T, strict=True)),
        counts=np.ones(len(points), dtype=np.int64),
        radius=radius,
        dimensions=dimensions,
        **more,
    )


def divide(app: App, *labels: Any, data: Any = "cells", n: int | None = None) -> None:
    """Put regions in place without clustering, so that the answers are known."""
    n = n or max(int(np.max(own)) for own in labels)
    app.project.models["R"] = Model(
        name="R", data=data, algorithm="Drawn", options={}, n_clusters=n,
        colours=["#112233"] * n, names=[f"Region {i + 1}" for i in range(n)],
    )  # fmt: skip
    for sample, own in zip(app.project.samples.values(), labels, strict=True):
        sample.table(data).labels["R"] = np.asarray(own, dtype=np.int32)


def table(result: dict[str, Any], title: str) -> dict[str, Any]:
    return next(t for t in result["tables"] if title in t["title"])


def column(found: dict[str, Any], name: str) -> list[Any]:
    return [row[found["columns"].index(name)] for row in found["rows"]]


def named(*names: str) -> list[dict[str, Any]]:
    return [{"name": name} for name in names]


def kinds(*names: str) -> list[dict[str, Any]]:
    return [{"path": name.split("/")} for name in names]


# Correlation


def two_populations() -> tuple[Sample, np.ndarray]:
    random = np.random.default_rng(0)
    a = np.concatenate([random.normal(0, 1, 2000), random.normal(50, 1, 100)])
    b = np.concatenate([random.normal(0, 1, 2000), random.normal(50, 1, 100)])
    return cells(A=a, B=b), np.repeat([0, 1], [2000, 100])


def test_a_confidence_ellipse_describes_only_the_chosen_region() -> None:
    sample, labels = two_populations()
    app = App(sample)
    divide(app, labels)
    options = {"model": "R", "channels": named("A", "B"), "intensities": "Sum", "middle": 0.95}
    result = app.ok("statistics.correlation", **options)
    own = np.column_stack([sample.channels["A"], sample.channels["B"]])[labels == 1]
    inverse = np.linalg.inv(np.cov(own, rowvar=False))
    apart = own - own.mean(axis=0)
    kept = np.einsum("ij,jk,ik->i", apart, inverse, apart) <= stats.chi2.ppf(0.95, 2)
    assert 85 < kept.sum() < 100
    expected = np.corrcoef(own[kept], rowvar=False)[0, 1]
    assert table(result, ": Pearson")["rows"][0][2] == pytest.approx(expected)
    assert any(f"kept {kept.sum()} of 100 rows" in note for note in result["notes"])


def test_a_repeated_channel_does_not_widen_the_ellipse() -> None:
    random = np.random.default_rng(1)
    a = random.normal(5, 2, 500)
    app = App(cells(A=a, Twice=2 * a))
    divide(app, np.ones(500))
    options = {"model": "R", "intensities": "Sum", "middle": 0.95, "method": "Covariance"}
    alone = app.ok("statistics.correlation", channels=named("A"), **options)
    both = app.ok("statistics.correlation", channels=named("A", "Twice"), **options)
    assert alone["tables"][0]["rows"][0][1] == pytest.approx(both["tables"][0]["rows"][0][1])


def test_undefined_values_outside_the_region_are_not_reported_for_it() -> None:
    app = App(cells(A=[1, 2, 3, 5, np.nan], B=[2, 1, 4, 3, 1]))
    divide(app, [1, 1, 1, 1, 0])
    result = app.ok("statistics.correlation", model="R", channels=named("A", "B"))
    assert not any("undefined" in note for note in result["notes"])


def spearman(x: Any, y: Any, method: str = "Spearman") -> tuple[float, dict[str, Any]]:
    app = App(cells(P=x, Q=y))
    divide(app, np.ones(len(x)))
    result = app.ok("statistics.correlation", model="R", channels=named("P", "Q"), method=method)
    return table(result, "p-values")["rows"][0][2], result


@pytest.mark.parametrize("method", ["Spearman", "Kendall"])
@pytest.mark.parametrize(
    ("x", "y"),
    [
        ([1, 2, 3, 4], [1, 4, 9, 16]),
        ([1, 1, 2, 3, 3, 4], [2, 1, 3, 3, 5, 5]),
        ([0, 0, 0, 1, 2, 2, 5], [3, 1, 1, 1, 0, 0, 2]),
    ],
)
def test_small_groups_have_exact_p_values(x: list[float], y: list[float], method: str) -> None:
    def strength(order: Any) -> float:
        test = stats.spearmanr if method == "Spearman" else stats.kendalltau
        return abs(float(test(x, order)[0]))

    observed = strength(y) - 1e-9
    every = [strength(order) >= observed for order in itertools.permutations(y)]
    chance, result = spearman(x, y, method)
    assert chance == pytest.approx(np.mean(every))
    assert table(result, "p-values")["title"].endswith("(exact)")


def test_larger_groups_say_that_p_values_are_approximate() -> None:
    random = np.random.default_rng(0)
    x, y = random.random((2, 40))
    chance, result = spearman(x, y)
    assert chance == pytest.approx(stats.spearmanr(x, y).pvalue)
    assert table(result, "p-values")["title"].endswith("(approximate)")
    assert any("exact for up to 9 rows" in note for note in result["notes"])
    # A column without any variation has no correlation, so it has no p-value either.
    assert spearman([1, 2, 3, 4], [5, 5, 5, 5])[0] is None


# Regions


def test_both_region_reports_name_the_same_enriched_type() -> None:
    # Region 2 is missing from the second sample, so the order of averaging matters.
    t, b = [1, 1, 1, 0, 0, 0, 0, 1], [0, 1, 0, 0, 1, 1, 1, 1]
    app = App(
        cells("One", {"T": t, "B": b}, X=range(8)), cells("Two", {"T": b, "B": t}, X=range(8))
    )
    divide(app, [1, 1, 1, 1, 2, 2, 2, 2], [1, 1, 1, 0, 0, 0, 0, 0])
    first = app.ok("manage.enriched", model="R")
    full = app.ok("regions.statistics", model="R", cell_types=kinds("T", "B"))
    fold = table(full, "Fold change")
    for region, best, value, *_ in first["tables"][0]["rows"]:
        own = dict(zip(column(fold, ""), column(fold, region), strict=True))
        assert value == pytest.approx(max(own.values())) == pytest.approx(own[best])
    # One: T is 3/4 and 1/4, so 1/2. Two: 1/3. Overall 5/12. Region 2 has only 1/4.
    assert column(fold, "Region 2")[0] == pytest.approx((1 / 4) / (5 / 12))
    assert any("every sample counts equally" in note for note in first["notes"])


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
    divide(app, [1, 1, 2, 2])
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


@pytest.mark.parametrize(("dimensions", "together"), [(2, True), (3, False)])
def test_whole_depth_columns_are_neighbours_whatever_their_depth(
    dimensions: int, together: bool
) -> None:
    sample = cells(X=[0, 1])
    sample.neighbourhoods["raster"] = scan([[0, 0, 0], [1, 0, 90]], dimensions)
    app = App(sample)
    divide(app, [1, 2], data="raster")
    found = table(app.ok("regions.interactions", model="R"), "(%)")
    assert column(found, "Region 1") == ([0, 100] if together else [None, None])


def test_isolated_neighbourhoods_do_not_dilute_interactions() -> None:
    sample = cells(X=[0, 1])
    # Region 1 has a pair and two far away. Region 3 is only ever alone.
    points = [[0, 0, 0], [1, 0, 0], [50, 0, 0], [90, 0, 0], [200, 0, 0]]
    sample.neighbourhoods["raster"] = scan(points)
    app = App(sample)
    divide(app, [1, 2, 1, 1, 3], data="raster")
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
    sample.neighbourhoods["raster"] = scan(np.zeros((6, 3)))
    sample.neighbourhoods["raster"].counts[:] = [1, 1, 1, 1, 0, 0]
    app = App(sample)
    divide(app, [1, 2, 2, 0, 0, 0], data="raster")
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
    divide(app, *[np.repeat([1, 2, 3], m) for m in each])
    for i, sample in enumerate(app.project.samples.values()):
        sample.annotation = i + 1.0
    result = app.ok("statistics.prevalence", model="R", divide_by="1-3")
    rows = {row[0]: row for row in table(result, "Correlation")["rows"]}
    together = "Region 1, Region 2, Region 3"
    for title in (together, f"({together}) ÷ ({together})"):
        assert rows[title][2:] == [None, None, None]
    assert rows["Region 1"][2] is not None


# Pseudospace


def pseudospace(values: list[Any], **more: Any) -> list[Any]:
    sample = cells(gates={"T": np.arange(len(values)) % 2}, M=values, Order=range(len(values)))
    options = {"data": "cells", "sort_channels": named("Order"), "intensities": "Sum"}
    result = App(sample).ok("statistics.pseudospace", **options, **more)
    return [row[1] for row in result["tables"][0]["rows"]]


@pytest.mark.parametrize("how", ["Fraction of maximum", "Fold change from mean"])
def test_pseudospace_leaves_out_samples_that_lack_what_it_is_arranged_by(how: str) -> None:
    up = [1.0, 2, 3, 4, 5]
    app = App(cells("One", M=up[::-1], V=[0] * 5, X=up), cells("Two", M=up, V=up, X=up))
    options = {"channels": named("M"), "sort_channels": named("V"), "smoothing": 1, "data": "cells"}
    result = app.ok(
        "statistics.pseudospace", intensities=how, layout="All samples together", **options
    )
    line = column(result["tables"][0], "M")
    assert line == sorted(line) and len(line) == 5
    assert any("left out 5 cells without a value" in note for note in result["notes"])


def test_a_slow_scan_does_not_treat_missing_measurements_as_zero() -> None:
    app = App(cells(gates={"All": [1] * 4}, X=[0, 1, 2, 50], M=[2, math.nan, 6, math.nan]))
    settings = {"method": "Centred on cells", "calculation": "MATLAB slow"}
    app.ok("neighbourhoods.neighbourhoods", radius=5, **settings)
    for how in ("Fraction of maximum", "Average per cell"):
        app.ok(
            "neighbourhoods.cluster", name="R", replace=True, data="cell",
            channels=named("M"), intensities=how, n_clusters=1,
        )  # fmt: skip
        hoods = app.project.samples[0].neighbourhoods["cell"]
        assert hoods.labels["R"].tolist() == [1, 1, 1, 0]


@pytest.mark.parametrize("scale", ["Linear", "Log"])
def test_pseudospace_leaves_unmeasured_stretches_blank(scale: str) -> None:
    line = pseudospace([2, *[None] * 5, 2], channels=named("M"), smoothing=3, scale=scale)
    assert line[2:5] == [None] * 3
    assert [line[i] for i in (0, 1, 5, 6)] == pytest.approx([1] * 4)


def test_smoothing_does_not_leak_into_far_away_blanks() -> None:
    values = np.concatenate([np.random.default_rng(0).random(3000) * 1e6, np.full(500, np.nan)])
    smooth = smooth_rows(values, 101)
    assert np.isnan(smooth[3050:]).all() and np.isfinite(smooth[:3049]).all()


def test_pseudospace_keeps_cells_that_are_not_of_the_type_or_measure_nothing() -> None:
    line = pseudospace([5] * 6, cell_types=kinds("T"), smoothing=1)
    assert line == [0, 1, 0, 1, 0, 1]
    assert pseudospace([0, 4, 0, 2], channels=named("M"), smoothing=1) == [0, 1, 0, 0.5]


def test_pseudospace_leaves_out_neighbourhoods_only_if_they_have_no_cells() -> None:
    sample = cells(gates={"T": [1, 0, 0]}, X=[0, 100, 100])
    hoods = scan([[0, 0, 0], [100, 0, 0], [50, 0, 0]])
    hoods.counts[:] = [1, 2, 0]
    hoods.gates[("T",)] = np.array([1, 0, 0])
    sample.neighbourhoods["raster"] = hoods
    options = {"cell_types": kinds("T"), "sort_channels": named("X"), "smoothing": 1}
    result = App(sample).ok("statistics.pseudospace", **options)
    assert [row[1] for row in result["tables"][0]["rows"]] == [1, 0]
    assert any("1 neighbourhoods without any cells" in note for note in result["notes"])


@pytest.mark.parametrize("scan", ["Corrected", "MATLAB fast", "MATLAB slow"])
def test_pseudospace_does_not_depend_on_the_empty_space_between_cells(scan: str) -> None:
    lines = []
    for far in (4, 19, 200):
        app = App(cells(gates={"T": [1] * 4}, X=[0, 1, far, far + 1], M=[1, 1, 4, 4]))
        app.ok("neighbourhoods.neighbourhoods", radius=2, calculation=scan)
        options = {"data": "raster", "sort_channels": named("X"), "smoothing": 1}
        lines.append([
            column(app.ok("statistics.pseudospace", **options, **shown)["tables"][0], name)
            for name, shown in (
                ("T", {"cell_types": kinds("T"), "counts": "Standardised"}),
                ("M", {"channels": named("M"), "intensities": "Standardised"}),
            )
        ])  # fmt: skip
    assert len(lines[0][0]) == 6 and len(set(lines[0][0])) == 2
    for line in lines[1:]:
        np.testing.assert_allclose(line, lines[0])


@pytest.mark.parametrize("place", [0, 1000, 2000, 3000, 4000])
def test_an_outlier_does_not_join_groups_wherever_it_is_listed(place: int) -> None:
    values = np.insert(np.repeat([0.0, 1], 2000), place, 100)[:, None] / 100
    found = clustering.dbscan(values, 0, 10)
    assert np.unique(found.labels, return_counts=True)[1].tolist() == [1, 2000, 2000]


def test_pseudospace_does_not_put_standardised_values_on_a_log_scale() -> None:
    line = pseudospace([1, 2, 3, 4], channels=named("M"), smoothing=1, scale="Log")
    assert line[-1] == 1 and line[0] == pytest.approx(math.log(2) / math.log(5))
    sample = cells(M=[1, 2, 3, 4], Order=range(4))
    options = {"data": "cells", "sort_channels": named("Order"), "channels": named("M")}
    result = App(sample).ok(
        "statistics.pseudospace", **options, intensities="Standardised", scale="Log", smoothing=1
    )
    assert result["tables"][0]["rows"][0][1] == pytest.approx(-1)


# Everyday plots


def test_a_running_total_is_the_total() -> None:
    result = App(cells(A=[3, 1, 2], M=[10, 20, 30])).ok(
        "simple_plots.trend", x="A", y="M", method="Running total"
    )
    assert column(result["tables"][0], "Running total of M") == [20, 50, 60]
    figure = result["figures"][0]
    dots, line = figure["data"]
    assert dots["yaxis"] == "y2" and "yaxis" not in line
    assert figure["layout"]["yaxis"]["title"]["text"] == "Running total of M"
    assert figure["layout"]["yaxis2"]["title"]["text"] == "M"


def test_embedding_positions_are_not_divided_by_the_number_of_cells() -> None:
    random = np.random.default_rng(0)
    x, y = random.uniform(0, 50, (2, 200))
    sample = cells(X=x, Y=y, A=random.random(200), B=random.random(200))
    app = App(sample)
    app.ok("neighbourhoods.neighbourhoods", radius=10, method="Centred on cells")
    options = {"data": "cell", "channels": named("A", "B"), "method": "Principal components"}
    app.ok("embeddings.reduce", name="P", **options)
    hoods = sample.neighbourhoods["cell"]
    assert hoods.counts.max() > 5
    np.testing.assert_array_equal(hoods.average("P 1"), hoods.channels["P 1"])
    result = app.ok("simple_plots.trend", data="cell", x="P 1", y="P 2", window=2)
    drawn = [row[0] for row in result["tables"][0]["rows"]]
    np.testing.assert_allclose(drawn, np.sort(hoods.channels["P 1"]))


def test_boxes_and_tables_have_the_same_quartiles() -> None:
    values = [1, 2, 4, 8, 16, 32, 64, 128, 512]
    sample = cells(gates={"T": np.ones(9)}, M=values)
    result = App(sample).ok("statistics.compare", cell_types=kinds("T"), channels=named("M"))
    box = result["figures"][0]["data"][0]
    summary = result["tables"][0]
    shown = [column(summary, name)[0] for name in ("25%", "Median", "75%")]
    assert [box["q1"][0], box["median"][0], box["q3"][0]] == shown
    assert shown == plots.quartiles(np.array(values, dtype=float)) == [3.5, 16, 80]
    assert any("Hazen" in note for note in result["notes"])


# Cellularity and names


def test_overlapping_types_are_not_stacked() -> None:
    sample = cells(gates={"T": [1, 1, 1, 0], "B": [0, 0, 0, 1], "Active": [0, 1, 1, 1]}, X=range(4))
    app = App(sample)
    more = {"show": "Percentage of cells", "percent_of": "All cells"}
    options = {"heatmap": False, "stacked": True, **more}
    apart = app.ok("statistics.cellularity", cell_types=kinds("T", "B"), **options)
    assert apart["figures"][0]["layout"]["barmode"] == "stack" and not apart["notes"]
    mixed = app.ok("statistics.cellularity", cell_types=kinds("T", "B", "Active"), **options)
    assert mixed["figures"][0]["layout"]["barmode"] == "group"
    assert any("3 cells are of more than one" in note for note in mixed["notes"])


def test_percentages_of_different_wholes_are_not_stacked() -> None:
    gates = {"T": [1, 1, 0, 0], ("T", "On"): [1, 0, 0, 0], "B": [0, 0, 1, 1]}
    app = App(cells(gates=gates | {("B", "On"): [0, 0, 1, 1]}, X=range(4)))
    options = {"heatmap": False, "stacked": True, "cell_types": kinds("T/On", "B/On")}
    parents = {"show": "Percentage of cells", "percent_of": "Parent cell type"}
    for more in (parents, {"divide_by": "Mean of samples"}):
        result = app.ok("statistics.cellularity", **options, **more)
        assert result["figures"][0]["layout"]["barmode"] == "group"
    assert app.ok("statistics.cellularity", **options)["figures"][0]["layout"]["barmode"] == "stack"


def test_imaged_size_uses_the_scale_of_the_positions() -> None:
    sample = cells(gates={"T": np.ones(4)}, X=[0, 1, 0, 1], Y=[0, 0, 1, 1])
    app = App(sample)
    options = {"cell_types": kinds("T"), "divide_by": "Imaged area or volume"}
    small = app.ok("statistics.cellularity", **options)
    assert any("millimetres" in note for note in small["notes"])
    sample.microns = 1000
    result = app.ok("statistics.cellularity", **options)
    assert result["tables"][0]["rows"][0][2] == pytest.approx(4)
    assert table(result, "Imaged size")["rows"][0][1] == pytest.approx(1)
    assert not any("millimetres" in note for note in result["notes"])


def test_types_with_the_same_last_name_are_told_apart() -> None:
    gates = {"T": [1, 1, 0, 0], ("T", "On"): [1, 1, 0, 0], ("B", "On"): [0, 0, 1, 1]}
    sample = cells(gates=gates | {"B": [0, 0, 1, 1]}, M=[1, 2, 3, 4])
    options = {"cell_types": kinds("T/On", "B/On"), "channels": named("M")}
    result = App(sample).ok("statistics.compare", **options)
    assert column(result["tables"][0], "Cell type") == ["T/On", "B/On"]
    paths = [("T", "On"), ("B", "On"), ("B", "Off")]
    grouped = cell_type_groups([CellType(path=list(p), group=1) for p in paths])
    assert grouped[0][0] == "T/On and B/On and Off"


# Checks of the fixes


def test_region_reports_do_not_divide_by_rounding_errors_or_negatives() -> None:
    v = np.repeat([0.1, 0.2], 3)
    channels = {"Centred": v - v.mean(), "Negative": -v, "Absent": 0 * v, "Good": v}
    app = App(cells(gates={"T": [1] * 6, "None": [0] * 6}, **channels))
    divide(app, np.repeat([1, 2], 3))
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
    divide(app, np.repeat([1, 2], 3))
    result = app.ok("regions.statistics", model="R", channels=named("M"))
    assert table(result, "Fold change")["rows"][0][1:] == [None, None]
    assert table(result, "Fraction of maximum")["rows"][0][1:] == [None, None]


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


def test_positivity_is_not_put_on_a_log_scale() -> None:
    sample = cells(gates={"T": [1] * 5 + [0] * 5, "B": [0] * 5 + [1] * 5}, V=[0] * 4 + [2] * 6)
    options = {"cell_types": kinds("T", "B"), "channels": named("V"), "values": "More than 1"}
    app = App(sample)
    result = app.ok("statistics.cell_heatmap", scale="Log", **options)
    assert column(result["tables"][0], "V") == pytest.approx([0.2, 1])
    assert any("log scale was not used" in note for note in result["notes"])
    divide(app, np.repeat([1, 2], 5))
    regions = app.ok(
        "regions.heatmap", model="R", cell_types=kinds("T"), counts="Present or absent"
    )
    trace = regions["figures"][0]["data"][0]
    assert trace["colorbar"]["title"]["text"] == "Present or absent" and None not in trace["z"][0]


@pytest.mark.parametrize("seed", range(8))
def test_dbscan_with_many_identical_rows_matches_scikit_learn(seed: int) -> None:
    random = np.random.default_rng(seed)
    rows = random.integers(-8, 9, (600, 1 + seed % 3)) * 0.5
    rows[random.random(600) < 0.4] = 0
    rows[random.random(600) < 0.1] *= -1  # Makes some zeros negative.
    for reach, points in ((0.4, 5), (0.5, 12), (0.8, 30)):
        expected = DBSCAN(eps=reach, min_samples=points).fit(rows)
        if expected.labels_.max() < 0:
            continue
        found = clustering.dbscan(rows, reach, points)
        core = expected.core_sample_indices_
        np.testing.assert_array_equal(found.labels[core], expected.labels_[core])
        np.testing.assert_array_equal(found.labels, expected.labels_)


def test_dbscan_can_use_a_marker_that_most_cells_lack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clustering, "MOST_PAIRS", 100_000)
    values = np.concatenate([np.zeros(5000), np.arange(1, 101)])[:, None]
    found = clustering.dbscan(values, 1e-8, 5)
    assert found.n_clusters == 1 and (found.labels == np.repeat([0, -1], [5000, 100])).all()


def embedded() -> tuple[App, Sample, dict[str, Any]]:
    random = np.random.default_rng(0)
    x, y, a, b = random.random((4, 150)) * 40
    sample = cells(X=x, Y=y, A=a, B=b)
    app = App(sample)
    app.ok("neighbourhoods.neighbourhoods", radius=10)
    app.ok("neighbourhoods.neighbourhoods", radius=10, method="Centred on cells")
    return app, sample, {"channels": named("A", "B"), "method": "Principal components", "name": "P"}


@pytest.mark.parametrize(
    ("first", "second", "clash"),
    [
        ("cells", "raster", "channel of the cells"),
        ("raster", "cells", "neighbourhoods"),
        ("raster", "cell", "neighbourhoods"),
    ],
)
def test_embeddings_do_not_share_a_name(first: str, second: str, clash: str) -> None:
    app, sample, options = embedded()
    app.ok("embeddings.reduce", data=first, **options)
    kept = sample.table(first).channels["P 1"].copy()  # type: ignore[arg-type]
    refused = app.run("embeddings.reduce", data=second, **options)
    assert refused["status"] == "failed"
    assert "P 1" in refused["message"] and clash in refused["message"]
    np.testing.assert_array_equal(sample.table(first).channels["P 1"], kept)  # type: ignore[arg-type]
    app.ok("embeddings.reduce", data=first, **options)  # The same analysis can run again.


@pytest.mark.parametrize("data", ["cells", "raster"])
def test_embeddings_check_both_names_before_saving_either(data: Any) -> None:
    app, sample, options = embedded()
    sample.neighbourhoods["cell"].labels["P 2"] = np.ones(150, dtype=np.int32)
    refused = app.run("embeddings.reduce", data=data, **options)
    assert refused["status"] == "failed" and "P 2 for regions" in refused["message"]
    assert "P 1" not in sample.table(data).channels


# Ties at the limit, and markers that a sample lacks


def direct(rows: np.ndarray, reach: float, points: int) -> np.ndarray:
    """scikit-learn's DBSCAN, given every distance, without what only rounding could have added."""
    reach += 1e-9 * reach + 4 * np.finfo(float).eps * abs(rows).max()
    apart = np.sqrt(((rows[:, None] - rows[None]) ** 2).sum(axis=-1))
    found = DBSCAN(eps=reach, min_samples=points, metric="precomputed").fit(apart)
    return np.asarray(found.labels_)


def same_clusters(rows: np.ndarray, reach: float, points: int, expected: np.ndarray) -> None:
    if expected.max() < 0:
        with pytest.raises(ValueError, match="no clusters"):
            clustering.dbscan(rows, reach, points)
    else:
        np.testing.assert_array_equal(clustering.dbscan(rows, reach, points).labels, expected)


@pytest.mark.parametrize(
    ("values", "reach"), [((1.8, 2.0), 0.2), ((0.9, 1.0), 0.1), ((0.6, 0.7), 0.1)]
)
@pytest.mark.parametrize(("copies", "points"), [(20, 10), (6, 10)])
def test_dbscan_joins_rows_at_exactly_the_distance(
    values: tuple[float, float], reach: float, copies: int, points: int
) -> None:
    rows = np.repeat(values, copies)[:, None]
    assert clustering.dbscan(rows, reach, points).n_clusters == 1
    same_clusters(rows, reach, points, DBSCAN(eps=reach, min_samples=points).fit(rows).labels_)


def test_dbscan_counts_a_border_row_at_exactly_the_distance() -> None:
    rows = np.repeat([0.9, 1.0], [20, 2])[:, None]
    assert (clustering.dbscan(rows, 0.1, 22).labels == 0).all()
    border = np.array([0.8] * 2 + [0.9] * 20 + [1.0] * 2)[:, None]
    found = clustering.dbscan(border, 0.1, 24)
    assert found.n_clusters == 1 and (found.labels == 0).all()


@pytest.mark.parametrize("columns", [1, 2, 3, 6, 18])
def test_dbscan_matches_scikit_learn_at_exact_limits(columns: int) -> None:
    random = np.random.default_rng(columns)
    joined = 0
    for _ in range(60):
        distinct = int(random.integers(2, 201 if columns < 4 else 60))
        step, weight = random.choice([0.1, 0.05, 1 / 3, 0.7]), random.choice([1, 1.8, 2])
        levels = distinct if columns == 1 else int(random.integers(2, 6))
        values = random.integers(0, levels + 1, (distinct, columns)) * step * weight
        rows = np.repeat(values, random.integers(1, 7, distinct), axis=0)
        rows = np.concatenate([rows, rows[:1].repeat(12, axis=0)])[random.permutation(len(rows))]
        points = int(random.integers(2, 12))
        # One step along one column. Its rounding is the same however it is added up.
        reach = float(step * weight)
        same_clusters(rows, reach, points, direct(rows, reach, points))
        joined += direct(rows, reach, points).max() >= 0
        # The distance between two of the rows, in any direction.
        a, b = rows[random.integers(len(rows), size=2)]
        if apart := float(np.sqrt(((a - b) ** 2).sum())):
            same_clusters(rows, apart, points, direct(rows, apart, points))
    assert columns > 3 or joined > 20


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
    divide(app, np.repeat([1, 2], 3), np.repeat([1, 2], 3))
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


def test_the_dbscan_distance_does_not_depend_on_the_order_of_rows() -> None:
    values = np.concatenate([np.zeros(1800), np.ones(1800), np.arange(2, 402)])[:, None] / 401
    reach = clustering.suggest_reach(values, 10)
    for moved in (400, -400, 1700):
        assert clustering.suggest_reach(np.roll(values, moved, axis=0), 10) == reach
    labels = DBSCAN(eps=reach, min_samples=10).fit_predict(values)
    assert np.bincount(labels + 1).tolist() == [400, 1800, 1800]


def test_partly_measured_neighbourhoods_are_not_diluted_in_a_slow_scan() -> None:
    measured = [4, *[math.nan] * 3, *[4] * 4]
    app = App(cells(gates={"All": [1] * 8}, X=[0, 1, 2, 3, 50, 51, 52, 53], M=measured))
    settings = {"method": "Centred on cells", "calculation": "MATLAB slow"}
    app.ok("neighbourhoods.neighbourhoods", radius=10, **settings)
    for how in ("Fraction of maximum", "More than 1", "Average per cell"):
        result = app.ok(
            "statistics.pseudospace", data="cell", channels=named("M"), intensities=how,
            sort_channels=named("X"), smoothing=1,
        )  # fmt: skip
        assert len({row[1] for row in result["tables"][0]["rows"]}) == 1


@pytest.mark.parametrize("channels", [[], ["V"]])
def test_logarithms_do_not_tie_negative_values_to_arrange_by(channels: list[str]) -> None:
    app = App(cells(gates={"T": [0, 0, 1, 0, 0, 0]}, X=range(6), V=[3, 2, 1, 4, 5, 6]))
    result = app.ok(
        "statistics.pseudospace", data="cells", cell_types=kinds("T"), channels=named(*channels),
        intensities="Standardised", scale="Log", log_order=True, sort_channels=named("V"),
        smoothing=1,
    )  # fmt: skip
    assert column(result["tables"][0], "T").index(1) == 0
    assert any("logarithms were not used" in note for note in result["notes"])


@pytest.mark.parametrize("seed", range(3))
def test_the_dbscan_distance_does_not_depend_on_the_order_of_channels(seed: int) -> None:
    random = np.random.default_rng(seed)
    across = np.repeat(np.r_[0:200, 202:402], 10).astype(float)
    marker, rare = random.normal(40, 0.4, 4000), random.random(4000) < 0.075
    marker += np.where(across < 201, -1, 1) * random.uniform(10, 30, 4000) * rare
    values = np.column_stack([across, marker])
    reach = clustering.suggest_reach(values, 10)
    assert clustering.suggest_reach(values[:, ::-1], 10) == pytest.approx(reach)
    sizes = np.bincount(DBSCAN(eps=reach, min_samples=10).fit_predict(values) + 1)[1:]
    assert min(np.sort(sizes)[-2:]) > 1800


def test_a_sampled_dbscan_distance_is_close_and_does_not_depend_on_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    random = np.random.default_rng(1)
    values = np.concatenate([random.normal(at, 1, (3000, 3)) for at in (0, 8)])
    exact = clustering.suggest_reach(values, 10)
    monkeypatch.setattr(clustering, "SAMPLED", 2000)
    reach = clustering.suggest_reach(values, 10)
    assert reach == pytest.approx(exact, rel=0.1)
    moved = values[random.permutation(len(values))][:, [2, 0, 1]]
    assert clustering.suggest_reach(moved, 10) == pytest.approx(reach, rel=1e-9)


def test_values_below_0_are_neither_logged_nor_tied() -> None:
    app = App(cells(gates={"T": [0, 0, 1, 0, 0, 0]}, X=range(6), V=[0, -1, -3, 1, 2, 3]))
    result = app.ok(
        "statistics.pseudospace", data="cells", cell_types=kinds("T"), channels=named("V"),
        intensities="Average per cell", scale="Log", log_order=True, sort_channels=named("V"),
        smoothing=1,
    )  # fmt: skip
    table = result["tables"][0]
    assert column(table, "T").index(1) == 0
    assert column(table, "V") == pytest.approx([-1, -1 / 3, 0, 1 / 3, 2 / 3, 1])
    assert len([note for note in result["notes"] if "below 0" in note]) == 2
