"""Everyday plots show what their labels say, checked against separate calculations."""

import numpy as np
import pytest
from helpers import App, cells, column, kinds, mixed_tissue, named, nearby, put_regions, run, table

from cytomap.analyses import plots, statistics
from cytomap.analyses.base import CellType
from cytomap.analyses.common import cell_type_groups
from cytomap.core.neighbourhoods import raster_scan
from cytomap.core.progress import silent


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


def test_binned_neighbourhoods_use_average_distance() -> None:
    sample = mixed_tissue()
    sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    table = sample.neighbourhoods["raster"]
    result = run(
        "statistics.binned", [sample], data="raster", cell_types=kinds("T"), x="Distance",
        channels=named("CD3"), values="Average per cell", stop=200, bins=4,
    )  # fmt: skip
    near = nearby(sample, table.positions(), 30)
    near = near[(near & sample.gates[("T",)]).any(axis=1)]
    count = near.sum(axis=1)
    x = near @ sample.channels["Distance"] / count
    y = near @ sample.channels["CD3"] / count
    place = np.digitize(x, [50, 100, 150])
    rows = result.tables[0].rows
    assert [r[3] for r in rows] == np.bincount(place, minlength=4).tolist()
    np.testing.assert_allclose([r[4] for r in rows], [y[place == b].mean() for b in range(4)])
    assert "average" in result.figures[0]["layout"]["xaxis"]["title"]["text"]


def test_binned_can_also_plot_the_channel_it_follows() -> None:
    sample = mixed_tissue()
    result = run(
        "statistics.binned", [sample], cell_types=kinds("T"), x="CD3", start=0, stop=12, bins=4,
        channels=[*named("CD3"), {"name": "Size", "weight": 0}],
    )  # fmt: skip
    own = sample.channels["CD3"][sample.gates[("T",)]]
    expected = np.histogram(own, np.linspace(0, 12, 5))[0]
    assert [r[3] for r in result.tables[0].rows] == expected.tolist()
    assert len(set(result.tables[0].columns)) == len(result.tables[0].columns)


def test_histogram_of_neighbourhoods_uses_averages() -> None:
    sample = mixed_tissue()
    sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    result = run("simple_plots.histogram", [sample], data="raster", channel="Distance", bins=10)
    assert max(r[0] for r in result.tables[0].rows) <= sample.channels["Distance"].max()


def test_cells_per_neighbourhood_averages_over_depth() -> None:
    sample = mixed_tissue(depth=200)
    sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    table = sample.neighbourhoods["raster"]
    assert len(np.unique(table.channels["Z"])) > 1
    result = run("simple_plots.cells_per_neighbourhood", [sample], cell_types=kinds("T"))
    trace = result.figures[0]["data"][0]
    at = (table.channels["X"] == trace["x"][3]) & (table.channels["Y"] == trace["y"][2])
    np.testing.assert_allclose(trace["z"][2, 3], table.gates[("T",)][at].mean())


# Comparing cell types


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


def test_positivity_is_not_put_on_a_log_scale() -> None:
    sample = cells(gates={"T": [1] * 5 + [0] * 5, "B": [0] * 5 + [1] * 5}, V=[0] * 4 + [2] * 6)
    options = {"cell_types": kinds("T", "B"), "channels": named("V"), "values": "More than 1"}
    app = App(sample)
    result = app.ok("statistics.cell_heatmap", scale="Log", **options)
    assert column(result["tables"][0], "V") == pytest.approx([0.2, 1])
    assert any("log scale was not used" in note for note in result["notes"])
    put_regions(app, np.repeat([1, 2], 5))
    regions = app.ok(
        "regions.heatmap", model="R", cell_types=kinds("T"), counts="Present or absent"
    )
    trace = regions["figures"][0]["data"][0]
    assert trace["colorbar"]["title"]["text"] == "Present or absent" and None not in trace["z"][0]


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


def test_compare_keeps_differences_between_cell_types() -> None:
    sample = mixed_tissue()
    result = run(
        "statistics.compare", [sample], cell_types=kinds("T", "B"), channels=named("CD3"),
        values="Standardised",
    )  # fmt: skip
    values = sample.channels["CD3"]
    z = (values - values.mean()) / values.std(ddof=1)
    means = [row[5] for row in result.tables[0].rows]
    np.testing.assert_allclose(
        means, [z[sample.gates[("T",)]].mean(), z[sample.gates[("B",)]].mean()]
    )
    assert means[0] > 0.5 > -0.5 > means[1]


def test_violins_describe_every_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(statistics, "VIOLIN_LIMIT", 50)
    sample = mixed_tissue()
    result = run(
        "statistics.compare", [sample], cell_types=kinds("T"), channels=named("Size"),
        show="Every cell, as violins",
    )  # fmt: skip
    violin, box = result.figures[0]["data"]
    assert len(violin["y"]) == 50
    own = sample.channels["Size"][sample.gates[("T",)]]
    np.testing.assert_allclose(box["median"], np.median(own))


# Cellularity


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
