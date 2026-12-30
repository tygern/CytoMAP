"""Answers from the statistics and plots, checked against separate calculations."""

from typing import Any

import numpy as np
import pytest
from scipy import stats
from sklearn.cluster import DBSCAN

from cytomap.analyses import statistics
from cytomap.analyses.base import REGISTRY, Context, Result
from cytomap.analyses.common import chosen_regions, numbers_in, region_groups
from cytomap.core import clustering, embedding
from cytomap.core.clustering import Algorithm
from cytomap.core.density import density_rank
from cytomap.core.model import Model
from cytomap.core.neighbourhoods import raster_scan
from cytomap.core.prepare import IntensityNormalisation, Normalisation, prepare
from cytomap.core.progress import silent
from cytomap.core.sample import GatePath, Sample

T, B = ("T",), ("B",)
RAW = Normalisation.RAW
AVERAGE = IntensityNormalisation.AVERAGE


def tissue(seed: int = 0, n: int = 1500, depth: float = 0) -> Sample:
    random = np.random.default_rng(seed)
    x, y = random.uniform(0, 400, n), random.uniform(0, 200, n)
    t = random.random(n) < 0.6
    channels = {
        "X": x,
        "Y": y,
        "Z": random.uniform(0, depth, n) if depth else np.zeros(n),
        "CD3": np.where(t, 10.0, 1.0) + random.random(n),
        "Size": random.uniform(1, 2, n),
        "Distance": x / 2,
    }
    return Sample(name=f"S{seed}", channels=channels, gates={T: t, B: ~t})


def run(analysis: str, samples: list[Sample], *models: Model, **options: Any) -> Result:
    context = Context(dict(enumerate(samples)), {m.name: m for m in models}, silent)
    found = REGISTRY[analysis]
    given = {"samples": list(range(len(samples))), **options}
    return found.run(context, found.options.model_validate(given))


def types(*paths: GatePath, **more: Any) -> list[dict[str, Any]]:
    return [{"path": list(p), **more} for p in paths]


def channels(*names: str) -> list[dict[str, Any]]:
    return [{"name": n} for n in names]


def model(n: int, data: str = "cells", name: str = "M") -> Model:
    return Model(name, "", data, {}, n)


def nearby(sample: Sample, points: np.ndarray, radius: float) -> np.ndarray:
    """Which cells are around each point, found the slow way."""
    gap = points[:, None, :2] - sample.positions()[None, :, :2]
    return np.asarray((gap**2).sum(axis=2) <= radius**2)


# Preparing values


def test_averages_leave_out_blank_values() -> None:
    sample = tissue()
    sample.channels["Size"][::3] = np.nan
    sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    table = sample.neighbourhoods["raster"]
    found = prepare([sample], "raster", {}, {"Size": 1}, intensities=AVERAGE, drop_empty=False)
    near = nearby(sample, table.positions(), 30)
    size = sample.channels["Size"]
    for row in range(0, len(table), 7):
        own = size[near[row]]
        own = own[np.isfinite(own)]
        expected = own.mean() if len(own) else np.nan
        np.testing.assert_allclose(found.values[row, 0], expected, rtol=1e-9)


def test_constant_columns_stay_zero_when_standardised() -> None:
    sample = tissue()
    sample.channels["Same"] = np.full(len(sample), 0.1)
    sample.channels["Tiny"] = 1e-12 * np.arange(len(sample))
    found = prepare([sample], "cells", {}, {"Same": 1, "Tiny": 1})
    assert (found.values[:, 0] == 0).all()
    np.testing.assert_allclose(found.values[:, 1].std(ddof=1), 1)


def test_density_is_scaled_within_each_sample_when_asked() -> None:
    few, many = tissue(1, 300), tissue(2, 3000)
    for sample in (few, many):
        sample.neighbourhoods["raster"] = raster_scan(sample, 40, silent)
    how = Normalisation.COMPOSITION_AND_DENSITY
    alone = prepare([few], "raster", {T: 1, B: 1}, {}, counts=how)
    both = prepare([few, many], "raster", {T: 1, B: 1}, {}, counts=how)
    np.testing.assert_allclose(both.values[both.sample_of_row == 0], alone.values)
    shared = prepare([few, many], "raster", {T: 1, B: 1}, {}, counts=how, per_sample=False)
    assert shared.values[shared.sample_of_row == 0, 2].max() < 0.2


def test_repeated_last_names_are_written_in_full() -> None:
    sample = tissue()
    for top in (T, B):
        sample.gates[(*top, "Active")] = sample.gates[top] & (sample.channels["Size"] > 1.5)
    found = prepare([sample], "cells", {("T", "Active"): 1, ("B", "Active"): 1, T: 1}, {})
    assert found.names == ["T/Active", "B/Active", "T"]
    assert found.find("B/Active") == 1


# Clustering


def test_gaussian_mixture_separates_compositions() -> None:
    random = np.random.default_rng(0)
    shares = [[0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.3, 0.2, 0.5]]
    rows = np.vstack([random.multinomial(60, share, 500) / 60 for share in shares])
    for scale in (1, 1000):
        labels = clustering.fit(rows * scale, Algorithm.GAUSSIAN, 3).labels.reshape(3, 500)
        usual = [np.bincount(part).argmax() for part in labels]
        assert sorted(usual) == [0, 1, 2]
        assert np.mean(labels == np.array(usual)[:, None]) > 0.95
    with pytest.raises(ValueError, match="at least 2 rows"):
        clustering.fit(rows[:1], Algorithm.GAUSSIAN, 1)


def test_unused_regions_are_mentioned() -> None:
    assert clustering.empty_note(np.array([0, 1, -1]), 2) is None
    note = clustering.empty_note(np.array([0, 0, -1]), 3)
    assert note and "1 of 3" in note


def test_dbscan_matches_scikit_learn_in_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    random = np.random.default_rng(0)
    rows = np.vstack([random.normal(c, 0.3, (400, 3)) for c in (0, 2, 5)])
    expected = DBSCAN(eps=0.3, min_samples=8).fit(rows)
    monkeypatch.setattr(clustering, "PAIRS_AT_ONCE", 1000)
    found = clustering.dbscan(rows, 0.3, 8)
    core = expected.core_sample_indices_
    np.testing.assert_array_equal(found.labels[core], expected.labels_[core])
    np.testing.assert_array_equal(found.labels == -1, expected.labels_ == -1)


def test_dbscan_chooses_a_distance_and_refuses_too_many_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    random = np.random.default_rng(0)
    for scale in (0.01, 1, 1000):
        rows = scale * np.vstack([random.normal(c, 0.3, (400, 3)) for c in (0, 3, 6)])
        found = clustering.dbscan(rows, 0, 5)
        big = np.bincount(found.labels[found.labels >= 0])
        assert (big > 300).sum() == 3
    monkeypatch.setattr(clustering, "MOST_PAIRS", 10_000)
    with pytest.raises(ValueError, match="smaller distance"):
        clustering.dbscan(rows, 1e6, 5)


# Placing rows


def test_hessian_works_with_repeated_rows_and_many_rows() -> None:
    random = np.random.default_rng(0)
    flat = random.uniform(-1, 1, (3000, 2))
    sheet = np.column_stack([flat, flat[:, 0] ** 2, flat @ [1, 1]]).round(1)
    assert len(np.unique(sheet, axis=0)) < 2000
    placed = embedding.lle(sheet, 15, True, 0)
    # The sheet should be flattened: its own two directions explain the result.
    fit = np.linalg.lstsq(np.c_[flat, np.ones(3000)], placed, rcond=None)[0]
    left = placed - np.c_[flat, np.ones(3000)] @ fit
    assert (left.var(axis=0) / placed.var(axis=0) < 0.2).all()
    with pytest.raises(ValueError, match="at least 7"):
        embedding.lle(sheet[:5], 15, True, 0)


@pytest.mark.parametrize("n", [8, 12, 20])
def test_phate_keeps_groups_apart_in_tiny_data(n: int) -> None:
    group = np.arange(n) >= n // 2
    rows = np.random.default_rng(0).normal(size=(n, 3)) + 9 * group[:, None]
    placed = embedding.phate(rows, 15, 40, None, 0)[:, 0]
    gap = abs(placed[group].mean() - placed[~group].mean())
    assert gap > 5 * max(placed[group].std(), placed[~group].std())


def test_embeddings_replace_channels_and_counts() -> None:
    sample = tissue()
    options = {
        "data": "cells",
        "channels": channels("CD3", "Size", "Distance"),
        "method": "Principal components",
        "name": "PC",
    }
    run("embeddings.reduce", [sample], **options)
    sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    table = sample.neighbourhoods["raster"]
    assert "PC 1" in table.channels
    options["channels"] = channels("Size", "Distance")
    run("embeddings.reduce", [sample], **options)
    assert "PC 1" not in table.channels


@pytest.mark.parametrize(
    "more",
    [
        {"method": "TSCAN", "shape": "tied"},
        {"method": "PHATE", "compare": "Square root", "limit": 200},
        {"method": "Hessian locally linear embedding"},
    ],
)
def test_embedding_choices(more: dict[str, Any]) -> None:
    given = {"data": "cells", "channels": channels("CD3", "Size", "Distance"), **more}
    sample = tissue()
    run("embeddings.reduce", [sample], **given)
    placed = sample.channels[f"{more['method']} 1"]
    assert np.nanstd(placed) > 0


def test_one_distant_point_does_not_flatten_the_density_colours() -> None:
    points = np.random.default_rng(0).normal(size=(5000, 2))
    alone = density_rank(points)
    far = density_rank(np.vstack([points, [1e6, 1e6]]))[:-1]
    assert stats.spearmanr(alone, far)[0] > 0.98
    middle = np.hypot(*points.T) < 0.3
    assert far[middle].mean() > 85


# Choosing regions


def test_region_numbers_are_checked() -> None:
    three = model(3)
    assert numbers_in("1, 3-5") == [1, 3, 4, 5]
    assert chosen_regions("", three) == [1, 2, 3]
    for text, reason in (("3-2", "smaller"), ("1-99999999", "too many"), ("a", "Write")):
        with pytest.raises(ValueError, match=reason):
            numbers_in(text)
    for text in ("4", "0"):
        with pytest.raises(ValueError, match="no region"):
            chosen_regions(text, three)
    assert region_groups("0 | 2", three) == [("Outside every region", [0]), ("Region 2", [2])]


# Averages along a channel


def test_binned_neighbourhoods_use_average_distance() -> None:
    sample = tissue()
    sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    table = sample.neighbourhoods["raster"]
    result = run(
        "statistics.binned", [sample], data="raster", cell_types=types(T), x="Distance",
        channels=channels("CD3"), values="Average per cell", stop=200, bins=4,
    )  # fmt: skip
    near = nearby(sample, table.positions(), 30)
    near = near[(near & sample.gates[T]).any(axis=1)]
    count = near.sum(axis=1)
    x = near @ sample.channels["Distance"] / count
    y = near @ sample.channels["CD3"] / count
    place = np.digitize(x, [50, 100, 150])
    rows = result.tables[0].rows
    assert [r[3] for r in rows] == np.bincount(place, minlength=4).tolist()
    np.testing.assert_allclose([r[4] for r in rows], [y[place == b].mean() for b in range(4)])
    assert "average" in result.figures[0]["layout"]["xaxis"]["title"]["text"]


def test_binned_can_also_plot_the_channel_it_follows() -> None:
    sample = tissue()
    result = run(
        "statistics.binned", [sample], cell_types=types(T), x="CD3", start=0, stop=12, bins=4,
        channels=[*channels("CD3"), {"name": "Size", "weight": 0}],
    )  # fmt: skip
    own = sample.channels["CD3"][sample.gates[T]]
    expected = np.histogram(own, np.linspace(0, 12, 5))[0]
    assert [r[3] for r in result.tables[0].rows] == expected.tolist()
    assert len(set(result.tables[0].columns)) == len(result.tables[0].columns)


def test_histogram_of_neighbourhoods_uses_averages() -> None:
    sample = tissue()
    sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    result = run("simple_plots.histogram", [sample], data="raster", channel="Distance", bins=10)
    assert max(r[0] for r in result.tables[0].rows) <= sample.channels["Distance"].max()


def test_cells_per_neighbourhood_averages_over_depth() -> None:
    sample = tissue(depth=200)
    sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    table = sample.neighbourhoods["raster"]
    assert len(np.unique(table.channels["Z"])) > 1
    result = run("simple_plots.cells_per_neighbourhood", [sample], cell_types=types(T))
    trace = result.figures[0]["data"][0]
    at = (table.channels["X"] == trace["x"][3]) & (table.channels["Y"] == trace["y"][2])
    np.testing.assert_allclose(trace["z"][2, 3], table.gates[T][at].mean())


# Comparing cell types


def test_compare_keeps_differences_between_cell_types() -> None:
    sample = tissue()
    result = run(
        "statistics.compare", [sample], cell_types=types(T, B), channels=channels("CD3"),
        values="Standardised",
    )  # fmt: skip
    values = sample.channels["CD3"]
    z = (values - values.mean()) / values.std(ddof=1)
    means = [row[5] for row in result.tables[0].rows]
    np.testing.assert_allclose(means, [z[sample.gates[T]].mean(), z[sample.gates[B]].mean()])
    assert means[0] > 0.5 > -0.5 > means[1]


def test_violins_describe_every_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(statistics, "VIOLIN_LIMIT", 50)
    sample = tissue()
    result = run(
        "statistics.compare", [sample], cell_types=types(T), channels=channels("Size"),
        show="Every cell, as violins",
    )  # fmt: skip
    violin, box = result.figures[0]["data"]
    assert len(violin["y"]) == 50
    own = sample.channels["Size"][sample.gates[T]]
    np.testing.assert_allclose(box["median"], np.median(own))


def test_samples_without_a_cell_type() -> None:
    whole, part = tissue(1), tissue(2)
    del part.gates[B]
    both = types(T, B)
    result = run("statistics.cellularity", [whole, part], cell_types=both)
    row = result.tables[0].rows[1]
    assert row[2] == part.gates[T].sum() and np.isnan(row[3])
    assert "No B in S2" in result.notes[0]
    for analysis in ("compare", "cell_heatmap", "binned", "tree"):
        more = {"x": "X"} if analysis == "binned" else {}
        found = run(
            f"statistics.{analysis}", [whole, part], cell_types=both, channels=channels("CD3"),
            **more,
        )  # fmt: skip
        assert any("No B in S2" in note for note in found.notes)
    with pytest.raises(ValueError, match="no cell type called C"):
        run("statistics.cellularity", [whole, part], cell_types=types(("C",)))


# Regions


def test_channel_heatmap_says_what_was_left_out() -> None:
    first, second = tissue(1), tissue(2)
    first.labels["M"] = np.where(first.gates[T], 1, 0).astype(np.int32)
    more = {"model": "M", "channels": channels("CD3")}
    result = run("statistics.cell_heatmap", [first, second], model(1), **more)
    assert len(result.figures) == 1 and "S2" in result.notes[0]
    result = run("statistics.cell_heatmap", [first], cell_types=types(T), channels=channels("CD3"))
    assert result.tables[0].columns[1] == "% of the chosen cells"


def test_cells_outside_every_region() -> None:
    first, second = tissue(1), tissue(2)
    first.labels["M"] = np.where(first.channels["X"] < 100, 1, 0).astype(np.int32)
    more = {"model": "M", "regions": "0", "cell_types": types(T)}
    result = run("statistics.cells_in_regions", [first, second], model(1), **more)
    assert "Outside every region" in result.figures[0]["layout"]["title"]["text"]
    assert "S2" in result.notes[0]
    outside = first.gates[T] & (first.channels["X"] >= 100)
    assert result.tables[0].rows[0][4] == outside.sum()
    with pytest.raises(ValueError, match="no region 7"):
        run("statistics.cells_in_regions", [first], model(1), **{**more, "regions": "7"})


def test_prevalence_leaves_out_samples_without_regions_or_values() -> None:
    samples = [tissue(i, 1000) for i in range(6)]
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


def test_region_averages_leave_out_empty_neighbourhoods() -> None:
    sample = tissue(n=60)
    table = raster_scan(sample, 20, silent)
    sample.neighbourhoods["raster"] = table
    table.labels["M"] = np.ones(len(table), dtype=np.int32)
    assert (table.counts == 0).any()
    result = run(
        "regions.statistics", [sample], model(1, "raster"), model="M", channels=channels("CD3")
    )
    used = table.counts > 0
    expected = (table.channels["CD3"][used] / table.counts[used]).mean()
    np.testing.assert_allclose(result.tables[-1].rows[0][2], expected)


def test_region_heatmap_rows_can_be_arranged() -> None:
    sample = tissue()
    sample.labels["M"] = np.ones(len(sample), dtype=np.int32)
    result = run(
        "regions.heatmap", [sample], model(1), model="M", cell_types=types(T, B),
        channels=channels("CD3"), row_order="3, 1", scale="Linear", intensities="Sum",
    )  # fmt: skip
    figure = result.figures[0]
    assert figure["layout"]["yaxis"]["ticktext"] == ["CD3", "T", "B"]
    np.testing.assert_allclose(figure["data"][0]["z"][0], sample.channels["CD3"])


def test_correlation_notes_match_the_data() -> None:
    sample = tissue()
    sample.labels["M"] = np.ones(len(sample), dtype=np.int32)
    sample.channels["Same"] = np.full(len(sample), 0.1)
    result = run(
        "statistics.correlation", [sample], model(1), model="M",
        channels=channels("CD3", "Size", "Same"), intensities="Sum",
    )  # fmt: skip
    assert "Neighbourhoods overlap" not in " ".join(result.notes)
    matrix = np.array([row[1:] for row in result.tables[0].rows], dtype=float)
    expected = np.corrcoef(sample.channels["CD3"], sample.channels["Size"])[0, 1]
    np.testing.assert_allclose(matrix[0, 1], expected)
    assert np.isnan(matrix[2]).all()


# Pseudospace


def test_pseudospace_keeps_low_rows_and_leaves_out_blank_ones() -> None:
    sample = tissue()
    sample.channels["Size"][:100] = np.nan
    result = run(
        "statistics.pseudospace", [sample], data="cells", channels=channels("CD3"),
        sort_channels=channels("Size"), intensities="Standardised", smoothing=1,
    )  # fmt: skip
    cd3, size = sample.channels["CD3"], sample.channels["Size"]
    z = (cd3 - cd3.mean()) / cd3.std(ddof=1)
    expected = z[100:][np.argsort(size[100:], kind="stable")]
    rows = np.array(result.tables[0].rows)
    np.testing.assert_allclose(rows[:, 1], expected / expected.max())
    assert "100 cells without a value to arrange by" in result.notes[0]


def test_pseudospace_can_arrange_in_steps_and_smooth_separately() -> None:
    sample = tissue()
    result = run(
        "statistics.pseudospace", [sample], data="cells", channels=channels("CD3", "Size"),
        sort_types=types(T), sort_channels=channels("Size"), sort_steps="2, 1",
        smooth_each="1, 9", intensities="Sum",
    )  # fmt: skip
    size, t = sample.channels["Size"], sample.gates[T]
    place = np.lexsort([size, t])
    rows = np.array(result.tables[0].rows)
    cd3 = sample.channels["CD3"][place]
    np.testing.assert_allclose(rows[:, 1], cd3 / cd3.max())
    smooth = statistics.smooth_rows(size[place], 9)
    np.testing.assert_allclose(rows[:, 2], smooth / smooth.max())
    with pytest.raises(ValueError, match="write 2 whole numbers"):
        run(
            "statistics.pseudospace", [sample], data="cells", channels=channels("CD3", "Size"),
            sort_types=types(T), smooth_each="5",
        )  # fmt: skip
