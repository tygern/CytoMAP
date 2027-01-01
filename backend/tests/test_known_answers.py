"""Every number in the reports, against answers from somewhere else.

They come from plain arithmetic on a few cells, from slow and simple code, from other libraries, or
from geometry. None of them come from CytoMAP.
"""

import math
import statistics as plain
from itertools import pairwise
from typing import Any

import numpy as np
import pytest
from helpers import cells, kinds, model, named, run
from scipy import stats

from cytomap.analyses.base import DataTable, Result
from cytomap.analyses.neighbourhoods import region_map
from cytomap.analyses.statistics import _log_with_zeros
from cytomap.core.neighbourhoods import raster_scan
from cytomap.core.progress import silent
from cytomap.core.sample import Sample

NAMES = ["A", "B", "C", "D"]
TYPES = kinds("T", "B", "T/Active")


def study() -> list[Sample]:
    """Four small samples that differ in everything, so that no mix-up gives the right answer."""
    random = np.random.default_rng(5)
    made = []
    for i, (name, n) in enumerate(zip(NAMES, (40, 61, 83, 52), strict=True)):
        t = random.random(n) < 0.25 + 0.15 * i
        sample = cells(
            name,
            X=random.uniform(0, 100, n),
            Y=random.uniform(0, 60, n),
            M=random.gamma(2, np.where(t, 6, 2)),
            N=random.normal(i, 3, n),
            gates={
                "T": t,
                "B": random.random(n) < 0.5,
                ("T", "Active"): t & (random.random(n) < 0.4),
            },
        )
        sample.channels["M"][3] = np.nan
        sample.group, sample.annotation = [2, 1, 2, 1][i], [3.5, 1, 8, 2][i]
        sample.labels["M"] = random.integers(0, 4, n).astype(np.int32)
        made.append(sample)
    return made


def table(result: Result, title: str) -> DataTable:
    return next(t for t in result.tables if t.title == title)


def rows(found: DataTable) -> list[dict[str, Any]]:
    return [dict(zip(found.columns, row, strict=True)) for row in found.rows]


def figure(result: Result, title: str) -> dict[str, Any]:
    return next(f for f in result.figures if f["layout"]["title"]["text"] == title)


def numbers(found: DataTable) -> np.ndarray:
    return np.array([row[1:] for row in found.rows], dtype=float)


def values(sample: Sample, channel: str, member: np.ndarray) -> list[float]:
    """The known values of a channel, for some cells."""
    return [v for v, m in zip(sample.channels[channel], member, strict=True) if m and v == v]


# Cellularity


WHOLES = {
    "Chosen cell types": lambda s, path: s.gates[("T",)] | s.gates[("B",)],
    "All cells": lambda s, path: np.ones(len(s), dtype=np.bool_),
    "Parent cell type": lambda s, path: s.gates.get(path[:-1], np.ones(len(s), dtype=np.bool_)),
}


@pytest.mark.parametrize("percent_of", [None, *WHOLES])
@pytest.mark.parametrize("divide_by", ["Nothing", "Median of samples", "Mean of samples"])
def test_cellularity(percent_of: str | None, divide_by: str) -> None:
    samples = study()
    shares = {"show": "Percentage of cells", "percent_of": percent_of} if percent_of else {}
    draw = {"boxes": True, "stacked": True, "by_group": True}
    result = run(
        "statistics.cellularity", samples, cell_types=TYPES, divide_by=divide_by, **shares, **draw
    )
    ordered = [samples[i] for i in (1, 3, 0, 2)]  # By group.
    expected = []
    for sample in ordered:
        own = []
        for path, member in sample.gates.items():
            whole = WHOLES[percent_of](sample, path).sum() if percent_of else 100
            own.append(100 * member.sum() / whole)
        expected.append(own)
    if divide_by != "Nothing":
        middle = plain.median if divide_by.startswith("Median") else plain.mean
        middles = [middle(column) for column in zip(*expected, strict=True)]
        expected = [[v / m for v, m in zip(own, middles, strict=True)] for own in expected]
    found = result.tables[0]
    assert [row[:2] for row in found.rows] == [["B", 1], ["D", 1], ["A", 2], ["C", 2]]
    assert found.columns[2:] == ["T", "B", "T/Active"]
    np.testing.assert_allclose([row[2:] for row in found.rows], expected)

    # Every figure shows the numbers in the table.
    heatmap, boxes, bars, *groups = result.figures
    np.testing.assert_allclose(heatmap["data"][0]["z"], np.log(expected).T)
    assert heatmap["data"][0]["text"][0][0] == f"{expected[0][0]:.4g}"
    for t in range(3):
        own = [e[t] for e in expected]
        assert boxes["data"][t]["median"] == pytest.approx([plain.median(own)])
        np.testing.assert_allclose(bars["data"][t]["y"], own)
        one, two, *dots = groups[t]["data"]
        assert one["median"] == pytest.approx([plain.mean(own[:2])]) and one["x"] == [0]
        assert two["median"] == pytest.approx([plain.mean(own[2:])]) and two["x"] == [1]
        assert [d["x"] for d in dots] == [[0], [0], [1], [1]]
        np.testing.assert_allclose([d["y"][0] for d in dots], own)


def test_bars_are_stacked_only_if_they_add_up() -> None:
    sample = cells(X=np.arange(6), gates={"T": [1, 1, 1, 0, 0, 0], "B": [0, 0, 0, 1, 1, 0]})
    options = {"cell_types": kinds("T", "B"), "heatmap": False, "stacked": True}
    result = run("statistics.cellularity", [sample], **options)
    assert result.figures[0]["layout"]["barmode"] == "stack" and not result.notes
    sample.gates[("B",)][2] = True
    result = run("statistics.cellularity", [sample], **options)
    assert result.figures[0]["layout"]["barmode"] == "group"
    assert result.notes[0].startswith("Drew the bars side by side, not stacked, because 1 cells")


@pytest.mark.parametrize("microns", [1, 2])
def test_cells_in_each_square_or_cubic_millimetre(microns: float) -> None:
    across = np.linspace(0, 1000, 21)
    x, y = (a.ravel() for a in np.meshgrid(across, across / 2))
    flat = cells("Flat", X=x, Y=y, gates={"T": x < 499})
    flat.microns = microns
    options = {"cell_types": kinds("T"), "divide_by": "Imaged area or volume"}
    result = run("statistics.cellularity", [flat], **options)
    area = 0.5 * microns**2
    assert table(result, "Imaged size").rows == [["Flat", pytest.approx(area)]]
    assert table(result, "Imaged size").columns == ["Sample", "Size (mm²)"]
    assert table(result, "Number of cells per mm²").rows[0][2] == pytest.approx(210 / area)
    deep = cells("Deep", X=np.tile(x, 2), Y=np.tile(y, 2), Z=np.repeat([0, 20], len(x)))
    deep.gates[("T",)] = deep.channels["Z"] > 10
    deep.microns = microns
    result = run("statistics.cellularity", [deep], **options)
    volume = 0.5 * 0.02 * microns**3
    assert table(result, "Number of cells per mm³").rows[0][2] == pytest.approx(441 / volume)


# Channels of cell types


def hazen(ordered: list[float], share: float) -> float:
    """Written from its definition: the sorted values are at (i - 0.5) / n."""
    at = share * len(ordered) - 0.5
    below = min(max(math.floor(at), 0), len(ordered) - 1)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + min(max(at - below, 0), 1) * (ordered[above] - ordered[below])


def test_compare_channels() -> None:
    samples = study()
    options = {"cell_types": kinds("T", "B"), "channels": named("M", "N")}
    result = run("statistics.compare", samples, **options)
    found = iter(rows(table(result, "Summary")))
    for channel in "MN":
        for g, name in enumerate("TB"):
            everyone = []
            for sample in samples:
                own = sorted(values(sample, channel, sample.gates[(name,)]))
                everyone += own
                assert next(found) == {
                    "Channel": channel, "Cell type": name, "Sample": sample.name,
                    "Group": sample.group, "Rows": len(own), 
                    "Mean": pytest.approx(plain.mean(own)),
                    "25%": pytest.approx(hazen(own, 0.25)), 
                    "Median": pytest.approx(plain.median(own)),
                    "75%": pytest.approx(hazen(own, 0.75)),
                }  # fmt: skip
            box = figure(result, channel)["data"][g]
            everyone.sort()
            low, high = hazen(everyone, 0.25), hazen(everyone, 0.75)
            assert [box["q1"], box["q3"]] == [pytest.approx([low]), pytest.approx([high])]
            reach = 1.5 * (high - low)
            assert box["lowerfence"] == [min(v for v in everyone if v >= low - reach)]
            assert box["upperfence"] == [max(v for v in everyone if v <= high + reach)]
            assert box["mean"] == pytest.approx([plain.mean(everyone)])
    averages = run("statistics.compare", samples, show="Average of each sample", **options)
    box, *dots = figure(averages, "M")["data"][:5]
    means = [plain.mean(values(s, "M", s.gates[("T",)])) for s in samples]
    np.testing.assert_allclose([d["y"][0] for d in dots], means)
    assert box["median"] == pytest.approx([plain.median(means)])


@pytest.mark.parametrize("together", [False, True])
@pytest.mark.parametrize("scale", ["Linear", "Log"])
@pytest.mark.parametrize("by", ["types", "regions"])
def test_channel_heatmap(by: str, scale: str, together: bool) -> None:
    samples = study()
    models = [model(3)] if by == "regions" else []
    options: dict[str, Any] = {"model": "M"} if models else {"cell_types": kinds("T", "B")}
    if together:
        options["layout"] = "All samples together"
    result = run(
        "statistics.cell_heatmap",
        samples,
        *models,
        channels=named("M", "N"),
        scale=scale,
        **options,
    )
    groups = [samples] if together else [[s] for s in samples]
    for group, found, drawn in zip(groups, result.tables, result.figures, strict=True):
        flags = [
            [s.labels["M"] == r for r in (1, 2, 3)]
            if models
            else [s.gates[("T",)], s.gates[("B",)]]
            for s in group
        ]
        whole = sum(int(np.any(own, axis=0).sum()) for own in flags)
        for k in range(3 if models else 2):
            share = 100 * sum(int(own[k].sum()) for own in flags) / whole
            expected = [share]
            for channel in "MN":
                own_values = [
                    v
                    for s, own in zip(group, flags, strict=True)
                    for v in values(s, channel, own[k])
                ]
                if scale == "Log":
                    own_values = [math.log(v) for v in own_values if v > 0]
                expected.append(plain.mean(own_values))
            np.testing.assert_allclose(found.rows[k][1:], expected)
            np.testing.assert_allclose(drawn["data"][0]["z"][k], expected[1:])
            assert f"({share:.1f}%)" in drawn["layout"]["yaxis"]["ticktext"][k]


def test_values_along_a_distance() -> None:
    sample = cells(
        X=[-1, 0, 5, 9.99, 10, 15, 29.9, 30, 31, np.nan],
        M=[99, 1, 2, 6, 10, np.nan, 7, 8, 99, 99],
        gates={"T": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1], "B": [0, 0, 1, 0, 0, 0, 0, 0, 0, 1]},
    )
    options = {"x": "X", "channels": named("M"), "start": 0, "stop": 30, "bins": 3}
    result = run("statistics.binned", [sample], cell_types=kinds("T", "B"), **options)
    nan = pytest.approx(math.nan, nan_ok=True)
    assert table(result, "Bins").columns == ["Cell type", "Sample", "X", "Number", "M"]
    # Each step holds its start but not its end, apart from the last.
    assert table(result, "Bins").rows == [
        ["T", "S", 5, 3, 3], ["T", "S", 15, 2, 10], ["T", "S", 25, 2, 7.5],
        ["B", "S", 5, 1, 2], ["B", "S", 15, 0, nan], ["B", "S", 25, 0, nan],
    ]  # fmt: skip
    dots, line = figure(result, "M")["data"][:2]
    assert dots["x"].tolist() == [0, 5, 9.99, 10, 15, 29.9, 30]
    assert [line["x"].tolist(), line["y"].tolist()] == [[5, 15, 25], [3, 10, 7.5]]
    assert figure(result, "Number of cells")["data"][0]["y"].tolist() == [3, 2, 2]
    with pytest.raises(ValueError, match="end must be more"):
        run("statistics.binned", [sample], x="X", cell_types=[], start=5, stop=5)


@pytest.mark.parametrize("second", [20.0, 150.0])  # Shorter than the first, and taller.
def test_two_peaks_are_recovered(second: float) -> None:
    settings = [20.0, 3.0, 8.0, second, 60.0, 12.0]
    a, b, c, d, e, f = settings
    middle = np.arange(0.5, 100)
    height = b * middle * np.exp(-(((middle - a) / c) ** 2)) + d * np.exp(
        -(((middle - e) / f) ** 2)
    )
    count = np.rint(height).astype(int)
    sample = cells(X=np.repeat(middle, count), gates={"T": np.ones(count.sum())})
    options = {"x": "X", "cell_types": kinds("T"), "bins": 100, "fit": True}
    result = run("statistics.binned", [sample], **options)
    [fitted] = result.tables[1].rows
    found = np.array(fitted[1:7])
    found[[2, 5]] = abs(found[[2, 5]])  # Their signs make no difference.
    np.testing.assert_allclose(found, settings, rtol=0.03)
    assert 0.999 < fitted[7] <= 1
    lines = [t for t in result.figures[0]["data"] if t["mode"] == "lines"]
    smooth = lines[0]["x"]
    both, first, second = (line["y"] for line in lines)
    np.testing.assert_allclose(first, b * smooth * np.exp(-(((smooth - a) / c) ** 2)), atol=1)
    np.testing.assert_allclose(second, d * np.exp(-(((smooth - e) / f) ** 2)), atol=1)
    np.testing.assert_allclose(both, first + second)


def test_the_tree_asks_the_question_that_separates_the_types() -> None:
    # 30 B cells below and 10 T cells above, along M. N says nothing.
    m = np.r_[np.linspace(0, 3, 30), np.linspace(7, 10, 10)]
    t = m > 5
    sample = cells(X=m * 0, M=m, N=np.tile([0.0, 1], 20), gates={"B": ~t, "T": t})
    options = {"cell_types": kinds("B", "T"), "channels": named("N", "M")}
    result = run("statistics.tree", [sample], **options)
    # Gini impurity falls from 2 × 3/4 × 1/4 to 0, over one question.
    assert dict(table(result, "Importance").rows) == {"N": 0, "M": pytest.approx(0.375)}
    assert result.notes == [
        "The tree is right for 100.0% of cells it has not seen. Always answering B would be right "
        "for 75.0%"
    ]
    *lines, dots = result.figures[1]["data"]
    limit = (5 - plain.mean(m)) / plain.stdev(m)
    assert dots["text"] == [f"M ≤ {limit:.2f}?", "B", "T"]
    assert dots["x"] == [0.5, 0.25, 0.75] and dots["y"] == [0, -1, -1]
    assert dots["customdata"][1:] == ["30 cells, 100% B", "10 cells, 100% T"]
    assert [line["text"][1] for line in lines] == ["yes", "no"]
    assert lines[0]["x"] == [0.5, 0.375, 0.25] and lines[0]["y"] == [0, -0.5, -1]


# Regions


@pytest.mark.parametrize("show", ["Number of cells", "Percentage of each cell type"])
def test_cells_in_regions(show: str) -> None:
    samples = study()
    options = {"regions": "0, 2", "cell_types": kinds("T", "B"), "show": show, "model": "M"}
    result = run("statistics.cells_in_regions", samples, model(3), **options)
    found = iter(table(result, "Cells in regions").rows)
    for t, name in enumerate("TB"):
        drawn = []
        for sample in samples:
            own = sample.labels["M"][sample.gates[(name,)]].tolist()
            there = own.count(0) + own.count(2)
            percent = 100 * there / len(own)
            row = [sample.name, sample.group, name, len(own), there, pytest.approx(percent)]
            assert next(found) == row
            drawn.append(there if show == "Number of cells" else percent)
        dots = result.figures[t]["data"][-4:]
        np.testing.assert_allclose([d["y"][0] for d in dots], drawn)
        assert [d["x"] for d in dots] == [[1], [0], [1], [0]]


def test_prevalence_against_sample_values() -> None:
    samples = study()
    result = run("statistics.prevalence", samples, model(3), model="M", divide_by="2")
    share = []
    for sample in samples:
        own = sample.labels["M"].tolist()
        share.append([100 * own.count(r) / (len(own) - own.count(0)) for r in (1, 2, 3)])
    found = table(result, "Prevalence (% of assigned rows)")
    np.testing.assert_allclose([row[3:6] for row in found.rows], share)
    assert [row[:3] for row in found.rows] == [[s.name, s.group, s.annotation] for s in samples]
    assigned = [int((s.labels["M"] > 0).sum()) for s in samples]
    assert [row[6:] for row in found.rows] == [
        [a, len(s), len(s)] for a, s in zip(assigned, samples, strict=True)
    ]
    value = [s.annotation for s in samples]
    compared = [[own[r] for own in share] for r in range(3)]
    compared += [[100.0] * 4, compared[1], [100 / own[1] for own in share]]
    for row, percent in zip(table(result, "Correlation").rows, compared, strict=True):
        if len(set(percent)) == 1:
            assert row[1] == 4 and np.isnan(row[2:]).all()
            continue
        line = stats.linregress(value, percent)
        expected = [4, line.rvalue, line.rvalue**2, line.pvalue]
        np.testing.assert_allclose(np.array(row[1:], float), expected)
    line = stats.linregress(value, compared[0])
    drawn = next(f for f in result.figures if "R = " in f["layout"]["title"]["text"])
    assert (
        f"R = {line.rvalue:.2f}, R² = {line.rvalue**2:.2f}, p = {line.pvalue:.3g}"
        in (drawn["layout"]["title"]["text"])
    )
    np.testing.assert_allclose(drawn["data"][1]["x"], [1, 8])
    ends = [line.intercept + line.slope * v for v in (1, 8)]
    np.testing.assert_allclose(drawn["data"][1]["y"], ends)


def test_region_statistics() -> None:
    samples = study()
    everything = {"cell_types": kinds("T"), "channels": named("M"), "intensities": "Sum"}
    result = run("regions.statistics", samples, model(3), model="M", **everything)
    each = [
        [
            [plain.mean(s.gates[("T",)][s.labels["M"] == r].tolist()) for r in (1, 2, 3)],
            [plain.mean(values(s, "M", s.labels["M"] == r)) for r in (1, 2, 3)],
        ]
        for s in samples
    ]
    found = [row[2:] for row in table(result, "Mean of each region in each sample").rows]
    np.testing.assert_allclose(found, [[s[0][r], s[1][r]] for s in each for r in range(3)])
    for f in range(2):
        region = [plain.mean(s[f][r] for s in each) for r in range(3)]
        overall = plain.mean(plain.mean(s[f]) for s in each)
        highest = max(max(s[f]) for s in each)
        for title, expected in (
            ("Difference from mean", [v - overall for v in region]),
            ("Fold change from mean", [v / overall for v in region]),
            ("Fraction of maximum", [v / highest for v in region]),
        ):
            np.testing.assert_allclose(numbers(table(result, title))[f], expected)
            lines, heatmap = (g for g in result.figures if g["layout"]["title"]["text"] == title)
            np.testing.assert_allclose([line["y"][f] for line in lines["data"]], expected)
            np.testing.assert_allclose(heatmap["data"][0]["z"][f], expected)
    share = [[100 * (s.labels["M"] == r).sum() / (s.labels["M"] > 0).sum() for r in (1, 2, 3)]
             for s in samples]  # fmt: skip
    prevalence = table(result, "Prevalence (% of assigned rows)")
    np.testing.assert_allclose([row[1:4] for row in prevalence.rows], share)
    bars = figure(result, "Prevalence in each sample")["data"]
    np.testing.assert_allclose([bar["y"] for bar in bars], np.transpose(share))
    composition = figure(result, "Region 2")["data"]
    np.testing.assert_allclose(
        composition[-1]["y"], [plain.mean(s[f][1] for s in each) for f in (0, 1)]
    )


def test_region_heatmap_arranges_rows_by_region() -> None:
    sample = cells(X=np.arange(9), M=[1, 2, 3, 4, 5, 6, 7, 8, 0], N=-np.arange(9.0))
    sample.labels["M"] = np.array([2, 1, 0, 2, 3, 1, 2, 2, 1], np.int32)
    options = {"model": "M", "channels": named("M", "N"), "intensities": "Sum", "scale": "Linear"}
    options |= {"region_order": "3, 1", "row_order": "2, 1"}
    [drawn] = run("regions.heatmap", [sample], model(3), **options).figures
    picture, strip = drawn["data"]
    assert strip["z"][0].tolist() == [3, 1, 1, 1, 2, 2, 2, 2]
    assert picture["z"].tolist() == [[-4, -1, -5, -8, 0, -3, -6, -7], [5, 2, 6, 0, 1, 4, 7, 8]]
    assert drawn["layout"]["yaxis"]["ticktext"] == ["N", "M"]
    [even] = run("regions.heatmap", [sample], model(3), even_regions=True, **options).figures
    assert even["data"][1]["z"][0].tolist() == [3, 1, 2]
    only = options | {"channels": named("M"), "row_order": "", "scale": "Log"}
    [logged] = run("regions.heatmap", [sample], model(3), **only).figures
    picture = logged["data"][0]
    np.testing.assert_allclose(picture["z"][0], np.log([5, 2, 6, np.nan, 1, 4, 7, 8]))
    assert picture["zmin"] == 0 and picture["zmax"] == pytest.approx(math.log(8))


@pytest.mark.parametrize("outside", [False, True])
def test_region_interactions(outside: bool) -> None:
    random = np.random.default_rng(1)
    sample = cells(X=random.uniform(0, 300, 900), Y=random.uniform(0, 200, 900))
    hoods = sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    labels = hoods.labels["M"] = random.integers(0, 4, len(hoods)).astype(np.int32)
    labels[hoods.channels["X"] < 100] = 1
    ids = [0, 1, 2, 3] if outside else [1, 2, 3]
    options = {"model": "M", "include_unassigned": outside, "threshold": 25}
    result = run("regions.interactions", [sample], model(3, "raster"), **options)
    place = list(zip(hoods.channels["X"], hoods.channels["Y"], labels.tolist(), strict=True))
    place = [p for p in place if p[2] in ids]
    expected = np.zeros((len(ids), len(ids)))
    for a, region in enumerate(ids):
        each = []
        for i, (x, y, own) in enumerate(place):
            if own == region:
                near = [q[2] for j, q in enumerate(place)
                        if i != j and math.dist((x, y), q[:2]) <= 30 + 1e-6]  # fmt: skip
                each.append([near.count(b) / len(near) for b in ids])
        expected[:, a] = 100 * np.mean(each, axis=0)
    np.testing.assert_allclose(numbers(table(result, "S (%)")), expected)
    *lines, dots = figure(result, "S: shared borders")["data"]
    links = {
        (a, b): max(expected[a, b], expected[b, a])
        for a in range(len(ids)) for b in range(a + 1, len(ids))
    }  # fmt: skip
    links = {pair: share for pair, share in links.items() if share >= 25}
    assert 0 < len(links) == len(lines)
    for ((a, b), share), line in zip(links.items(), lines, strict=True):
        assert line["name"].endswith(f": {share:.1f}%")
        assert line["line"]["width"] == pytest.approx(0.5 + 9 * share / max(links.values()))
        np.testing.assert_allclose(line["x"], dots["x"][[a, b]])
    sizes = [labels.tolist().count(i) for i in ids]
    assert dots["customdata"].tolist() == sizes
    areas = (dots["marker"]["size"] - 8) ** 2  # A circle's area follows its number of rows.
    np.testing.assert_allclose(areas / areas.max(), np.array(sizes) / max(sizes))


def test_the_network_puts_neighbours_together() -> None:
    # Bands from left to right, so each region touches only the next.
    sample = cells(X=np.linspace(0, 400, 800), Y=np.tile([0, 40], 400))
    hoods = sample.neighbourhoods["raster"] = raster_scan(sample, 20, silent)
    hoods.labels["M"] = np.minimum(hoods.channels["X"] // 100 + 1, 4).astype(np.int32)
    result = run("regions.interactions", [sample], model(4, "raster"), model="M")
    *lines, dots = figure(result, "S: shared borders")["data"]
    assert len(lines) == 3
    place = np.column_stack([dots["x"], dots["y"]])
    apart = np.linalg.norm(place[:, None] - place[None], axis=2)
    touching = [apart[a, b] for a, b in pairwise(range(4))]
    assert max(touching) < min(apart[0, 2], apart[1, 3]) and apart[0, 3] == apart.max()
    assert min(touching) > 0.1


def test_region_maps_put_each_region_in_its_place() -> None:
    regions = model(3, "raster")
    regions.colours = ["#111111", "#222222", "#333333"]
    sample = cells(X=[0, 30, 0, 30], Y=[0, 0, 20, 20], Z=[0, 0, 0, 40])
    hoods = raster_scan(sample, 20, silent, spheres=True)
    place = list(zip(*(hoods.channels[a] for a in "XYZ"), strict=True))
    labels = np.array([(x + 3 * y + z) / 10 % 4 for x, y, z in place]).astype(np.int32)
    drawn = region_map("Map", hoods, labels, regions)["data"][0]
    # A thick sample shows its middle layer. Nothing is drawn outside the regions.
    for i, y in enumerate(drawn["y"]):
        for j, x in enumerate(drawn["x"]):
            expected = labels[place.index((x, y, 20))]
            np.testing.assert_equal(drawn["z"][i, j], expected or np.nan)
    assert [drawn["zmin"], drawn["zmax"]] == [0.5, 3.5]
    assert drawn["colorbar"] == {"tickvals": [1, 2, 3], "ticktext": regions.names}
    edges = [edge for edge, _ in drawn["colorscale"]]
    np.testing.assert_allclose(edges, [0, 1 / 3, 1 / 3, 2 / 3, 2 / 3, 1])
    assert [colour for _, colour in drawn["colorscale"]] == [
        c for c in regions.colours for _ in "12"
    ]
    regions.data = "cells"
    dots = region_map("Map", sample, np.array([2, 0, 1, 2], np.int32), regions)["data"]
    assert [[d["name"], d["x"].tolist(), d["y"].tolist()] for d in dots] == [
        ["Region 1", [0], [20]], ["Region 2", [0, 30], [0, 20]], ["Region 3", [], []]
    ]  # fmt: skip


def test_logarithms_put_zero_just_below_the_rest() -> None:
    values = np.array([[10.0, 1], [0, 5], [-3, 0], [100, np.nan], [0.1, 9]])
    found = _log_with_zeros(values, np.array([True, True, True, True, False]))
    below = math.log(10) - 1  # The last row is smaller, but is not one of those compared.
    first = [math.log(10), below, below, math.log(100), math.log(0.1)]
    np.testing.assert_allclose(found[:, 0], first)
    np.testing.assert_allclose(found[:, 1], [0, math.log(5), -1, np.nan, math.log(9)])


# Correlation


def chosen(samples: list[Sample], regions: tuple[int, ...] = (1, 2, 3)) -> tuple[Any, Any]:
    """The rows that can be used: inside these regions, and with every value."""
    x = np.vstack([np.column_stack([s.gates[("T",)], s.channels["M"], s.channels["N"]])
                   for s in samples]).astype(float)  # fmt: skip
    labels = np.concatenate([s.labels["M"] for s in samples])
    good = np.isin(labels, regions) & np.isfinite(x).all(axis=1)
    return x[good], labels[good]


CORRELATED = {
    "model": "M", "cell_types": kinds("T"), "channels": named("M", "N"), "intensities": "Sum",
    "handling": "All samples together",
}  # fmt: skip


@pytest.mark.parametrize("method", ["Pearson", "Spearman", "Kendall"])
def test_correlations(method: str) -> None:
    samples = study()
    result = run("statistics.correlation", samples, model(3), method=method, **CORRELATED)
    x, _ = chosen(samples)
    known = {"Pearson": stats.pearsonr, "Spearman": stats.spearmanr, "Kendall": stats.kendalltau}
    for a in range(3):
        for b in range(3):
            r, p = (numbers(found)[a, b] for found in result.tables)
            if a == b:
                assert r == pytest.approx(1) and np.isnan(p)
            else:
                np.testing.assert_allclose([r, p], known[method](x[:, a], x[:, b]), rtol=1e-6)


def test_other_ways_to_compare() -> None:
    samples = study()
    x, labels = chosen(samples)
    mean = x.mean(axis=0)
    spread = (x - mean).T @ (x - mean)
    regions = [x[labels == r].mean(axis=0) - mean for r in (1, 2, 3)]
    for method, expected in {
        "Covariance": spread / (len(x) - 1),
        "Cross products": x.T @ x / len(x),
        "Fold change weighted average": spread / len(x) / mean[:, None],
        "Average in each region": np.array([mean, *regions]),
    }.items():
        result = run("statistics.correlation", samples, model(3), method=method, **CORRELATED)
        np.testing.assert_allclose(numbers(result.tables[0]), expected, err_msg=method)


def test_differences_are_the_first_minus_each_other() -> None:
    samples = study()[:2]
    options = CORRELATED | {
        "handling": "Each sample",
        "regions": "1 | 2, 3",
        "method": "Covariance",
    }
    result = run("statistics.correlation", samples, model(3), **options)
    each = {
        (s.name, title): np.cov(chosen([s], regions)[0], rowvar=False)
        for s in samples
        for title, regions in (("Region 1", (1,)), ("Region 2, Region 3", (2, 3)))
    }
    first, other, second, last = each.values()
    found = {t.title: numbers(t) for t in result.tables if " minus " in t.title}
    a, b = "Region 1", "Region 2, Region 3"
    assert list(found) == [
        f"A, {a} minus A, {b}", f"B, {a} minus B, {b}", f"A, {a} minus B, {a}",
        f"A, {b} minus B, {b}"
    ]  # fmt: skip
    expected = [first - other, second - last, first - second, other - last]
    np.testing.assert_allclose(list(found.values()), expected)


def test_a_confidence_interval_keeps_what_is_close_to_usual() -> None:
    random = np.random.default_rng(2)
    a = random.normal(5, 2, 2000)
    sample = cells(X=a * 0, M=a, N=3 * a + random.normal(0, 1, 2000))
    sample.labels["M"] = np.ones(2000, np.int32)
    options = {"model": "M", "channels": named("M", "N"), "intensities": "Sum", "middle": 0.8}
    result = run("statistics.correlation", [sample], model(1), method="Covariance", **options)
    x = np.column_stack([sample.channels["M"], sample.channels["N"]])
    off = x - x.mean(axis=0)
    distance = np.einsum("ij,jk,ik->i", off, np.linalg.inv(np.cov(x, rowvar=False)), off)
    kept = x[distance <= -2 * math.log(1 - 0.8)]  # Chi-squared with two degrees of freedom.
    np.testing.assert_allclose(numbers(result.tables[0]), np.cov(kept, rowvar=False))
    assert f"kept {len(kept):,} of 2,000 rows" in result.notes[0]
    assert len(kept) / 2000 == pytest.approx(0.8, abs=0.03)


def test_pair_plots_show_the_rows_of_each_region() -> None:
    sample = study()[0]
    options = {"model": "M", "channels": named("M", "N"), "intensities": "Sum"}
    [drawn] = run(
        "statistics.correlation", [sample], model(3), method="Pair plots", **options
    ).figures
    keep = np.isfinite(sample.channels["M"])
    m, n, labels = (
        v[keep] for v in (sample.channels["M"], sample.channels["N"], sample.labels["M"])
    )
    data = {(t["xaxis"], t["yaxis"], t["name"]): t for t in drawn["data"]}
    assert len(data) == 12
    edges = np.linspace(m[labels > 0].min(), m[labels > 0].max(), 20)
    for r in (1, 2, 3):
        name = f"Region {r}"
        for axes, x, y in ((("x2", "y2"), n, m), (("x3", "y3"), m, n)):
            np.testing.assert_allclose(data[*axes, name]["x"], x[labels == r])
            np.testing.assert_allclose(data[*axes, name]["y"], y[labels == r])
        bars = data["x", "y", name]
        count = np.histogram(m[labels == r], edges)[0]
        np.testing.assert_allclose(bars["y"], count / (labels == r).sum(), atol=1e-9)
        np.testing.assert_allclose(bars["x"], (edges[1:] + edges[:-1]) / 2)
    layout = drawn["layout"]
    assert [layout[f"{a}axis3"]["title"]["text"] for a in "xy"] == ["M", "N"]
    # No panel overlaps another.
    assert layout["xaxis"]["domain"][1] < layout["xaxis2"]["domain"][0]
    assert layout["yaxis3"]["domain"][1] < layout["yaxis"]["domain"][0]


# Everyday plots


@pytest.mark.parametrize(
    "height", ["Number of cells", "Percentage of cells", "Fraction of the tallest"]
)
@pytest.mark.parametrize("scale", ["Linear", "Log"])
def test_histogram(height: str, scale: str) -> None:
    samples = study()
    options = {"channel": "M", "bins": 7, "height": height, "scale": scale}
    result = run("simple_plots.histogram", samples, cell_types=kinds("T", "B"), **options)
    each = [values(s, "M", s.gates[(t,)]) for s in samples for t in "TB"]
    if scale == "Log":
        each = [[math.log10(v) for v in own] for own in each]
    low, high = min(map(min, each)), max(map(max, each))
    step = (high - low) / 7
    expected = []
    for own in each:
        count = [0.0] * 7
        for v in own:
            count[min(int((v - low) / step), 6)] += 1
        whole = {"N": 1, "P": len(own) / 100, "F": max(count)}[height[0]]
        expected.append([c / whole for c in count])
    middle = [low + (i + 0.5) * step for i in range(7)]
    middle = [10**m for m in middle] if scale == "Log" else middle
    found = table(result, "Histogram")
    np.testing.assert_allclose(found.rows, np.transpose([middle, *expected]))
    assert found.columns[1:4] == ["A, T", "A, B", "B, T"]
    np.testing.assert_allclose([line["y"] for line in result.figures[0]["data"]], expected)


@pytest.mark.parametrize("window", [2, 5, 6])
@pytest.mark.parametrize("method", ["Moving average", "Gaussian"])
def test_smoothed_trend(method: str, window: int) -> None:
    sample = study()[1]
    options = {"x": "X", "y": "N", "method": method, "window": window}
    result = run("simple_plots.trend", [sample], **options)
    order = np.argsort(sample.channels["X"])
    y = sample.channels["N"][order]
    expected = []
    for i in range(len(y)):
        # As many before as after, and one more before if the number is even.
        near = [j for j in range(i - window // 2, i + (window - 1) // 2 + 1) if 0 <= j < len(y)]
        weight = [math.exp(-0.5 * ((j - i) / (window / 5)) ** 2) if method == "Gaussian" else 1
                  for j in near]  # fmt: skip
        expected.append(sum(w * y[j] for w, j in zip(weight, near, strict=True)) / sum(weight))
    found = np.array(result.tables[0].rows)
    np.testing.assert_allclose(found[:, 0], sample.channels["X"][order])
    np.testing.assert_allclose(found[:, 1], expected)


def test_density_maps() -> None:
    random = np.random.default_rng(3)
    # Three times as many cells around (20, 70) as around (80, 30).
    at = np.repeat([[20, 70], [80, 30]], [3000, 1000], axis=0) + random.normal(0, 4, (4000, 2))
    sample = cells(X=at[:, 0], Y=at[:, 1])
    [squares] = run("simple_plots.density", [sample], style="Number in each square").figures
    picture = squares["data"][0]
    x, y = np.meshgrid(picture["x"], picture["y"])
    assert picture["z"].sum() == 4000
    assert picture["z"][(x < 50) & (y > 50)].sum() == pytest.approx(3000, abs=3)
    [smooth] = run("simple_plots.density", [sample], style="Smooth picture").figures
    picture = smooth["data"][0]
    x, y = np.meshgrid(picture["x"], picture["y"])
    rank = picture["z"]
    top = np.unravel_index(rank.argmax(), rank.shape)
    assert rank.max() == pytest.approx(100) and rank.min() >= 0
    assert [x[top], y[top]] == [pytest.approx(20, abs=3), pytest.approx(70, abs=3)]
    # About a quarter of the cells are in the sparser group, so its top is near there or lower.
    other = rank[(x > 50) & (y < 50)].max()
    assert 30 < other < 75
    # A normal group has half of its cells within 1.18 deviations. Blurring widens it a little.
    half = rank[np.abs(np.hypot(x - 20, y - 70) - 1.18 * 4) < 0.3].mean()
    assert half == pytest.approx(100 - 50 * 0.75, abs=8)


def test_cells_per_neighbourhood() -> None:
    sample = study()[2]
    hoods = sample.neighbourhoods["raster"] = raster_scan(sample, 20, silent)
    for counts in ("Number of cells", "Composition"):
        options = {"cell_types": kinds("T", "B"), "counts": counts}
        result = run("simple_plots.cells_per_neighbourhood", [sample], **options)
        for name, drawn in zip("TB", result.figures, strict=True):
            picture = drawn["data"][0]
            assert picture["z"].size == len(hoods)
            for i, y in enumerate(picture["y"]):
                for j, x in enumerate(picture["x"]):
                    near = np.hypot(sample.channels["X"] - x, sample.channels["Y"] - y) < 20
                    own = (near & sample.gates[(name,)]).sum()
                    if counts == "Composition":
                        own = own / near.sum() if near.any() else math.nan
                    np.testing.assert_allclose(picture["z"][i, j], own)
