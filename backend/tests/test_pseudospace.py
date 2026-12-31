"""Rows arranged along a line by what they hold, and averaged along it."""

import math
from typing import Any

import numpy as np
import pytest
from helpers import App, cells, column, kinds, mixed_tissue, named, places, run

from cytomap.analyses import statistics
from cytomap.analyses.statistics import smooth_rows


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


def pseudospace(values: list[Any], **more: Any) -> list[Any]:
    sample = cells(gates={"T": np.arange(len(values)) % 2}, M=values, Order=range(len(values)))
    options = {"data": "cells", "sort_channels": named("Order"), "intensities": "Sum"}
    result = App(sample).ok("statistics.pseudospace", **options, **more)
    return [row[1] for row in result["tables"][0]["rows"]]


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
    hoods = places([[0, 0, 0], [100, 0, 0], [50, 0, 0]])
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


def test_pseudospace_does_not_put_standardised_values_on_a_log_scale() -> None:
    line = pseudospace([1, 2, 3, 4], channels=named("M"), smoothing=1, scale="Log")
    assert line[-1] == 1 and line[0] == pytest.approx(math.log(2) / math.log(5))
    sample = cells(M=[1, 2, 3, 4], Order=range(4))
    options = {"data": "cells", "sort_channels": named("Order"), "channels": named("M")}
    result = App(sample).ok(
        "statistics.pseudospace", **options, intensities="Standardised", scale="Log", smoothing=1
    )
    assert result["tables"][0]["rows"][0][1] == pytest.approx(-1)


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


def test_pseudospace_keeps_low_rows_and_leaves_out_blank_ones() -> None:
    sample = mixed_tissue()
    sample.channels["Size"][:100] = np.nan
    result = run(
        "statistics.pseudospace", [sample], data="cells", channels=named("CD3"),
        sort_channels=named("Size"), intensities="Standardised", smoothing=1,
    )  # fmt: skip
    cd3, size = sample.channels["CD3"], sample.channels["Size"]
    z = (cd3 - cd3.mean()) / cd3.std(ddof=1)
    expected = z[100:][np.argsort(size[100:], kind="stable")]
    rows = np.array(result.tables[0].rows)
    np.testing.assert_allclose(rows[:, 1], expected / expected.max())
    assert "100 cells without a value to arrange by" in result.notes[0]


def test_pseudospace_can_arrange_in_steps_and_smooth_separately() -> None:
    sample = mixed_tissue()
    result = run(
        "statistics.pseudospace", [sample], data="cells", channels=named("CD3", "Size"),
        sort_types=kinds("T"), sort_channels=named("Size"), sort_steps="2, 1",
        smooth_each="1, 9", intensities="Sum",
    )  # fmt: skip
    size, t = sample.channels["Size"], sample.gates[("T",)]
    place = np.lexsort([size, t])
    rows = np.array(result.tables[0].rows)
    cd3 = sample.channels["CD3"][place]
    np.testing.assert_allclose(rows[:, 1], cd3 / cd3.max())
    smooth = statistics.smooth_rows(size[place], 9)
    np.testing.assert_allclose(rows[:, 2], smooth / smooth.max())
    with pytest.raises(ValueError, match="write 2 whole numbers"):
        run(
            "statistics.pseudospace", [sample], data="cells", channels=named("CD3", "Size"),
            sort_types=kinds("T"), smooth_each="5",
        )  # fmt: skip
