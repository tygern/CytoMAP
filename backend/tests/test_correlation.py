"""Correlations, and the ellipses and p-values that go with them."""

import itertools
from typing import Any

import numpy as np
import pytest
from helpers import App, cells, mixed_tissue, model, named, put_regions, run, table
from scipy import stats

from cytomap.core.sample import Sample


def two_populations() -> tuple[Sample, np.ndarray]:
    random = np.random.default_rng(0)
    a = np.concatenate([random.normal(0, 1, 2000), random.normal(50, 1, 100)])
    b = np.concatenate([random.normal(0, 1, 2000), random.normal(50, 1, 100)])
    return cells(A=a, B=b), np.repeat([0, 1], [2000, 100])


def test_a_confidence_ellipse_describes_only_the_chosen_region() -> None:
    sample, labels = two_populations()
    app = App(sample)
    put_regions(app, labels)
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
    put_regions(app, np.ones(500))
    options = {"model": "R", "intensities": "Sum", "middle": 0.95, "method": "Covariance"}
    alone = app.ok("statistics.correlation", channels=named("A"), **options)
    both = app.ok("statistics.correlation", channels=named("A", "Twice"), **options)
    assert alone["tables"][0]["rows"][0][1] == pytest.approx(both["tables"][0]["rows"][0][1])


def test_undefined_values_outside_the_region_are_not_reported_for_it() -> None:
    app = App(cells(A=[1, 2, 3, 5, np.nan], B=[2, 1, 4, 3, 1]))
    put_regions(app, [1, 1, 1, 1, 0])
    result = app.ok("statistics.correlation", model="R", channels=named("A", "B"))
    assert not any("undefined" in note for note in result["notes"])


def spearman(x: Any, y: Any, method: str = "Spearman") -> tuple[float, dict[str, Any]]:
    app = App(cells(P=x, Q=y))
    put_regions(app, np.ones(len(x)))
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


def test_correlation_notes_match_the_data() -> None:
    sample = mixed_tissue()
    sample.labels["M"] = np.ones(len(sample), dtype=np.int32)
    sample.channels["Same"] = np.full(len(sample), 0.1)
    result = run(
        "statistics.correlation", [sample], model(1), model="M",
        channels=named("CD3", "Size", "Same"), intensities="Sum",
    )  # fmt: skip
    assert "Neighbourhoods overlap" not in " ".join(result.notes)
    matrix = np.array([row[1:] for row in result.tables[0].rows], dtype=float)
    expected = np.corrcoef(sample.channels["CD3"], sample.channels["Size"])[0, 1]
    np.testing.assert_allclose(matrix[0, 1], expected)
    assert np.isnan(matrix[2]).all()
