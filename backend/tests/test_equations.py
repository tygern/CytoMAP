"""What equations work out, and which are refused."""

from typing import Any

import numpy as np
import pytest
from helpers import App, cells, points, run_on, small, two_places

from cytomap.analyses import manage
from cytomap.core.equations import evaluate, names_in
from cytomap.core.neighbourhoods import raster_scan
from cytomap.core.progress import silent


def test_equations() -> None:
    columns = {"CD4+ a": np.array([1.0, 4, 9]), "b": np.array([2.0, 2, 0])}
    for equation, expected in {
        "[CD4+ a] ./ ([b] + 1)": [1 / 3, 4 / 3, 9],
        "sqrt([CD4+ a]) ^ 2 - max([CD4+ a])": [-8, -5, 0],
        "([CD4+ a] > 2) & ~([b] == 0)": [0, 1, 0],
        "max([CD4+ a], [b])": [2, 4, 9],
        "3": [3, 3, 3],
    }.items():
        np.testing.assert_allclose(evaluate(equation, columns, 3), expected)


@pytest.mark.parametrize(
    "equation",
    ["__import__('os')", "[b].__class__", "b + 1", "(lambda: 1)()", "[b", "open([b])", "'a' * 9"],
)
def test_equations_cannot_run_code(equation: str) -> None:
    with pytest.raises(ValueError):
        evaluate(equation, {"b": np.ones(3)}, 3)


@pytest.mark.parametrize(
    ("equation", "expected"),
    [
        ("[a] > 5 & [b]", [0, 1, 0, 0]),
        ("[a] > 5 | [b]", [1, 1, 1, 0]),
        ("[a] > 5 && ~[b]", [0, 0, 1, 0]),
        ("2 ^ 3 ^ 2", [64] * 4),
        ("-2 ^ 2", [-4] * 4),
        ("2 ^ -1", [0.5] * 4),
        ("2 ^ -1 ^ 2", [0.25] * 4),
        ("1 | 0 & 0", [1] * 4),
        ("8 / 2 * 4 - 1 - 1", [14] * 4),
        ("~[b] == 0", [1, 1, 0, 0]),
        ("1 + 1 == 2", [1] * 4),
        ("[a] ~= 10", [1, 0, 0, 1]),
        ("[Area [µm²]] * 2.", [2, 4, 6, 8]),
        ("2.*[b]", [2, 2, 0, 0]),
        ("1e1 + .5", [10.5] * 4),
    ],
)
def test_matlab_order(equation: str, expected: list[float]) -> None:
    columns = {"a": [1, 10, 10, 1], "b": [1, 1, 0, 0], "Area [µm²]": [1, 2, 3, 4]}
    found = evaluate(equation, {k: np.array(v, float) for k, v in columns.items()}, 4)
    np.testing.assert_allclose(found, expected)


def test_unclear_equations_are_refused() -> None:
    assert names_in("[a] + [b [c]] + [a]") == ["a", "b [c]"]
    for equation in ("1 < 2 < 3", "[a", "", "(" * 1500, "1 2", "min(1, 2, 3)", "sqrt"):
        with pytest.raises(ValueError):
            evaluate(equation, {"a": np.ones(1)}, 1)


def test_arithmetic_on_comparisons_counts() -> None:
    columns = {"A": np.array([2.0, 2, 0]), "B": np.array([2.0, 0, 0])}

    def value(equation: str) -> list[float]:
        return evaluate(equation, columns, 3).tolist()

    assert value("([A]>1)+([B]>1)") == [2, 1, 0]
    assert value("([A]>1)-([B]>1)") == [0, 1, 0]
    assert value("-([A]>1)") == [-1, -1, 0]
    assert value("([A]>1)*([B]>1)") == [1, 0, 0]
    assert value("2^([A]>1)") == [2, 2, 1]
    assert value("abs([A]>1)+abs([B]>1)") == [2, 1, 0]
    assert value("([A]>1) & ~([B]>1)") == [0, 1, 0]
    assert value("([A]>1) + ([B]>1) == 2") == [1, 0, 0]


def test_blanks_stay_blank_in_equations() -> None:
    columns = {"M": np.array([4.0, 4, 4]), "D": np.array([2.0, 0, np.nan])}
    blank = np.nan
    for equation, expected in {
        "[M]/[D] > 1": [1, blank, blank],
        "~([M]/[D])": [0, blank, blank],
        "[M]/[D] & 0": [0, blank, blank],
        "1 | [M]/[D]": [1, blank, blank],
        "1 ^ ([M]/[D])": [1, blank, blank],
        "([M]/[D]) ^ 0": [1, blank, blank],
        "1 / ([M]/[D])": [0.5, blank, blank],
        "mean([M]/[D])": [2, 2, 2],
        "max([M]/[D])": [2, 2, 2],
        "sum(1/(0*[M]))": [blank, blank, blank],
    }.items():
        np.testing.assert_array_equal(evaluate(equation, columns, 3), expected, equation)
    infinite = {"M": np.array([1.0, np.inf])}
    np.testing.assert_array_equal(evaluate("[M] > 0", infinite, 2), [1, np.nan])


def test_undefined_results_are_blank() -> None:
    columns = {"A": np.array([1.0, 0, 4, -1]), "D": np.array([0.0, 0, 2, 0])}
    np.testing.assert_equal(evaluate("[A] / [D]", columns, 4), [np.nan, np.nan, 2, np.nan])
    np.testing.assert_equal(evaluate("log([D])", columns, 4)[0], np.nan)
    app = App(cells(X=[0, 1], A=[1, 4], D=[0, 2]))
    app.ok("manage.equation", name="R", equation="[A] / [D]")
    app.ok("neighbourhoods.neighbourhoods", radius=50)
    assert set(points(app, "R", data="raster")[0]) == {2}


def test_names_that_could_mean_two_things_are_refused() -> None:
    sample = two_places(M=[2] * 8, **{"M (cell type)": [7] * 8, "M (average)": [30] * 8})
    sample.gates[("M",)] = np.arange(8) % 2 == 0
    app = App(sample)
    refused = app.run("manage.equation", name="A", equation="[M (cell type)]")
    assert "[M (cell type) (channel)]" in refused["message"]
    app.ok("manage.equation", name="A", equation="[M (cell type) (channel)]")
    assert sample.channels["A"].tolist() == [7] * 8
    app.ok("manage.equation", name="B", equation="[M (average)]")
    assert sample.channels["B"].tolist() == [30] * 8

    app.ok("neighbourhoods.neighbourhoods", radius=20)
    table = sample.neighbourhoods["raster"]
    used = table.counts > 0
    refused = app.run("manage.equation", data="raster", name="C", equation="[M (average)]")
    assert "[M (channel) (average)]" in refused["message"]
    app.ok("manage.equation", data="raster", name="C", equation="[M (channel) (average)]")
    made = app.project.samples[0].neighbourhoods["raster"].channels["C"]
    assert set(made[used]) == {2}


@pytest.mark.parametrize("data", ["cells", "raster"])
def test_equations_cannot_replace_positions(data: Any) -> None:
    sample = small()
    sample.neighbourhoods["raster"] = raster_scan(sample, 10, silent)
    for name in ("X", "Z", "Cells per neighbourhood"):
        with pytest.raises(ValueError, match="cannot be replaced"):
            run_on(
                manage.equation,
                lambda samples, name=name: manage.EquationOptions(
                    samples=samples, data=data, name=name, equation="1", replace=True
                ),
                sample,
            )


def test_neighbourhood_equations_are_not_averaged_again() -> None:
    sample = small()
    hoods = sample.neighbourhoods["raster"] = raster_scan(sample, 10, silent)
    share = "[T] / [Cells per neighbourhood]"
    run_on(
        manage.equation,
        lambda s: manage.EquationOptions(samples=s, data="raster", name="Share", equation=share),
        sample,
    )
    np.testing.assert_array_equal(hoods.average("Share"), hoods.channels["Share"])
