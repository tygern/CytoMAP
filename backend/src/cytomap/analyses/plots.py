"""Build Plotly figures as plain dictionaries."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from cytomap.analyses.base import DataTable, Figure

DIVERGING = [
    "#053061", "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7",
    "#fddbc7", "#f4a582", "#d6604d", "#b2182b", "#67001f",
]  # fmt: skip
SEQUENTIAL = DIVERGING[5:]
CATEGORICAL = [
    "#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9",
    "#7a5195", "#8c564b", "#5a7d2a", "#444444",
]  # fmt: skip
MARKERS = ["circle", "square", "x", "star", "circle-open", "diamond", "cross"]
POINT_LIMIT = 5000
Axis = str | dict[str, Any]


def figure(title: str, data: Sequence[Any], x: Axis = "", y: Axis = "", **layout: Any) -> Figure:
    def axis(given: Axis) -> dict[str, Any]:
        settings = {"title": {"text": given}} if isinstance(given, str) else given
        return {"automargin": True, **settings}

    return {
        "data": list(data),
        "layout": {"title": {"text": title}, "xaxis": axis(x), "yaxis": axis(y), **layout},
    }


def colourscale(colours: Sequence[str]) -> list[list[Any]]:
    return [[i / (len(colours) - 1), colour] for i, colour in enumerate(colours)]


def heatmap(
    title: str,
    values: np.ndarray,
    columns: Sequence[str],
    rows: Sequence[str],
    *,
    label: str = "",
    centre: float | None = None,
    limits: tuple[float, float] | None = None,
    show_values: bool = True,
    x: str = "",
    y: str = "",
) -> Figure:
    """Rows run from top to bottom. With ``centre``, colours are balanced around that value."""
    trace: dict[str, Any] = {
        "type": "heatmap",
        "z": values,
        "x": list(range(len(columns))),
        "y": list(range(len(rows))),
        "colorscale": colourscale(SEQUENTIAL if centre is None else DIVERGING),
        "colorbar": {"title": {"text": label, "side": "right"}},
        "hoverongaps": False,
        "customdata": [[f"{row}, {column}" for column in columns] for row in rows],
        "hovertemplate": "%{customdata}: %{z:.4g}<extra></extra>",
    }
    if show_values and values.size <= 900:
        trace["texttemplate"] = "%{z:.3g}"
    if centre is not None and limits is None:
        finite = values[np.isfinite(values)]
        reach = float(np.abs(finite - centre).max()) if finite.size else 1.0
        limits = (centre - (reach or 1), centre + (reach or 1))
    if limits is not None:
        trace["zmin"], trace["zmax"] = limits
    return figure(
        title,
        [trace],
        {"title": {"text": x}, **ticks(columns)},
        {"title": {"text": y}, **ticks(rows), "autorange": "reversed"},
    )


def ticks(names: Sequence[str]) -> dict[str, Any]:
    """Name positions 0, 1, 2… so that repeated names stay separate."""
    return {"tickmode": "array", "tickvals": list(range(len(names))), "ticktext": list(names)}


QUARTILE_NOTE = (
    "Quartiles in the boxes and the table follow Hazen's rule, as MATLAB's do. Programs with "
    "another rule give slightly different ones when there are few values"
)


def quartiles(values: np.ndarray) -> list[float]:
    """The one rule for every box and table: Hazen's, which MATLAB and Plotly use."""
    found: list[float] = np.quantile(values, [0.25, 0.5, 0.75], method="hazen").tolist()
    return found


def box(values: np.ndarray, at: float, name: str, colour: str = "#444444") -> dict[str, Any]:
    """A box worked out here, so that every value need not be sent to the interface."""
    values = values[np.isfinite(values)]
    if not len(values):
        return {"type": "box", "x": [at], "y": [None], "name": name}
    low, middle, high = quartiles(values)
    reach = 1.5 * (high - low)
    return {
        "type": "box",
        "x": [at],
        "name": name,
        "q1": [low],
        "median": [middle],
        "q3": [high],
        "lowerfence": [values[values >= low - reach].min()],
        "upperfence": [values[values <= high + reach].max()],
        "mean": [values.mean()],
        "marker": {"color": colour},
        "showlegend": False,
    }


def points(
    x: Any, y: Any, name: str, colour: str | None = None, mode: str = "markers", **more: Any
) -> dict[str, Any]:
    """Avoid "scattergl": browsers allow few WebGL drawings at once, and the main plot needs one."""
    trace = {"type": "scatter", "x": x, "y": y, "name": name, "mode": mode, **more}
    if colour:
        trace.setdefault("marker", {}).setdefault("color", colour)
        if "lines" in mode:
            trace.setdefault("line", {}).setdefault("color", colour)
    return trace


def thin(n: int, limit: int = POINT_LIMIT, seed: int = 0) -> np.ndarray:
    """Which of ``n`` points to draw, in order."""
    if n <= limit:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, limit, replace=False))


def matrix_table(
    title: str, values: np.ndarray, columns: Sequence[str], rows: Sequence[str], corner: str = ""
) -> DataTable:
    return DataTable(
        title,
        [corner, *columns],
        [[name, *row] for name, row in zip(rows, values.tolist(), strict=True)],
    )
