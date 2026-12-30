"""Gate membership."""

import numpy as np
import shapely
from numpy.typing import NDArray

from cytomap.core.sample import GateShape


def cells_in_polygon(
    x: NDArray[np.float64], y: NDArray[np.float64], vertices: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Return which cells are inside a polygon or on its boundary.

    The boundary counts as inside, matching MATLAB's ``inpolygon``.
    """
    if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3:
        raise ValueError("A polygon gate needs at least three (x, y) vertices")
    if not np.isfinite(vertices).all():
        raise ValueError("Polygon vertices must be finite")
    polygon = shapely.Polygon(vertices)
    if not polygon.is_valid:
        raise ValueError("Polygon edges must not cross each other")
    shapely.prepare(polygon)
    return np.asarray(shapely.intersects_xy(polygon, x, y), dtype=np.bool_)


def cells_in_shape(
    x: NDArray[np.float64], y: NDArray[np.float64], shape: GateShape
) -> NDArray[np.bool_]:
    """Which cells are inside a drawn gate. On a log axis, zero and below are outside."""
    corners = np.array(shape.points, dtype=np.float64)
    if corners.ndim != 2 or corners.shape[1] != 2:
        raise ValueError("A polygon gate needs at least three (x, y) vertices")
    columns = [np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)]
    for axis, log in enumerate(shape.log):
        if log:
            if (corners[:, axis] <= 0).any():
                raise ValueError("A gate on a log axis must stay above zero")
            corners[:, axis] = np.log10(corners[:, axis])
            values = columns[axis]
            columns[axis] = np.log10(np.where(values > 0, values, np.nan))
    return cells_in_polygon(columns[0], columns[1], corners)
