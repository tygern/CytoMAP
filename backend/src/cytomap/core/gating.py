"""Gate membership."""

import numpy as np
import shapely
from numpy.typing import NDArray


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
