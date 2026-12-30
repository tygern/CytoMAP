import numpy as np
import pytest

from cytomap.core.gating import cells_in_polygon

SQUARE = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)


def test_boundary_counts_as_inside() -> None:
    x = np.array([5, 0, 10, 10.001, -1])
    y = np.array([5, 5, 10, 5, 5])
    assert cells_in_polygon(x, y, SQUARE).tolist() == [True, True, True, False, False]


def test_missing_positions_are_outside() -> None:
    assert not cells_in_polygon(np.array([np.nan]), np.array([5.0]), SQUARE).any()


@pytest.mark.parametrize("vertices", [SQUARE[:2], SQUARE[[0, 2, 1, 3]], np.full((3, 2), np.nan)])
def test_rejects_unusable_polygons(vertices: np.ndarray) -> None:
    with pytest.raises(ValueError):
        cells_in_polygon(np.zeros(1), np.zeros(1), vertices)
