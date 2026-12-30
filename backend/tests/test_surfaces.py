"""Check surfaces against slow, obvious calculations."""

import numpy as np
import pytest
import shapely

from cytomap.core import surfaces
from cytomap.core.neighbourhoods import effective_size, raster_scan
from cytomap.core.progress import silent
from cytomap.core.sample import Sample, Surface


def even_odd(shape: Surface, points: np.ndarray) -> np.ndarray:
    result = np.zeros(len(points), dtype=bool)
    for (x1, y1), (x2, y2) in shape.points[shape.faces]:
        crosses = (y1 > points[:, 1]) != (y2 > points[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            at = (x2 - x1) * (points[:, 1] - y1) / (y2 - y1) + x1
        result ^= crosses & (points[:, 0] < at)
    return result


def outline(corners: list[tuple[float, float]]) -> Surface:
    n = len(corners)
    faces = np.array([[i, (i + 1) % n] for i in range(n)], dtype=np.int32)
    return Surface(np.array(corners, dtype=float), faces, 0, 0, 1)


def test_a_gap_between_pieces_that_touch_at_corners_is_outside() -> None:
    squares = [(1, 0), (0, 1), (2, 1), (1, 2)]
    points, faces = [], []
    for x, y in squares:
        start = len(points)
        points += [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]
        faces += [(start + i, start + (i + 1) % 4) for i in range(4)]
    shape = Surface(np.array(points, float), np.array(faces, np.int32), 4, 16, 1)
    test = np.array([[1.5, 1.5], [1.5, 0.5], [0.5, 0.5], [2.5, 1.4]])
    assert surfaces.inside(shape, test).tolist() == [False, True, False, True]


def test_inside_matches_counting_crossings() -> None:
    random = np.random.default_rng(0)
    shape = surfaces.alpha_shape(random.uniform(0, 100, (1500, 2)), 2.2)
    test = random.uniform(-5, 105, (4000, 2))
    np.testing.assert_array_equal(surfaces.inside(shape, test), even_odd(shape, test))


def test_distance_is_to_the_edge_not_the_nearest_corner() -> None:
    square = outline([(0, 0), (1000, 0), (1000, 1000), (0, 1000)])
    found = surfaces.signed_distance(square, np.array([[500, 10], [500, -10], [np.nan, 0]]))
    assert found[:2].tolist() == [10, -10] and np.isnan(found[2])


def test_distance_to_a_solid() -> None:
    corners = np.array(np.meshgrid([0, 100], [0, 100], [0, 100])).reshape(3, -1).T.astype(float)
    cube = surfaces.alpha_shape(corners, 1000, axes=("X", "Y", "Z"))
    test = np.random.default_rng(0).uniform(-50, 150, (3000, 3))
    out = np.linalg.norm(np.maximum(np.maximum(-test, test - 100), 0), axis=1)
    deep = np.minimum(test, 100 - test).min(axis=1)
    expected = np.where(deep >= 0, deep, -out)
    np.testing.assert_allclose(surfaces.signed_distance(cube, test), expected, atol=1e-9)


@pytest.mark.parametrize("radius", [5, 40])
def test_cutting_removes_exactly_what_is_inside(radius: float) -> None:
    around = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    square = outline([(0, 0), (1000, 0), (1000, 1000), (0, 1000)])
    ring = np.column_stack([np.cos(around), np.sin(around)]) * radius + 500
    circle = outline([tuple(p) for p in ring])
    area = shapely.Polygon(ring).area
    rest = surfaces.cut(square, circle, False, np.empty((0, 2)))
    assert rest.size == pytest.approx(1e6 - area)
    assert surfaces.inside(rest, np.array([[500, 500], [500, 10]])).tolist() == [False, True]
    assert surfaces.cut(square, circle, True, np.empty((0, 2))).size == pytest.approx(area)
    with pytest.raises(ValueError, match="Nothing is left"):
        surfaces.cut(circle, square, False, np.empty((0, 2)))


def test_cutting_a_solid() -> None:
    random = np.random.default_rng(0)
    cells = random.uniform(0, 100, (6000, 3))
    box = surfaces.alpha_shape(cells, 1000, axes=("X", "Y", "Z"))
    half = surfaces.alpha_shape(cells[cells[:, 0] < 50], 1000, axes=("X", "Y", "Z"))
    rest = surfaces.cut(box, half, False, cells)
    assert rest.size == pytest.approx(box.size - half.size, rel=0.05)
    assert not surfaces.inside(rest, np.array([[20.0, 50, 50]]))[0]


def test_thin_sections_are_measured_as_area_times_thickness() -> None:
    random = np.random.default_rng(0)
    cells = random.uniform(0, 1, (30_000, 3)) * [3000, 2000, 16]
    assert surfaces.tissue_size(cells) == pytest.approx(3000 * 2000 * 16, rel=0.03)


@pytest.mark.parametrize("thickness", [0, 16, 200])
def test_density_inside_the_tissue_is_even_up_to_the_edges(thickness: float) -> None:
    random = np.random.default_rng(0)
    n = 40_000
    side, radius = 1000, 60
    sample = Sample(
        name="S",
        channels={
            "X": random.uniform(0, side, n),
            "Y": random.uniform(0, side, n),
            "Z": random.uniform(0, thickness, n),
        },
    )
    hoods = raster_scan(sample, radius, silent)
    true = n / (side**2 * (thickness or 1)) * 1000 ** (3 if thickness else 2)
    density = hoods.counts / effective_size(sample, hoods, silent)
    x, y = hoods.channels["X"], hoods.channels["Y"]
    edge = np.minimum(np.minimum(x, side - x), np.minimum(y, side - y)) < 10
    assert np.median(density[edge]) == pytest.approx(true, rel=0.12)
    assert np.median(density[~edge]) == pytest.approx(true, rel=0.04)


def test_sparse_tissue_is_not_mistaken_for_dense() -> None:
    random = np.random.default_rng(0)
    sample = Sample(
        name="S",
        channels={"X": random.uniform(0, 4000, 8000), "Y": random.uniform(0, 4000, 8000)},
    )
    sample.channels["Z"] = np.zeros(8000)
    hoods = raster_scan(sample, 50, silent)
    middle = ((hoods.positions()[:, :2] > 100) & (hoods.positions()[:, :2] < 3900)).all(axis=1)
    density = hoods.counts / effective_size(sample, hoods, silent)
    assert density[middle].mean() == pytest.approx(500, rel=0.03)


def test_a_tiny_radius_is_refused_before_it_fills_the_memory() -> None:
    sample = Sample(name="S", channels={a: np.array([0.0, 5000]) for a in "XYZ"})
    with pytest.raises(ValueError, match="larger radius"):
        raster_scan(sample, 0.5, silent)
