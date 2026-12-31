"""Check surfaces against slow, obvious calculations."""

import numpy as np
import pytest
import shapely
from helpers import App, T, overlapping_tissue, three_cells, tissue

from cytomap.core import distances, surfaces
from cytomap.core.editing import rename_channel, set_channel
from cytomap.core.neighbourhoods import effective_size, raster_scan
from cytomap.core.progress import silent
from cytomap.core.sample import Sample, Surface
from cytomap.core.surfaces import alpha_shape, inside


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


# Pieces and holes


random = np.random.default_rng(1)


def ring(dimensions: int) -> np.ndarray:
    grid = np.stack(np.meshgrid(*[np.arange(-10.0, 11)] * dimensions), axis=-1)
    points = grid.reshape(-1, dimensions)
    return points[np.linalg.norm(points, axis=1) >= 4]


@pytest.mark.parametrize("dimensions", [2, 3])
def test_surface_with_a_hole(dimensions: int) -> None:
    points = ring(dimensions)
    centre, far = np.zeros((1, dimensions)), np.full((1, dimensions), 10.5)
    hollow = surfaces.alpha_shape(points, 1.5)
    filled = surfaces.alpha_shape(points, 1.5, largest_hole=1000)
    assert not surfaces.inside(hollow, centre)[0] and surfaces.inside(filled, centre)[0]
    assert filled.size == pytest.approx(20**dimensions)
    assert filled.edge == pytest.approx(2 * dimensions * 20 ** (dimensions - 1))
    assert surfaces.inside(hollow, points).all()
    test = random.uniform(-12, 12, (3000, dimensions))
    np.testing.assert_array_equal(surfaces.inside(filled, test), (np.abs(test) <= 10).all(axis=1))
    assert (
        surfaces.signed_distance(filled, far)[0] < 0 < surfaces.signed_distance(filled, centre)[0]
    )
    assert surfaces.tissue_size(points) == pytest.approx(hollow.size, rel=0.2)


def test_surface_drops_small_pieces() -> None:
    points = np.vstack([ring(2), [[50, 50], [51, 50], [50, 51]]])
    assert surfaces.alpha_shape(points, 1.5).points.max() == 51
    assert surfaces.alpha_shape(points, 1.5, smallest_region=5).points.max() == 10
    with pytest.raises(ValueError, match="No surface"):
        surfaces.alpha_shape(points, 0.1)


def test_moving_a_stack_does_not_change_its_surface() -> None:
    """Every block between the points fits a sphere of exactly this radius, apart from rounding."""
    steps = np.meshgrid(np.arange(9) * 8.0, np.arange(9) * 8.0, np.arange(5) * 4.0)
    stack = np.stack(steps, axis=-1).reshape(-1, 3)
    for move in (0, 0.1, 0.3, 1000.7):
        assert surfaces.alpha_shape(stack + move, 6, 50, 50).size == pytest.approx(64 * 64 * 16)
    with pytest.raises(ValueError, match="No surface"):
        surfaces.alpha_shape(stack, 5.99, 50, 50)


def test_pieces_and_holes_joined_at_a_corner_count_as_one() -> None:
    """As in MATLAB, where they are measured together."""

    def squares(taken: list[tuple[int, int]]) -> np.ndarray:
        steps = np.arange(5)
        return np.vstack([np.stack(np.meshgrid(steps + 4 * x, steps + 4 * y), -1).reshape(-1, 2)
                          for x, y in taken])  # fmt: skip

    touching = squares([(0, 0), (1, 1), (4, 4)])
    kept = surfaces.alpha_shape(touching, 0.8, smallest_region=20)
    assert kept.size == pytest.approx(33) and kept.points.max() == 8

    # Two gaps of 14, which are squares without their corners, meet only at (8, 7).
    grid = np.stack(np.meshgrid(np.arange(17), np.arange(17)), -1).reshape(-1, 2)
    gaps = [((grid > low) & (grid < np.add(low, 4))).all(axis=1) for low in ((4, 4), (8, 6))]
    holed = grid[~(gaps[0] | gaps[1])]
    for largest, size in ((0, 228), (20, 228), (28, 256)):
        found = surfaces.alpha_shape(holed, 0.8, largest_hole=largest)
        assert found.size == pytest.approx(size)


@pytest.mark.parametrize(("dimensions", "spacing", "hole"), [(2, 5, 100), (3, 3, 72)])
def test_holes_exactly_at_the_limit_are_filled(dimensions: int, spacing: int, hole: int) -> None:
    grid = np.stack(np.meshgrid(*[np.arange(9)] * dimensions), -1).reshape(-1, dimensions)
    gone = np.isin(grid[:, 0], [3, 5]) & (grid[:, 1:] == 4).all(axis=1)
    points = spacing * grid[~gone].astype(float)
    whole = (8 * spacing) ** dimensions
    for largest, size in ((hole * 0.999, whole - hole), (hole, whole)):
        found = surfaces.alpha_shape(points, 0.9 * spacing, largest_hole=largest)
        assert found.size == pytest.approx(size)


def test_pieces_exactly_at_the_limit_are_kept() -> None:
    block = np.stack(np.meshgrid(range(6), range(6), range(3)), -1).reshape(-1, 3).astype(float)
    assert surfaces.alpha_shape(block, 5, smallest_region=50).size == pytest.approx(50)
    with pytest.raises(ValueError, match="No surface"):
        surfaces.alpha_shape(block, 5, smallest_region=50.01)


def test_holes_are_filled_before_small_pieces_are_left_out() -> None:
    """MATLAB gives 128 here."""
    grid = np.stack(np.meshgrid(np.arange(9), np.arange(9)), -1).reshape(-1, 2)
    hollow = grid[(abs(grid - 4) > 2).any(axis=1)]  # An area of 30 around a hole of 34.
    found = surfaces.alpha_shape(np.vstack([hollow, grid + 14]), 0.9, 50, 50)
    assert found.size == pytest.approx(128)


def test_a_cube_of_even_points_has_no_faces_inside() -> None:
    grid = np.stack(np.meshgrid(*[np.arange(0.0, 15, 5)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cube = surfaces.alpha_shape(grid, 100, axes=("X", "Y", "Z"))
    assert cube.size == pytest.approx(1000)
    assert cube.edge == pytest.approx(600)
    middle = surfaces.signed_distance(cube, np.array([[5.0, 5, 5]]))
    assert middle[0] == pytest.approx(5)


def test_a_grid_of_cubes_is_one_piece() -> None:
    grid = np.stack(np.meshgrid(*[np.arange(0.0, 8, 2)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cube = surfaces.alpha_shape(grid, 8, 50, 50, axes=("X", "Y", "Z"))
    assert (cube.size, cube.edge) == (pytest.approx(216), pytest.approx(216))


# What is inside


def test_signed_distance_to_polygons() -> None:
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10.0]])
    xy = np.array([[5, 5], [5, 12], [13, 14], [21, 5], [np.nan, 0]])
    found = distances.to_polygons(xy, [square, square + [20, 0]])
    np.testing.assert_allclose(found, [5, -2, -5, 1, np.nan])


def test_inside_a_flat_stack_takes_little_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wide triangles over a gap used to be compared with every point."""
    monkeypatch.setattr(surfaces, "PAIRS_AT_ONCE", 1000)
    steps = np.arange(0, 101, 5.0)
    points = np.stack(np.meshgrid(steps, steps, [0, 10]), -1).reshape(-1, 3)
    points = points[np.linalg.norm(points[:, :2] - 50, axis=1) >= 30]
    surface = surfaces.alpha_shape(points, 60, 50, 50)
    top = np.stack(np.meshgrid(np.arange(1, 100, 7.0), np.arange(1, 100, 7.0), [10]), -1)
    top = top.reshape(-1, 3)
    pairs = []
    original = surfaces._triangle_distance

    def counted(corners: np.ndarray, points: np.ndarray) -> np.ndarray:
        pairs.append(len(points))
        return original(corners, points)

    monkeypatch.setattr(surfaces, "_triangle_distance", counted)
    assert surfaces.inside(surface, top).all()
    assert sum(pairs) < 20 * len(top)
    pairs.clear()
    above = surfaces.signed_distance(surface, top + [0, 0, 5])
    np.testing.assert_allclose(above, -5)
    assert max(pairs) < 1000 + len(surface.faces)


def test_every_side_of_an_outline_counts_as_inside() -> None:
    square = surfaces.alpha_shape(np.array([[0.0, 0], [10, 0], [10, 10], [0, 10]]), 100)
    middles = np.array([[5.0, 0], [10, 5], [5, 10], [0, 5], [11, 5]])
    assert surfaces.inside(square, middles).tolist() == [True] * 4 + [False]


def test_every_face_of_a_cube_counts_as_inside() -> None:
    corners = np.array([[x, y, z] for x in (0, 10) for y in (0, 10) for z in (0, 10)], dtype=float)
    middles = np.array([[5, 5, 0], [5, 5, 10], [5, 0, 5], [5, 10, 5], [0, 5, 5], [10, 5, 5]])
    shape = alpha_shape(corners, 20, axes=("X", "Y", "Z"))
    assert inside(shape, middles.astype(float)).all()
    assert not inside(shape, middles + (middles - 5) * 0.01).any()


# Surfaces of a sample


def test_surfaces_do_not_overwrite_cell_types_or_share_distances() -> None:
    app = App(tissue())
    s = app.project.samples[0]
    app.ok("spatial.surface", name="T", radius=50)
    before = s.gates[("T",)].copy()
    assert app.run("spatial.inside_surface", surface="T", name="T")["status"] == "failed"
    np.testing.assert_array_equal(before, s.gates[("T",)])
    app.ok("spatial.distances", cell_types=[T], surfaces=["T"])
    assert (s.channels["Distance to T"] > 0).all()
    assert np.median(s.channels["Distance to T (surface)"]) > np.median(s.channels["Distance to T"])


def test_surfaces_can_be_drawn_on_other_channels() -> None:
    app = App(tissue())
    s = app.project.samples[0]
    app.ok("spatial.surface", name="Plot", x="X", y="CD3", radius=20)
    assert s.surfaces["Plot"].axes == ("X", "CD3")
    app.ok("spatial.inside_surface", surface="Plot", name="In")
    assert s.gates[("In",)].all()


def test_surfaces_follow_their_channel() -> None:
    sample = three_cells()
    faces = np.array([[0, 1], [1, 2], [2, 0]], np.int32)
    sample.surfaces["W"] = Surface(np.eye(3)[:, :2], faces, 1, 1, 1, axes=("CD3", "Y"))
    rename_channel(sample, "CD3", "Marker")
    assert sample.surfaces["W"].axes == ("Marker", "Y")
    set_channel(sample, "Marker", np.zeros(3))
    assert sample.surfaces["W"].axes == ("Marker (earlier)", "Y")


def test_an_earlier_axis_never_takes_a_name_in_use() -> None:
    sample = overlapping_tissue()
    sample.channels["CD3 (earlier)"] = sample.channels["Y"]
    faces = np.array([[0, 1], [1, 2], [2, 0]], np.int32)
    axes = ("CD3", "CD3 (earlier)")
    sample.surfaces["W"] = surfaces.Surface(np.eye(3)[:, :2], faces, 1, 1, 1, axes=axes)
    set_channel(sample, "CD3", sample.channels["CD3"] * 2)
    assert sample.surfaces["W"].axes == ("CD3 (earlier 2)", "CD3 (earlier)")
