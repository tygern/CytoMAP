import numpy as np
import pytest

from cytomap.core import clustering, distances, embedding, surfaces
from cytomap.core.clustering import Algorithm, Criterion
from cytomap.core.equations import evaluate
from cytomap.core.model import Model

random = np.random.default_rng(1)
BLOBS = np.concatenate([random.normal(m, 0.3, (200, 3)) for m in (0, 5, 10)])
TRUTH = np.repeat([0, 1, 2], 200)


def same_groups(a: np.ndarray, b: np.ndarray) -> bool:
    return len(np.unique(np.column_stack([a, b]), axis=0)) == len(np.unique(a)) == len(np.unique(b))


@pytest.mark.parametrize("algorithm", [Algorithm.SOM, Algorithm.KMEANS, Algorithm.GAUSSIAN])
def test_clusters_separate_groups(algorithm: Algorithm) -> None:
    found = clustering.fit(BLOBS, algorithm, 3)
    assert same_groups(found.labels, TRUTH)
    turned = found.reordered(np.array([2, 0, 1]))
    assert same_groups(turned.labels, TRUTH)
    model = Model("m", algorithm, "cells", {}, 3, turned.centres, turned.mixture)
    np.testing.assert_array_equal(clustering.predict(model, BLOBS), turned.labels + 1)


@pytest.mark.parametrize("k", [1, 2, 5, 7, 10, 24])
def test_self_organising_map_uses_every_number(k: int) -> None:
    labels = clustering.fit(BLOBS, Algorithm.SOM, k).labels
    np.testing.assert_array_equal(np.unique(labels), np.arange(k))


def test_self_organising_map_with_few_different_rows() -> None:
    labels = clustering.fit(np.repeat(np.eye(3), 5, axis=0), Algorithm.SOM, 6).labels
    assert len(np.unique(labels)) == 3


@pytest.mark.parametrize(
    "criterion", [Criterion.DAVIES_BOULDIN, Criterion.CALINSKI_HARABASZ, Criterion.GAP]
)
def test_finds_the_number_of_clusters(criterion: Criterion) -> None:
    assert clustering.choose_number(BLOBS, Algorithm.KMEANS, criterion, 6)[0] == 3


def test_dbscan_leaves_out_noise() -> None:
    found = clustering.dbscan(np.vstack([BLOBS, [[99, 99, 99]]]), 1.5, 5)
    assert found.n_clusters == 3 and found.labels[-1] == -1
    assert found.reordered(np.array([1, 2, 0])).labels[-1] == -1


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


def test_distances() -> None:
    points = random.uniform(0, 100, (300, 3))
    member = random.random(300) < 0.2
    apart = np.linalg.norm(points[:, None] - points[None, member], axis=2)
    apart[apart == 0] = np.nan
    np.testing.assert_allclose(distances.to_other_members(points, member), np.nanmin(apart, axis=1))
    np.testing.assert_array_equal(
        distances.count_within(points, member, 20), (apart <= 20).sum(axis=1)
    )
    assert np.isnan(distances.to_other_members(points, member & False)).all()


def test_signed_distance_to_polygons() -> None:
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10.0]])
    xy = np.array([[5, 5], [5, 12], [13, 14], [21, 5], [np.nan, 0]])
    found = distances.to_polygons(xy, [square, square + [20, 0]])
    np.testing.assert_allclose(found, [5, -2, -5, 1, np.nan])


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


def separation(placed: np.ndarray) -> float:
    """How far apart the groups are, relative to their own size."""
    middles = np.array([placed[i == TRUTH].mean(axis=0) for i in range(3)])
    within = max(placed[i == TRUTH].std(axis=0).max() for i in range(3))
    return float(np.linalg.norm(middles - np.roll(middles, 1, axis=0), axis=1).min() / within)


def test_embeddings_keep_groups_apart() -> None:
    placed = {
        "pca": embedding.pca(BLOBS)[0][:, :2],
        "tsne": embedding.tsne(BLOBS, 30, 4, "euclidean", False, 0),
        "umap": embedding.umap(BLOBS, 15, 0.3, "euclidean", 0),
        "phate": embedding.phate(BLOBS, 5, 40, 20, 0),
        "tscan": embedding.tscan(BLOBS, 3, 0)[0],
    }
    assert {name: separation(p) > 2 for name, p in placed.items()} == dict.fromkeys(placed, True)


def test_phate_with_landmarks() -> None:
    line = np.linspace(0, 1, 3000)[:, None] * [1, 2, 3] + random.normal(0, 0.005, (3000, 3))
    placed = embedding.phate(line, 5, 40, None, 0)
    few = placed[::30]
    apart = np.linalg.norm(few[:, None] - few[None], axis=2) + np.diag(np.full(100, np.inf))
    steps = np.abs(apart.argmin(axis=1) - np.arange(100))
    assert np.quantile(steps, 0.9) <= 2


@pytest.mark.parametrize("hessian", [False, True])
def test_lle(hessian: bool) -> None:
    sheet = random.uniform(0, 1, (400, 2))
    bent = np.column_stack([np.cos(2 * sheet[:, 0]), np.sin(2 * sheet[:, 0]), sheet[:, 1]])
    placed = embedding.lle(bent, 12, hessian, 0)
    fitted = np.linalg.lstsq(np.column_stack([placed, np.ones(400)]), sheet, rcond=None)[0]
    left_over = sheet - np.column_stack([placed, np.ones(400)]) @ fitted
    assert left_over.std() < 0.15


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


def test_dbscan_treats_rounding_at_the_limit_as_equal() -> None:
    for steps in (np.arange(11) / 10, np.arange(11) / 10 + 1000, np.arange(11) / 30):
        rows = np.repeat(steps, 20)[:, None]
        reach = 1 / 30 if steps[-1] < 1 else 0.1
        assert clustering.dbscan(rows, reach, 10).n_clusters == 1
        assert clustering.dbscan(rows, reach * 0.9999, 10).n_clusters == 11


@pytest.mark.parametrize("weight", [1, 2, 5])
def test_dbscan_keeps_groups_of_identical_rows_apart(weight: float) -> None:
    rows = weight * np.repeat([0.0, 1.0], 10)[:, None]
    assert clustering.dbscan(rows, 0, 10).n_clusters == 2
