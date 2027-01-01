"""Calculations at their limits: mixed sizes, blanks, nearly equal values and far outliers."""

import io
import math
from pathlib import Path

import numpy as np
import pytest
import tifffile
from helpers import cells
from PIL import Image

from cytomap.core import clustering, density, editing, embedding, images, surfaces
from cytomap.core.prepare import Normalisation as How
from cytomap.core.prepare import _crowding, _fit


def to_triangle(point: np.ndarray, triangle: np.ndarray) -> float:
    """The distance to the nearest place in a triangle, from its corners' shares of that place."""
    a, *others = triangle
    sides = np.column_stack([c - a for c in others])
    share = np.linalg.lstsq(sides, point - a, rcond=None)[0]
    if (share >= 0).all() and share.sum() <= 1:
        return float(np.linalg.norm(point - a - sides @ share))
    found = []
    for i in range(3):
        start, end = triangle[i], triangle[(i + 1) % 3]
        along = np.dot(point - start, end - start) / np.dot(end - start, end - start)
        found.append(math.dist(point, start + min(max(along, 0), 1) * (end - start)))
    return min(found)


def test_distance_to_large_and_small_triangles() -> None:
    random = np.random.default_rng(0)
    # The middle of a large triangle is far away even where its edge is near.
    large = random.uniform(-50, 50, (10, 3, 3))
    small = random.uniform(-50, 50, (80, 1, 3)) + random.uniform(-2, 2, (80, 3, 3))
    corners = np.concatenate([small, large])
    points = random.uniform(-60, 60, (200, 3))
    expected = [min(to_triangle(p, t) for t in corners) for p in points]
    np.testing.assert_allclose(surfaces._to_triangles(corners, points), expected, atol=1e-9)


def test_thick_tissue_is_not_measured_as_a_slab() -> None:
    random = np.random.default_rng(1)
    ball = random.uniform(-100, 100, (40_000, 3))
    ball = ball[np.linalg.norm(ball, axis=1) < 100]
    assert 0.9 < surfaces.tissue_size(ball) / (4 / 3 * math.pi * 100**3) < 1
    ball[5] = np.nan
    assert 0.9 < surfaces.tissue_size(ball) / (4 / 3 * math.pi * 100**3) < 1


@pytest.mark.parametrize("n", [50, 4999, 5000, 40_000])
def test_the_blur_narrows_with_more_points(n: int) -> None:
    # All but the corners are in one place, so what is drawn there is the blur itself.
    x = np.full(n, 0.5)
    x[:2] = 0, 1
    grid, across, _ = density.density_2d(x, x)
    middle = np.abs(across - 0.5) < 0.3
    share = grid[np.ix_(middle, middle)].sum(axis=0)
    spread = math.sqrt(share @ (across[middle] - 0.5) ** 2 / share.sum())
    expected = 0.014 if n >= 5000 else 0.014 * 1.7 * (n / 5000) ** (-1 / 6)
    assert spread == pytest.approx(expected, rel=0.03)
    assert share.sum() == pytest.approx((n - 2) / n, rel=1e-3)


def test_far_and_unknown_points_are_the_least_crowded() -> None:
    random = np.random.default_rng(2)
    points = random.normal(0, 1, (5000, 2))
    points[0], points[1], points[2] = [1e5, 0], [np.nan, 0], [0, np.nan]
    rank = density.density_rank(points)
    assert np.isnan(rank[1:3]).all() and np.isfinite(np.delete(rank, [1, 2])).all()
    assert rank[0] == np.nanmin(rank)
    assert np.isnan(density.density_rank(np.full((3, 2), np.nan))).all()


def test_the_distance_for_dbscan() -> None:
    random = np.random.default_rng(3)
    rows = np.vstack([random.normal(0, 1, (900, 2)), random.uniform(-40, 40, (60, 2))])
    for wanted in (1, 2, 7):
        # Each row counts as the first of its own neighbours.
        apart = np.sort(np.linalg.norm(rows[:, None] - rows[None], axis=2), axis=1)
        far = np.sort(apart[:, max(wanted, 2) - 1])
        top = far[: math.ceil(0.99 * len(far))]
        line = [top[0] + (top[-1] - top[0]) * i / (len(top) - 1) for i in range(len(top))]
        bend = max(range(len(top)), key=lambda i: line[i] - top[i])
        expected = max(top[bend], np.quantile(far, 0.9))
        assert clustering.suggest_reach(rows, wanted) == pytest.approx(expected)
    # Identical rows say nothing about distance, so only they are joined.
    same = np.repeat([[0.0, 0], [3, 4], [20, 0]], 400, axis=0)
    assert clustering.suggest_reach(same, 5) == 2.5
    assert clustering.suggest_reach(same[:400], 5) == 1


def test_the_error_of_the_gap_statistic() -> None:
    rows = np.random.default_rng(4).uniform(0, [6, 2], (300, 2))
    found = [
        clustering._gap(
            rows, clustering.Algorithm.KMEANS, np.array([1]), np.random.default_rng(seed), 0,
            lambda step: None,
        )
        for seed in range(20)
    ]  # fmt: skip
    axes = np.linalg.svd(rows - rows.mean(axis=0), full_matrices=False)[2]
    size = np.ptp((rows - rows.mean(axis=0)) @ axes.T, axis=0)
    random = np.random.default_rng(5)
    even = random.uniform(0, size, (4000, 300, 2))
    expected = np.log(((even - even.mean(axis=1, keepdims=True)) ** 2).sum(axis=(1, 2)))
    own = math.log(((rows - rows.mean(axis=0)) ** 2).sum())
    assert np.mean([s[0] for s, _ in found]) == pytest.approx(expected.mean() - own, abs=0.005)
    allowed = expected.std() * math.sqrt(1 + 1 / clustering.GAP_REFERENCES)
    assert np.mean([e[0] for _, e in found]) == pytest.approx(allowed, rel=0.1)


def test_tscan_scales_narrow_columns_first() -> None:
    random = np.random.default_rng(6)
    values = np.column_stack([random.uniform(0, 1, 200), random.uniform(-500, 500, 200)])
    values = np.column_stack([values, values[:, 0] + random.uniform(0, 0.2, 200), np.ones(200)])
    scores, states = embedding.tscan(values, 2, 0)
    ready = values * [100, 1, 100, 100]
    ready = np.log2(ready - np.minimum(ready.min(axis=0), 0) + 1)[:, :3]
    ready = (ready - ready.mean(axis=0)) / ready.std(axis=0, ddof=1)
    sizes, directions = np.linalg.eigh(np.cov(ready, rowvar=False))
    for i in (0, 1):
        expected = ready @ directions[:, -1 - i]
        np.testing.assert_allclose(np.abs(scores[:, i]), np.abs(expected), atol=1e-8)
        assert scores[:, i].var(ddof=1) == pytest.approx(sizes[-1 - i])
    assert set(states) == {0, 1}


def test_heat_spreads_until_the_bend() -> None:
    values = np.array([1, 0.9, 0.5, 0.1])
    entropy = []
    for step in range(1, 101):
        share = values**step / (values**step).sum()
        entropy.append(-sum(s * math.log(s + 1e-16) for s in share))
    line = [entropy[0] + (entropy[-1] - entropy[0]) * i / 99 for i in range(100)]
    bend = 1 + max(range(100), key=lambda i: abs(line[i] - entropy[i]))
    even = math.log(0.01) / math.log(0.9)  # By then, 1% of the slowest difference is left.
    assert embedding._diffusion_time(np.diag(values)) == int(min(bend, even))


def picture(path: Path, channels: dict[int, tuple[str, float, float]]) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(images.render(path, channels))))


def test_brightness_limits(tmp_path: Path) -> None:
    dim = np.linspace(-5, 100, 10_000).reshape(100, 100).astype(np.float32)
    assert images._range(dim) == (-5, pytest.approx(99.79, abs=0.01))
    spots = np.zeros((100, 100), np.float32)
    spots[3, :5] = 900  # Too few to count towards the limit, but all that there is to see.
    assert images._range(spots) == (0, 900)
    assert images._range(np.full((4, 4), 7.0)) == (0, 7)
    assert images._range(np.zeros((4, 4))) == (0, 1)
    assert images._range(np.full((4, 4), np.nan)) == (0, 1)
    assert images._range(np.full((4, 4), 9, np.uint8)) == (0, 255)
    dim[0, 0] = np.nan
    assert images._range(dim)[0] == pytest.approx(-5, abs=0.02)


def test_channels_are_added_in_their_colours(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    pixels = np.array([[[0, 50, 100, 200]], [[100, 100, 0, 0]]], np.uint16)
    tifffile.imwrite(path, pixels, photometric="minisblack")
    found = picture(path, {0: ("#ff8000", 0, 100), 1: ("#000080", 50, 150)})
    expected = [[0, 0, 64], [127, 64, 64], [255, 128, 0], [255, 128, 0]]
    assert np.abs(found[0].astype(int) - expected).max() <= 1
    narrow = picture(path, {0: ("#ffffff", 50, 50)})  # No room between them.
    assert narrow[0, :, 0].tolist() == [0, 0, 255, 255]
    again = picture(path, {1: ("#ffffff", 0, 100), 0: ("#ffffff", 0, 100)})
    assert again[0, :, 0].tolist() == [255, 255, 255, 255]


def test_normalising_columns_with_little_in_them() -> None:
    values = np.array([[1.0, 5, np.nan, 0], [3, 5, np.nan, 0], [5, 5, 2, 0]])
    less, by = _fit(values, How.STANDARDISED)
    np.testing.assert_allclose(less, [3, 5, 2, 0])
    np.testing.assert_allclose(by, [2, np.inf, np.inf, np.inf])
    assert _fit(values, How.MAXIMUM) == [[0] * 4, [5, 5, 2, np.inf]]
    assert _fit(values, How.FOLD_CHANGE) == [[0] * 4, [3, 5, 2, np.inf]]
    assert _fit(values, How.RAW) == [[0] * 4, [1] * 4]
    assert _crowding(np.array([0.0, 5, 20])).tolist() == [0, 0.125, 0.5]
    assert _crowding(np.zeros(2)).tolist() == [0, 0]


def test_a_merged_sample_keeps_what_all_of_them_have() -> None:
    a = cells("A", X=[1, 2], Y=[0, 0], CD3=[5, 6], gates={"T": [1, 0], "Only": [0, 1]})
    b = cells("B", X=[3], Y=[0], CD4=[7], gates={"T": [1]})
    a.labels["M"], b.labels["M"] = np.array([1, 2], np.int32), np.array([2], np.int32)
    a.labels["Mine"] = np.array([1, 1], np.int32)
    a.runs, b.runs = {"X": "same"}, {"X": "same"}
    a.group, b.group = 3, 4
    merged, notes = editing.merge([a, b], "Both")
    assert merged.name == "Both" and merged.group == 3 and merged.runs == {"X": "same"}
    assert "CD3" not in merged.channels and "CD4" not in merged.channels
    assert merged.channels["X"].tolist() == [1, 2, 3]
    assert merged.labels["M"].tolist() == [1, 2, 2] and "Mine" not in merged.labels
    assert merged.gates[("T",)].tolist() == [True, False, True]
    assert merged.gates[("Only",)].tolist() == [False, True, False]
    assert sum("CD3, CD4" in note for note in notes) == 1
    assert sum("Mine" in note for note in notes) == 1
    assert sum("Only is not in B" in note for note in notes) == 1
    b.runs = {"X": "other"}
    merged, notes = editing.merge([a, b], "Both")
    assert "X" not in merged.channels and any("separate runs" in note for note in notes)


def test_cells_that_leave_a_type_leave_the_types_inside_it() -> None:
    sample = cells(X=range(5), Y=[0] * 5)
    for path, member in {
        ("T",): [1, 1, 1, 1, 0], ("T", "Gone", "Deep"): [1, 1, 0, 0, 0], ("B",): [1, 1, 1, 1, 1],
    }.items():  # fmt: skip
        sample.gates[path] = np.array(member, bool)
    editing.set_gate(sample, ("T",), np.array([0, 1, 1, 0, 1]))
    assert sample.gates[("T",)].tolist() == [False, True, True, False, True]
    # Its own parent is missing, so the nearest one counts.
    assert sample.gates[("T", "Gone", "Deep")].tolist() == [False, True, False, False, False]
    assert sample.gates[("B",)].all()
    with pytest.raises(ValueError, match="one value for every cell"):
        editing.set_gate(sample, ("T",), np.array([1, 0]))
    assert sample.gates[("T",)].sum() == 3
