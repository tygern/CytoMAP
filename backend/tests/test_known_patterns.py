"""Distances, neighbours and patterns, against slow and simple code and against geometry."""

import math
from typing import Any

import numpy as np
import pytest
from helpers import cells, kinds, model, run
from scipy.spatial.distance import cdist

from cytomap.analyses.base import Result
from cytomap.core import clustering, density, distances, embedding, surfaces
from cytomap.core.gating import cells_in_shape
from cytomap.core.neighbourhoods import raster_scan
from cytomap.core.progress import silent
from cytomap.core.sample import GateShape, Sample


def scattered(name: str, n: int, seed: int) -> Sample:
    """T cells gather on the left, and B cells are anywhere. Some cells are both or neither."""
    random = np.random.default_rng(seed)
    x = random.uniform(0, 200, n)
    sample = cells(
        name, X=x, Y=random.uniform(0, 100, n),
        gates={"T": random.random(n) < 0.8 - x / 250, "B": random.random(n) < 0.4},
    )  # fmt: skip
    sample.labels["M"] = random.integers(0, 3, n).astype(np.int32)
    return sample


def matrices(result: Result, ending: str) -> dict[str, np.ndarray]:
    return {
        t.title.removesuffix(ending): np.array([row[1:] for row in t.rows], float)
        for t in result.tables
        if t.title.endswith(ending)
    }


@pytest.mark.parametrize("itself", [False, True])
@pytest.mark.parametrize("how", [{"count": 6}, {"distance": 12}])
@pytest.mark.parametrize("together", [False, True])
def test_nearest_neighbours(how: dict[str, Any], itself: bool, together: bool) -> None:
    samples = [scattered("A", 150, 1), scattered("B", 220, 2)]
    options = {"cell_types": kinds("T", "B"), "include_itself": itself, "save": True, **how}
    if "distance" in how:
        options["neighbours"] = "All cells within a distance"
    if together:
        options["handling"] = "All samples together"
    result = run("spatial.nearest_neighbours", samples, scale="Fold change - 1", **options)
    shares, chances, flags = [], [], []
    for sample in samples:
        member = np.column_stack([sample.gates[("T",)], sample.gates[("B",)]])
        used = member.any(axis=1)
        place, member = sample.positions()[used], member[used]
        own = np.full((len(place), 2), np.nan)
        chance = np.full((len(place), 2), np.nan)
        for i in range(len(place)):
            order = sorted(range(len(place)), key=lambda j, i=i: math.dist(place[i], place[j]))
            if "count" in how:
                near = order[:6] if itself else order[1:7]
            else:
                near = [j for j in order if math.dist(place[i], place[j]) <= 12]
                near = near if itself else near[1:]
            others = np.delete(member, i, axis=0).mean(axis=0)
            if near:
                own[i] = member[near].mean(axis=0)
                chance[i] = (
                    ((member[i] + (len(near) - 1) * others) / len(near)) if itself else others
                )
        saved = [sample.channels[f"Neighbours that are {t}"] for t in "TB"]
        np.testing.assert_allclose(np.column_stack(saved)[used], own)
        assert np.isnan(saved[0][~used]).all()
        shares.append(own)
        chances.append(chance)
        flags.append(member)
    groups = {"All samples": [0, 1]} if together else {"A": [0], "B": [1]}
    expected = {}
    for name, where in groups.items():
        share, chance, member = (
            np.concatenate([v[i] for i in where]) for v in (shares, chances, flags)
        )
        known = np.isfinite(share[:, 0])
        rows = [known & member[:, t] for t in range(2)]
        mean = np.array([share[r].mean(axis=0) for r in rows])
        expected[name] = mean / [chance[r].mean(axis=0) for r in rows] - 1
        found = next(iter(matrices(result, ": % of neighbours").values())) if together else (
            matrices(result, ": % of neighbours")[name])  # fmt: skip
        np.testing.assert_allclose(found, 100 * mean)
        title = f"{name}: share of neighbours"
        [drawn] = [f for f in result.figures if f["layout"]["title"]["text"] == title]
        np.testing.assert_allclose(drawn["data"][0]["z"], 100 * mean)
    np.testing.assert_allclose(list(matrices(result, ": fold").values()), list(expected.values()))
    if not together:
        [difference] = [t for t in result.tables if " minus " in t.title]
        assert difference.title == "A minus B"
        found = np.array([row[1:] for row in difference.rows], float)
        np.testing.assert_allclose(found, expected["A"] - expected["B"])


def test_neighbours_in_each_group_of_regions() -> None:
    sample = scattered("A", 200, 3)
    options = {"cell_types": kinds("T", "B"), "model": "M", "regions": "1 | 2", "count": 3}
    result = run(
        "spatial.nearest_neighbours", [sample], model(2), scale="Log2 fold change", **options
    )
    for region in (1, 2):
        part = scattered("A", 200, 3)
        inside = part.labels["M"] == region
        for gate in part.gates.values():
            gate &= inside
        alone = run("spatial.nearest_neighbours", [part], scale="Fold change - 1", **(
            options | {"model": "", "regions": ""}))  # fmt: skip
        [fold] = matrices(alone, ": fold").values()
        found = matrices(result, ": fold")[f"A, Region {region}"]
        np.testing.assert_allclose(found, np.log2(fold + 1))


@pytest.mark.parametrize("window", ["all cells", "each cell type", "Surface"])
def test_ripley(window: str) -> None:
    sample = scattered("A", 300, 4)
    sample.channels["X"][sample.gates[("T",)]] *= 0.6
    place = sample.positions()[:, :2]
    options: dict[str, Any] = {"window": f"Rectangle around {window}"}
    usable = np.ones(300, dtype=np.bool_)
    if window == "Surface":
        sample.surfaces["Zone"] = surfaces.alpha_shape(
            np.array([[x, y] for x in (20.0, 110) for y in (10.0, 90)]), 1000
        )
        options = {"window": window, "surface": "Zone"}
        usable = ((place >= [20, 10]) & (place <= [110, 90])).all(axis=1)
    found = run(
        "spatial.ripley", [sample], cell_types=kinds("T", "B"), start=5, stop=45, steps=4,
        reference="B", **options,
    )  # fmt: skip
    rows = iter(found.tables[0].rows)
    curves = []
    for name in "TB":
        own = place[sample.gates[(name,)] & usable]
        box = own if window == "each cell type" else place
        width, height = np.ptp(box, axis=0)
        area = 90 * 80 if window == "Surface" else width * height
        for reach in (5, 15, 25, 35, 45):
            pairs = sum(0 < math.dist(a, b) < reach for a in own for b in own)
            expected = math.sqrt(area * pairs / (math.pi * len(own) * (len(own) - 1)))
            row = next(rows)
            assert row[:5] == ["A", 1, name, reach, pairs]
            assert row[5] == pytest.approx(expected)
            assert row[6] <= row[7]
            curves.append(expected)
    # Edges matter most beyond a quarter of the narrowest side.
    narrow = np.ptp(place[usable], axis=0).min()
    assert found.notes == [
        f"A: distances over {narrow / 4:,.0f} are more than a quarter of the tissue, where edges "
        "matter most"
    ]
    against = next(f for f in found.figures if "Difference from B" in f["layout"]["title"]["text"])
    lines = [np.asarray(t["y"], float) for t in against["data"] if len(np.atleast_1d(t["y"])) == 5]
    difference = np.array(curves[:5]) - curves[5:]
    assert any(np.allclose(line, difference) for line in lines)


@pytest.mark.parametrize("wide", [60, 120])  # Many cells are compared with a formula instead.
def test_dispersion_of_an_even_grid(wide: int) -> None:
    across = np.arange(0.5, wide) * 10
    x, y = (a.ravel() for a in np.meshgrid(across, across))
    sample = cells(X=x, Y=y, gates={"T": np.ones(len(x))})
    corners = np.array([[a, b] for a in (0.0, 10 * wide) for b in (0.0, 10 * wide)])
    sample.surfaces["Square"] = surfaces.alpha_shape(corners, 10_000)
    options = {"cell_types": kinds("T"), "surface": "Square"}
    result = run("spatial.dispersion", [sample], **options)
    [row] = result.tables[0].rows
    assert row[:3] == ["S", "T", wide**2] and row[3] == pytest.approx(10)
    # Random cells would be half of the root of the area for each, apart from near edges.
    assert row[4] == pytest.approx(10 / 5, rel=0.02)
    # Average distance, and squared distance, from anywhere in a square to its middle.
    far = (math.sqrt(2) + math.log(1 + math.sqrt(2))) / 6
    assert row[5] == pytest.approx((1 / 6) / far**2, rel=0.01)
    for drawn, expected in zip(result.figures, (1, 4 / math.pi), strict=True):
        assert drawn["data"][-1]["y"] == [expected] * 2


def test_distances_with_blanks_and_few_targets() -> None:
    random = np.random.default_rng(0)
    place = random.uniform(0, 10, (40, 3))
    place[5] = np.nan
    targets = np.vstack([random.uniform(0, 10, (4, 3)), [[np.nan] * 3]])
    expected = cdist(place, targets[:4]).min(axis=1)
    np.testing.assert_allclose(distances.to_nearest(place, targets), expected)
    assert np.isnan(distances.to_nearest(place, targets[4:])).all()
    member = np.arange(40) == 7
    found = distances.to_other_members(place, member)
    gap = np.linalg.norm(place - place[7], axis=1)
    gap[7] = np.nan
    np.testing.assert_allclose(found, gap)
    count = distances.count_within(place, np.zeros(40, dtype=np.bool_), 3)
    assert np.isnan(count[5]) and np.nansum(count) == 0


def test_signed_distance_to_drawings() -> None:
    square = np.array([[0.0, 0], [10, 0], [10, 10], [0, 10]])
    there = np.array([[5.0, 5], [5, 1], [13, 14], [-2, 5], [10, 5], [22, 5], [np.nan, 1]])
    found = distances.to_polygons(there, [square, square + [20, 0]])
    np.testing.assert_allclose(found, [5, 1, -5, -2, 0, 2, np.nan])


@pytest.mark.parametrize("log", [(False, False), (True, False), (False, True), (True, True)])
def test_gates_are_straight_on_the_axes_they_were_drawn_on(log: tuple[bool, bool]) -> None:
    random = np.random.default_rng(1)
    x, y = 10 ** random.uniform(0, 3, (2, 500))
    x[0] = -1
    triangle = [(2.0, 3.0), (800.0, 5.0), (50.0, 900.0)]
    found = cells_in_shape(x, y, GateShape(axes=("X", "Y"), points=triangle, log=log))
    with np.errstate(invalid="ignore"):
        a, b = (np.log10(v) if on else v for v, on in zip((x, y), log, strict=True))
    corners = [[math.log10(v) if on else v for v, on in zip(p, log, strict=True)] for p in triangle]
    # Inside a triangle, every side has the point on its left.
    sides = [
        (p[0] - o[0]) * (b - o[1]) - (p[1] - o[1]) * (a - o[0]) >= 0
        for o, p in zip(corners, corners[1:] + corners[:1], strict=True)
    ]
    np.testing.assert_array_equal(found, np.all(sides, axis=0))
    assert 20 < found.sum() < 480 and not found[0]


@pytest.mark.parametrize("step", [5, 7])
def test_raster_covers_the_tissue_half_a_radius_apart(step: float) -> None:
    sample = cells(X=[10, 110, 50], Y=[-20, 40, 0], Z=[0, 0, 0])
    hoods = raster_scan(sample, 2 * step, silent)
    x = [10 + step * i for i in range(int(100 / step) + 1)]
    y = [-20 + step * i for i in range(int(60 / step) + 1)]
    expected = {(a, b) for a in x for b in y}
    assert set(zip(hoods.channels["X"], hoods.channels["Y"], strict=True)) == expected
    assert len(hoods) == len(expected)
    sample.channels["Z"] = np.array([5.0, 5 + 4 * step, 5])
    deep = raster_scan(sample, 2 * step, silent)
    assert deep.dimensions == 3 and len(deep) == 5 * len(expected)
    assert np.unique(deep.channels["Z"]).tolist() == [5 + step * i for i in range(5)]
    column = raster_scan(sample, 2 * step, silent, spheres=False)
    assert np.unique(column.channels["Z"]).tolist() == [5 + 2 * step]


def test_sizes_of_known_shapes() -> None:
    random = np.random.default_rng(0)
    square = random.uniform(0, 300, (20_000, 2))
    # The outline is tight, so it is up to a gap or so inside the real edge, and never outside it.
    assert 0.96 * 300**2 < surfaces.tissue_size(square) < 300**2
    disc = square[np.hypot(*(square - 150).T) < 150]
    assert 0.92 < surfaces.tissue_size(disc) / (math.pi * 150**2) < 1
    # It follows a bite out of one side, where a hull would not.
    bite = square[np.hypot(square[:, 0] - 300, square[:, 1] - 150) > 100]
    assert 0.92 < surfaces.tissue_size(bite) / (300**2 - math.pi * 100**2 / 2) < 1.02
    thin = np.column_stack([square, random.uniform(0, 20, len(square))])
    flat = surfaces.tissue_size(square) * np.ptp(thin[:, 2])
    assert surfaces.tissue_size(thin) == pytest.approx(flat)
    cube = random.uniform(0, 300, (30_000, 3))
    assert surfaces.tissue_size(cube) == pytest.approx(300**3, rel=0.05)
    assert surfaces.tissue_size(cube, limit=10_000) == pytest.approx(300**3, rel=0.07)
    # Eight times the usual gap between cells.
    assert surfaces.usual_reach(np.array([[0.0, 0], [100, 400], [5, 5], [6, 6]])) == 800
    assert surfaces.usual_reach(np.zeros((3, 2))) == 1


def test_distance_to_a_block() -> None:
    corners = np.array([[x, y, z] for x in (0.0, 4) for y in (0.0, 6) for z in (0.0, 8)])
    block = surfaces.alpha_shape(corners, 1000, axes=("X", "Y", "Z"))
    assert block.size == pytest.approx(4 * 6 * 8)
    random = np.random.default_rng(2)
    there = random.uniform(-5, 12, (3000, 3))
    beyond = np.maximum(np.maximum(-there, there - [4, 6, 8]), 0)
    within = np.minimum(there, [4, 6, 8] - there).min(axis=1)
    expected = np.where(within > 0, within, -np.linalg.norm(beyond, axis=1))
    np.testing.assert_allclose(surfaces.signed_distance(block, there), expected, atol=1e-9)


@pytest.mark.parametrize("dimensions", [2, 3])
def test_crowding_follows_the_real_density(dimensions: int) -> None:
    random = np.random.default_rng(0)
    points = random.normal(0, 10, (20_000, dimensions))
    points[7] = np.nan
    rank = density.density_rank(points)
    away = np.linalg.norm(points, axis=1)
    known = np.isfinite(away)
    assert np.isnan(rank[7]) and np.nanmax(rank) == 100 and np.nanmin(rank) > 0
    # In one round group, the share in less crowded places is the share further out.
    further = 100 * (1 - np.argsort(np.argsort(away[known])) / known.sum())
    assert np.corrcoef(rank[known], further)[0, 1] > (0.98 if dimensions == 2 else 0.9)
    assert np.abs(rank[known] - further).mean() < (5 if dimensions == 2 else 12)
    # One far away point does not hide the rest.
    points[8] = 1e6
    again = density.density_rank(points)
    assert np.nanmedian(np.abs(again - rank)) < 2


def test_density_adds_up_to_one() -> None:
    random = np.random.default_rng(1)
    x, y = random.normal(50, 5, 500), random.normal(-20, 2, 500)
    grid, across, up = density.density_2d(x, y)
    # A little of the blur falls off the edges.
    assert grid.sum() == pytest.approx(1, abs=0.01) and grid.min() >= 0
    grid = grid / grid.sum()
    assert [across[0], across[-1], up[0], up[-1]] == [x.min(), x.max(), y.min(), y.max()]
    assert grid.sum(axis=0) @ across == pytest.approx(x.mean(), abs=0.1)
    assert grid.sum(axis=1) @ up == pytest.approx(y.mean(), abs=0.05)
    # Blurring adds its own spread: 1.4% of the width, and more for fewer points.
    blur = 0.014 * 1.7 * 0.1 ** (-1 / 6) * np.ptp(x)
    spread = grid.sum(axis=0) @ (across - x.mean()) ** 2
    assert spread == pytest.approx(x.var() + blur**2, rel=0.05)


# Regions and dimensionality reduction


def test_principal_components() -> None:
    random = np.random.default_rng(0)
    values = random.normal(size=(300, 4)) @ random.normal(size=(4, 4)) + [5, -3, 0, 100]
    scores, loadings, share = embedding.pca(values)
    size, axes = np.linalg.eigh(np.cov(values, rowvar=False))
    np.testing.assert_allclose(share, size[::-1] / size.sum())
    np.testing.assert_allclose(scores.var(axis=0, ddof=1), size[::-1])
    np.testing.assert_allclose(np.abs(loadings), np.abs(axes[:, ::-1]))
    np.testing.assert_allclose(scores @ loadings.T + values.mean(axis=0), values)
    largest = np.abs(loadings).argmax(axis=0)
    assert (loadings[largest, range(4)] > 0).all()


@pytest.mark.parametrize("bend", [3, 5, 8])
def test_the_elbow_is_where_the_line_bends(bend: int) -> None:
    x = np.arange(1, 21)
    assert embedding._elbow(50 - 5.0 * np.minimum(x, bend) - 0.1 * x) == bend


@pytest.mark.parametrize(
    "method", ["tsne", "umap", "phate", "phate of many", "lle", "hessian", "tscan"]
)
def test_pictures_keep_similar_rows_together(method: str) -> None:
    """Rows along a curve through five columns. A picture must keep their order along it."""
    random = np.random.default_rng(0)
    n = 2300 if method == "phate of many" else 400
    along = np.sort(random.uniform(0, 1, n))
    angle = 2 * along
    values = np.column_stack([np.cos(angle), np.sin(angle), angle, angle / 2, -angle]) * 10
    values += random.normal(0, 0.02, values.shape)
    place = {
        "tsne": lambda: embedding.tsne(values, 30, 12, "euclidean", False, 0),
        "umap": lambda: embedding.umap(values, 15, 0.1, "euclidean", 0),
        "phate": lambda: embedding.phate(values, 5, 40, None, 0),
        "phate of many": lambda: embedding.phate(values, 5, 40, None, 0),
        "lle": lambda: embedding.lle(values, 15, False, 0),
        "hessian": lambda: embedding.lle(values[:, :3], 15, True, 0),
        "tscan": lambda: embedding.tscan(values + 20, 2, 0)[0],
    }[method]()
    assert place.shape == (n, 2) and np.isfinite(place).all()
    # Each row's nearest in the picture are its nearest along the curve, far more than by chance.
    apart = cdist(place, place)
    np.fill_diagonal(apart, np.inf)
    near = np.argsort(apart, axis=1)[:, :5]
    gap = np.abs(along[near] - along[:, None])
    assert np.median(gap) < 0.05 and np.mean(gap) < 0.1  # By chance, these are about a third.


def test_the_gap_statistic_by_hand() -> None:
    """How much tighter one group is than evenly spread points, which has a known size."""
    rows = np.random.default_rng(0).uniform(0, [6, 2], (4000, 2))
    random = np.random.default_rng(1)
    scores, error = clustering._gap(
        rows, clustering.Algorithm.KMEANS, np.array([1, 2]), random, 0, lambda step: None
    )
    np.testing.assert_allclose(scores, 0, atol=0.05)
    assert (error > 0).all() and (error < 0.05).all()
    tight = np.vstack([rows[:2000] / 10, rows[2000:] / 10 + [5.4, 0]])
    scores, _ = clustering._gap(
        tight, clustering.Algorithm.KMEANS, np.array([1, 2]), random, 0, lambda step: None
    )
    # Two small boxes at the ends of a long one.
    whole = ((tight - tight.mean(axis=0)) ** 2).sum()
    even = len(tight) * (np.ptp(tight, axis=0) ** 2).sum() / 12
    assert scores[0] == pytest.approx(math.log(even / whole), abs=0.1)
    assert scores[1] > scores[0] + 1


def test_the_dbscan_distance_is_at_the_bend() -> None:
    # Cells 1 apart in a line, and a few far away that must not set the distance.
    rows = np.r_[np.arange(1000.0), 5000 + 300 * np.arange(8.0)][:, None]
    assert clustering.suggest_reach(rows, 5) == 2  # The fourth nearest other is two steps away.


@pytest.mark.parametrize("k", [2, 3, 5])
def test_self_organising_map_finds_the_middles(k: int) -> None:
    random = np.random.default_rng(k)
    middles = np.column_stack([np.arange(k) * 10.0, np.arange(k) % 2 * 3.0])
    which = random.integers(0, k, 500)
    rows = middles[which] + random.normal(0, 0.2, (500, 2))
    found = clustering.fit(rows, clustering.Algorithm.SOM, k)
    expected = np.array([rows[which == i].mean(axis=0) for i in range(k)])
    order = np.argsort(found.centres[:, 0])
    np.testing.assert_allclose(found.centres[order], expected)
    np.testing.assert_array_equal(np.argsort(order)[found.labels], which)
