"""Wrap a surface around points, and find which cells are inside it.

Surfaces are alpha shapes: the triangles (2D) or tetrahedra (3D) joining nearby points whose
circumscribed circle or sphere has a radius no bigger than ``alpha``.
"""

from math import factorial

import numpy as np
import shapely
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError, cKDTree

from cytomap.core.sample import Surface


def alpha_shape(
    points: np.ndarray,
    alpha: float,
    smallest_region: float = 0,
    largest_hole: float = 0,
    *,
    axes: tuple[str, ...] = ("X", "Y"),
    source: str = "",
) -> Surface:
    """``smallest_region`` and ``largest_hole`` are areas or volumes in the units of the points."""
    if not alpha > 0:
        raise ValueError("The radius must be more than 0")
    points, simplices, neighbours = _triangulate(points)
    sizes, radii = _measure(points, simplices)
    kept = radii <= alpha
    kept = _drop_small(kept, neighbours, sizes, smallest_region)
    if largest_hole > 0 and not kept.all():
        # Holes are the gaps that do not reach the outside.
        gap_of = _regions(~kept, neighbours)
        open_gaps = np.unique(gap_of[(neighbours == -1).any(axis=1) & ~kept])
        total = np.bincount(gap_of + 1, weights=sizes)[1:]
        fill = total <= largest_hole
        fill[open_gaps[open_gaps >= 0]] = False
        kept |= (gap_of >= 0) & fill[gap_of]
    if not kept.any():
        raise ValueError(
            "No surface could be made. Try a larger radius or a smaller lowest region size"
        )
    faces = _boundary(simplices, neighbours, kept)
    used, renumbered = np.unique(faces, return_inverse=True)
    corners = points[used]
    faces = renumbered.reshape(faces.shape).astype(np.int32)
    return Surface(
        points=corners,
        faces=faces,
        size=float(sizes[kept].sum()),
        edge=_edge_size(corners, faces),
        alpha=alpha,
        smallest_region=smallest_region,
        largest_hole=largest_hole,
        axes=axes,
        source=source,
    )


def inside(surface: Surface, points: np.ndarray) -> np.ndarray:
    """Points on the surface count as inside."""
    known = np.isfinite(points).all(axis=1)
    result = np.zeros(len(points), dtype=np.bool_)
    test = points[known]
    if surface.points.shape[1] == 2:
        lines = shapely.linestrings(surface.points[surface.faces])
        area = shapely.build_area(shapely.union_all(lines))
        shapely.prepare(area)
        found = shapely.intersects_xy(area, test[:, 0], test[:, 1])
    else:
        found = _above_odd_faces(surface, test)
    corner = cKDTree(surface.points).query(test, distance_upper_bound=1e-9)[0] == 0
    result[known] = found | corner
    return result


def signed_distance(surface: Surface, points: np.ndarray) -> np.ndarray:
    """Distance to the nearest corner of the surface: positive inside and negative outside."""
    known = np.isfinite(points).all(axis=1)
    distance = np.full(len(points), np.nan)
    distance[known] = cKDTree(surface.points).query(points[known], workers=-1)[0]
    return np.where(inside(surface, points), distance, -distance)


def tissue_size(points: np.ndarray, limit: int = 20_000) -> float:
    """Area or volume of a shape drawn moderately tightly around all of the points.

    This matches MATLAB's ``boundary`` with its usual shrink factor of 0.5: of the radii that keep
    all points in one piece, use the middle one.
    """
    if len(points) > limit:
        chosen = np.random.default_rng(0).choice(len(points), limit, replace=False)
        points = points[np.sort(chosen)]
    points, simplices, neighbours = _triangulate(points)
    sizes, radii = _measure(points, simplices)
    steps = np.unique(radii)
    low, high = 0, len(steps) - 1
    while low < high:
        middle = (low + high) // 2
        kept = radii <= steps[middle]
        whole = _regions(kept, neighbours).max(initial=-1) == 0
        covers = len(np.unique(simplices[kept])) == len(np.unique(simplices))
        low, high = (low, middle) if whole and covers else (middle + 1, high)
    kept = radii <= steps[low + (len(steps) - 1 - low) // 2]
    return float(sizes[kept].sum())


def _triangulate(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.unique(points[np.isfinite(points).all(axis=1)], axis=0)
    needed = points.shape[1] + 1
    if len(points) < needed:
        raise ValueError(f"A surface needs at least {needed} points in different places")
    try:
        found = Delaunay(points)
    except QhullError:
        raise ValueError("The points lie in a line or plane, so they enclose nothing") from None
    return points, found.simplices, found.neighbors


def _measure(points: np.ndarray, simplices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Area or volume, and radius of the circumscribed circle or sphere, of each simplex."""
    origin = points[simplices[:, 0]]
    sides = points[simplices[:, 1:]] - origin[:, None]
    size = np.abs(np.linalg.det(sides)) / factorial(points.shape[1])
    longest = np.linalg.norm(sides, axis=2).max(axis=1)
    flat = size <= 1e-12 * longest ** points.shape[1]
    radius = np.full(len(simplices), np.inf)
    centre = np.linalg.solve(sides[~flat], (sides[~flat] ** 2).sum(axis=2)[..., None] / 2)
    radius[~flat] = np.linalg.norm(centre[..., 0], axis=1)
    return size, radius


def _regions(member: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    """Number the connected groups of simplices, with -1 for those that are not members."""
    result = np.full(len(member), -1)
    if not member.any():
        return result
    here = np.repeat(np.arange(len(member)), neighbours.shape[1])
    there = neighbours.ravel()
    joined = (there >= 0) & member[here] & member[there]
    graph = coo_array(
        (np.ones(joined.sum(), dtype=np.int8), (here[joined], there[joined])),
        shape=(len(member), len(member)),
    )
    labels = connected_components(graph, directed=False)[1]
    result[member] = np.unique(labels[member], return_inverse=True)[1]
    return result


def _drop_small(
    kept: np.ndarray, neighbours: np.ndarray, sizes: np.ndarray, smallest: float
) -> np.ndarray:
    region = _regions(kept, neighbours)
    if smallest <= 0 or not kept.any():
        return kept
    total = np.bincount(region[kept], weights=sizes[kept])
    return kept & (total >= smallest)[region]


def _boundary(simplices: np.ndarray, neighbours: np.ndarray, kept: np.ndarray) -> np.ndarray:
    outside = np.append(kept, False)[neighbours] == 0
    faces = []
    for corner in range(simplices.shape[1]):
        # Each neighbour is across the face opposite one corner.
        rows = kept & outside[:, corner]
        faces.append(np.delete(simplices[rows], corner, axis=1))
    return np.concatenate(faces)


def _edge_size(points: np.ndarray, faces: np.ndarray) -> float:
    sides = points[faces[:, 1:]] - points[faces[:, :1]]
    if points.shape[1] == 2:
        return float(np.linalg.norm(sides[:, 0], axis=1).sum())
    return float(np.linalg.norm(np.cross(sides[:, 0], sides[:, 1]), axis=1).sum() / 2)


def _above_odd_faces(surface: Surface, points: np.ndarray) -> np.ndarray:
    """A point is inside a closed surface if an odd number of faces lie directly above it."""
    corners = surface.points[surface.faces]
    # Move sideways very slightly, so that no point is directly below a corner or edge.
    reach = np.ptp(surface.points[:, :2], axis=0).max()
    x, y = points[:, 0] + reach * 1.234e-9, points[:, 1] + reach * 2.345e-9
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    turn = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    sloped = turn != 0
    a, b, c, turn = a[sloped], b[sloped], c[sloped], turn[sloped]
    tree = shapely.STRtree(shapely.polygons(np.stack([a, b, c], axis=1)[:, :, :2]))
    above = np.zeros(len(points), dtype=np.int64)
    for start in range(0, len(points), 100_000):
        rows = slice(start, start + 100_000)
        point, face = tree.query(shapely.points(x[rows], y[rows]), predicate="intersects")
        point = point + start
        fa, fb, fc = a[face], b[face], c[face]
        dx, dy = x[point] - fa[:, 0], y[point] - fa[:, 1]
        u = (dx * (fc[:, 1] - fa[:, 1]) - dy * (fc[:, 0] - fa[:, 0])) / turn[face]
        v = (dy * (fb[:, 0] - fa[:, 0]) - dx * (fb[:, 1] - fa[:, 1])) / turn[face]
        height = fa[:, 2] + u * (fb[:, 2] - fa[:, 2]) + v * (fc[:, 2] - fa[:, 2])
        above += np.bincount(point[height > points[point, 2]], minlength=len(points))
    return above % 2 == 1
