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

SLACK = 1e-9
"""Sizes this close, as a share, are the same: adding up many small ones is not exact."""
PAIRS_AT_ONCE = 1_000_000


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
    # Join pieces that only touch across flat gaps before deciding which are small.
    kept = _fill_flat(points, simplices, neighbours, sizes, radii <= alpha * (1 + SLACK))
    if largest_hole > 0 and not kept.all():
        # Holes are the gaps that do not reach the outside.
        gap_of = _regions(~kept, neighbours)
        open_gaps = np.unique(gap_of[(neighbours == -1).any(axis=1) & ~kept])
        holes = ~kept & ~np.isin(gap_of, open_gaps)
        kept |= holes & (_sizes_of_groups(holes, simplices, sizes) <= largest_hole * (1 + SLACK))
    if smallest_region > 0:  # After filling holes, as in MATLAB.
        kept &= _sizes_of_groups(kept, simplices, sizes) >= smallest_region * (1 - SLACK)
    kept = _fill_flat(points, simplices, neighbours, sizes, kept)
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
    crossed = _below_odd_lines if surface.points.shape[1] == 2 else _above_odd_faces
    edge = cKDTree(surface.points).query(test, distance_upper_bound=1e-9)[0] == 0
    if surface.points.shape[1] == 2 and len(test):
        lines = shapely.STRtree(shapely.linestrings(surface.points[surface.faces]))
        edge[lines.query(shapely.points(test), predicate="intersects")[0]] = True
    found = crossed(surface, test) | edge
    if surface.points.shape[1] == 3:
        # Faces can also hold points without a corner nearby, such as in a stack that was cropped.
        low, high = surface.points.min(axis=0), surface.points.max(axis=0)
        slack = SLACK * float((high - low).max())
        near = np.flatnonzero(~found & ((test >= low - slack) & (test <= high + slack)).all(axis=1))
        found[near[_on_faces(surface.points[surface.faces], test[near], slack)]] = True
    result[known] = found
    return result


def signed_distance(surface: Surface, points: np.ndarray) -> np.ndarray:
    """Distance to the nearest place on the surface: positive inside and negative outside."""
    known = np.isfinite(points).all(axis=1)
    distance = np.full(len(points), np.nan)
    if surface.points.shape[1] == 2:
        lines = shapely.STRtree(shapely.linestrings(surface.points[surface.faces]))
        (which, _), found = lines.query_nearest(
            shapely.points(points[known]), return_distance=True, all_matches=False
        )
        nearest = np.empty(known.sum())
        nearest[which] = found
        distance[known] = nearest
    else:
        distance[known] = _to_triangles(surface.points[surface.faces], points[known])
    return np.where(inside(surface, points), distance, -distance)


def cut(surface: Surface, other: Surface, keep_inside: bool, cells: np.ndarray) -> Surface:
    """The part of one surface that is inside or outside another.

    In 2D this is exact. In 3D the two shapes and the ``cells`` are joined into tetrahedra, and
    those on the right side of both surfaces are kept.
    """
    if surface.points.shape[1] == 2:
        one, two = _polygons(surface), _polygons(other)
        shape = shapely.intersection(one, two) if keep_inside else shapely.difference(one, two)
        rings = [
            ring
            for part in shapely.get_parts(shape)
            if part.geom_type == "Polygon" and part.area > 0
            for ring in (part.exterior, *part.interiors)
        ]
        if not rings:
            raise ValueError("Nothing is left of the surface")
        parts = [shapely.get_coordinates(ring) for ring in rings]
        ends = np.concatenate([np.stack([p[:-1], p[1:]], axis=1) for p in parts])
        corners, faces = np.unique(ends.reshape(-1, 2), axis=0, return_inverse=True)
        size = float(shape.area)
        faces = np.reshape(faces, (-1, 2))
    else:
        near = cells[inside(surface, cells)]
        points, simplices, neighbours = _triangulate(
            np.vstack([surface.points, other.points, near])
        )
        middles = points[simplices].mean(axis=1)
        kept = inside(surface, middles) & (inside(other, middles) == keep_inside)
        sizes, _ = _measure(points, simplices)
        kept &= sizes > 0
        kept = _fill_flat(points, simplices, neighbours, sizes, kept)
        if not kept.any():
            raise ValueError("Nothing is left of the surface")
        faces = _boundary(simplices, neighbours, kept)
        used, renumbered = np.unique(faces, return_inverse=True)
        corners, faces = points[used], renumbered.reshape(faces.shape)
        size = float(sizes[kept].sum())
    return Surface(
        points=corners,
        faces=np.asarray(faces, dtype=np.int32),
        size=size,
        edge=_edge_size(corners, faces),
        alpha=surface.alpha,
        axes=surface.axes,
    )


def usual_reach(xy: np.ndarray) -> float:
    """A radius that spans the usual gaps between cells."""
    return float(8 * np.sqrt(np.ptp(xy, axis=0).prod() / max(len(xy), 1))) or 1.0


def tissue_size(points: np.ndarray, limit: int = 200_000) -> float:
    """Area or volume of a shape drawn moderately tightly around the points.

    This follows MATLAB's ``boundary`` with its usual shrink factor of 0.5: of the radii that keep
    all points in one piece, use the middle one. A section much wider than it is thick is measured
    as its area times its thickness, because a tight 3D shape would leave out the space between the
    outermost cells and the cut faces.
    """
    points = points[np.isfinite(points).all(axis=1)]
    if points.shape[1] == 3 and len(points):
        width = np.ptp(points[:, :2], axis=0).min()
        thickness = float(np.ptp(points[:, 2]))
        if thickness < width / 5:
            return tissue_size(points[:, :2], limit) * thickness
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
        covers = np.bincount(simplices[kept].ravel(), minlength=len(points)).all()
        whole = covers and _regions(kept, neighbours).max(initial=-1) == 0
        low, high = (low, middle) if whole else (middle + 1, high)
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


def _sizes_of_groups(member: np.ndarray, simplices: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """For each member, the total size of the members it is joined to, even if only at a corner.

    MATLAB groups both pieces and holes in this way.
    """
    result = np.zeros(len(member))
    corners = simplices[member]
    if not len(corners):
        return result
    here = np.repeat(np.arange(len(corners)), corners.shape[1])
    count = len(corners) + int(corners.max()) + 1
    graph = coo_array(
        (np.ones(len(here), dtype=np.int8), (here, corners.ravel() + len(corners))),
        shape=(count, count),
    )
    group = connected_components(graph, directed=False)[1][: len(corners)]
    result[member] = np.bincount(group, weights=sizes[member])[group]
    return result


def _fill_flat(
    points: np.ndarray,
    simplices: np.ndarray,
    neighbours: np.ndarray,
    sizes: np.ndarray,
    kept: np.ndarray,
) -> np.ndarray:
    """Keep simplices that enclose nothing if they lie between two that are kept.

    Evenly spaced points make many of these, which would otherwise leave faces inside the shape.
    """
    corners = points[simplices]
    longest = np.linalg.norm(corners[:, 1:] - corners[:, :1], axis=2).max(axis=1)
    flat = ~kept & (sizes <= 1e-9 * longest ** points.shape[1])
    if not flat.any() or not kept.any():
        return kept
    region = _regions(flat, neighbours)
    touched, total = np.zeros(region.max() + 1), np.zeros(region.max() + 1)
    for corner in range(simplices.shape[1]):
        beyond = neighbours[:, corner]
        edge = flat & ~np.append(flat, False)[beyond]
        area = _face_sizes(points, np.delete(simplices[edge], corner, axis=1))
        np.add.at(total, region[edge], area)
        np.add.at(touched, region[edge], area * np.append(kept, False)[beyond[edge]])
    # More than half means on both sides.
    return kept | (flat & (touched > 0.5001 * total)[region])


def _boundary(simplices: np.ndarray, neighbours: np.ndarray, kept: np.ndarray) -> np.ndarray:
    outside = np.append(kept, False)[neighbours] == 0
    faces = []
    for corner in range(simplices.shape[1]):
        # Each neighbour is across the face opposite one corner.
        rows = kept & outside[:, corner]
        faces.append(np.delete(simplices[rows], corner, axis=1))
    return np.concatenate(faces)


def _edge_size(points: np.ndarray, faces: np.ndarray) -> float:
    return float(_face_sizes(points, faces).sum())


def _face_sizes(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    sides = points[faces[:, 1:]] - points[faces[:, :1]]
    if points.shape[1] == 2:
        return np.asarray(np.linalg.norm(sides[:, 0], axis=1))
    return np.asarray(np.linalg.norm(np.cross(sides[:, 0], sides[:, 1]), axis=1) / 2)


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


def _below_odd_lines(surface: Surface, points: np.ndarray) -> np.ndarray:
    """A point is inside a closed outline if an odd number of its lines are directly above it."""
    ends = surface.points[surface.faces]
    ends = np.where((ends[:, 0, 0] > ends[:, 1, 0])[:, None, None], ends[:, ::-1], ends)
    ends = ends[ends[:, 0, 0] < ends[:, 1, 0]]
    top = surface.points[:, 1].max() + 1
    tree = shapely.STRtree(shapely.linestrings(ends))
    above = np.zeros(len(points), dtype=np.int64)
    for start in range(0, len(points), 50_000):
        part = points[start : start + 50_000]
        up = shapely.box(part[:, 0], part[:, 1], part[:, 0], np.maximum(part[:, 1], top))
        point, line = tree.query(up)
        (x1, y1), (x2, y2) = ends[line, 0].T, ends[line, 1].T
        x, y = part[point].T
        # Each line owns its left end only, so that a shared corner is counted once.
        crosses = (x1 <= x) & (x < x2) & (y1 + (x - x1) * (y2 - y1) / (x2 - x1) > y)
        above += np.bincount(point[crosses] + start, minlength=len(points))
    return above % 2 == 1


def _polygons(surface: Surface) -> shapely.Geometry:
    """Pieces may touch at corners and hold holes, so test each patch that the lines enclose."""
    lines = shapely.linestrings(surface.points[surface.faces])
    patches = shapely.get_parts(shapely.polygonize(lines))
    middles = shapely.get_coordinates(shapely.point_on_surface(patches))
    return shapely.union_all(patches[_below_odd_lines(surface, middles)])


def _on_faces(corners: np.ndarray, points: np.ndarray, slack: float) -> np.ndarray:
    """Which points are on a triangle. Only looks at triangles whose box the point is in."""
    low, high = corners.min(axis=1) - slack, corners.max(axis=1) + slack
    tree = shapely.STRtree(shapely.box(low[:, 0], low[:, 1], high[:, 0], high[:, 1]))
    result = np.zeros(len(points), dtype=np.bool_)
    for start in range(0, len(points), 20_000):
        part = points[start : start + 20_000]
        place, face = tree.query(shapely.points(part[:, 0], part[:, 1]))
        level = (part[place, 2] >= low[face, 2]) & (part[place, 2] <= high[face, 2])
        place, face = place[level], face[level]
        for some in range(0, len(place), PAIRS_AT_ONCE):
            rows = slice(some, some + PAIRS_AT_ONCE)
            touching = _triangle_distance(corners[face[rows]], part[place[rows]]) <= slack
            result[start + place[rows][touching]] = True
    return result


def _to_triangles(corners: np.ndarray, points: np.ndarray) -> np.ndarray:
    middles = corners.mean(axis=1)
    reach = np.linalg.norm(corners - middles[:, None], axis=2).max()
    tree = cKDTree(middles)
    result = np.empty(len(points))
    for start in range(0, len(points), 5_000):
        part = points[start : start + 5_000]
        _, first = tree.query(part, workers=-1)
        # Nothing further than this can be nearer than the triangle already found.
        limit = _triangle_distance(corners[first], part)
        around = limit + reach * (1 + 1e-9)
        counts = tree.query_ball_point(part, around, workers=-1, return_length=True)
        # A few large triangles can put every other one in reach, so take fewer points at once.
        for rows in np.split(
            np.arange(len(part)),
            np.flatnonzero(np.diff(np.cumsum(counts) // PAIRS_AT_ONCE)) + 1,
        ):
            lists = tree.query_ball_point(part[rows], around[rows], workers=-1)
            where = np.repeat(rows, counts[rows])
            face = np.concatenate(lists).astype(int)
            np.minimum.at(limit, where, _triangle_distance(corners[face], part[where]))
        result[start : start + 5_000] = limit
    return result


def _triangle_distance(corners: np.ndarray, points: np.ndarray) -> np.ndarray:
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    best = np.full(len(points), np.inf)
    for one, two in ((a, b), (b, c), (c, a)):
        along, away = two - one, points - one
        length = np.maximum((along**2).sum(axis=1), 1e-300)
        at = np.clip((away * along).sum(axis=1) / length, 0, 1)
        best = np.minimum(best, np.linalg.norm(away - at[:, None] * along, axis=1))
    # Directly over the middle of the triangle, the distance is straight down to it.
    normal = np.cross(b - a, c - a)
    size = np.linalg.norm(normal, axis=1)
    over = size > 0
    for one, two in ((a, b), (b, c), (c, a)):
        over &= (np.cross(two - one, points - one) * normal).sum(axis=1) >= 0
    height = np.abs(((points - a) * normal).sum(axis=1)) / np.maximum(size, 1e-300)
    return np.where(over, height, best)
