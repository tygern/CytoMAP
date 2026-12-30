"""Distances from cells to cell types, drawings and regions."""

import numpy as np
import shapely
from scipy.spatial import cKDTree


def to_nearest(points: np.ndarray, targets: np.ndarray) -> np.ndarray:
    known, result = _start(points)
    targets = targets[np.isfinite(targets).all(axis=1)]
    if len(targets):
        result[known] = cKDTree(targets).query(points[known], workers=-1)[0]
    return result


def to_other_members(points: np.ndarray, member: np.ndarray) -> np.ndarray:
    """Distance to the nearest member. For the members themselves, to the nearest other one."""
    known, result = _start(points)
    targets = points[known & member]
    if not len(targets):
        return result
    if len(targets) == 1:
        distance = np.linalg.norm(points[known] - targets[0], axis=1)
        result[known] = np.where(member[known], np.nan, distance)
        return result
    # A member always finds itself, so its second nearest is another cell, even in the same place.
    nearest = cKDTree(targets).query(points[known], k=2, workers=-1)[0]
    result[known] = np.where(member[known], nearest[:, 1], nearest[:, 0])
    return result


def count_within(points: np.ndarray, member: np.ndarray, radius: float) -> np.ndarray:
    """Members within ``radius`` of each cell, not counting the cell itself."""
    known, result = _start(points)
    targets = points[known & member]
    if len(targets):
        tree = cKDTree(targets)
        near = tree.query_ball_point(points[known], radius, workers=-1, return_length=True)
        result[known] = near - member[known]
    else:
        result[known] = 0
    return result


def to_polygons(xy: np.ndarray, polygons: list[np.ndarray]) -> np.ndarray:
    """Distance to the nearest edge: positive inside any polygon and negative outside them all."""
    known, result = _start(xy)
    points = shapely.points(xy[known])
    best = np.full(len(points), -np.inf)
    for corners in polygons:
        shape = shapely.Polygon(corners)
        shapely.prepare(shape)
        distance = shapely.distance(shape.exterior, points)
        best = np.maximum(best, np.where(shapely.intersects(shape, points), distance, -distance))
    result[known] = best
    return result


def _start(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.isfinite(points).all(axis=1), np.full(len(points), np.nan)
