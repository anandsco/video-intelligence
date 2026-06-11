"""Geometry helpers for ROI and bbox calculations."""

from __future__ import annotations

from typing import Iterable


def bbox_center(bbox: list[float]) -> tuple[float, float]:
    """Return the bounding box center."""

    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def bbox_aspect_ratio(bbox: list[float]) -> float:
    """Return width / height for a bounding box."""

    x1, y1, x2, y2 = bbox
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    return width / height


def iou(bbox_a: list[float], bbox_b: list[float]) -> float:
    """Compute intersection over union."""

    ax1, ay1, ax2, ay2 = bbox_a
    bx1, by1, bx2, by2 = bbox_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = max(1e-6, area_a + area_b - inter)
    return inter / union


def point_in_polygon(point: tuple[float, float], polygon: Iterable[tuple[int, int]]) -> bool:
    """Return whether a point lies inside a polygon."""

    x, y = point
    vertices = list(polygon)
    inside = False
    j = len(vertices) - 1
    for i, (xi, yi) in enumerate(vertices):
        xj, yj = vertices[j]
        intersects = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-6) + xi)
        if intersects:
            inside = not inside
        j = i
    return inside


