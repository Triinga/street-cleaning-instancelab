"""Algorithm footprints: the regions of a 2D instance space where an algorithm is good.

The construction follows the idea of the footprint stage of Instance Space
Analysis (Smith-Miles and Muñoz, ACM Computing Surveys 55(12), 2023) in a
simplified, dependency-free form:

1. triangulate the instances on which the algorithm is good (Delaunay);
2. drop triangles with an edge longer than ``max_edge`` (as a fraction of the
   diameter of the space), so distant good instances are not joined across
   regions where the algorithm was never observed;
3. drop triangles whose purity, the share of good instances among all labelled
   instances inside or on the triangle, is below ``min_purity``.

The remaining triangles form the footprint. It is reported with:

``area``
    footprint area as a share of the convex hull of all labelled instances;
``density``
    share of all labelled instances inside the footprint divided by ``area``
    (1 means as dense as the space on average);
``purity``
    good instances inside the footprint divided by all instances inside it;
``coverage``
    good instances inside the footprint divided by all good instances.

With the current few dozen instances these are exploratory descriptions of
where the published runs were good, not predictions for unseen instances.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

import numpy as np

Point = tuple[float, float]
Triangle = tuple[int, int, int]

DEFAULT_MAX_EDGE = 0.3
DEFAULT_MIN_PURITY = 0.55
"""ISA's default purity threshold for a footprint region."""

_TOLERANCE = 1e-12


class FootprintError(ValueError):
    """Raised for inconsistent footprint inputs."""


@dataclass(frozen=True, slots=True)
class Footprint:
    algorithm: str
    target: str
    triangles: tuple[tuple[Point, Point, Point], ...]
    good_total: int
    labelled_total: int
    inside: tuple[int, ...]
    good_inside: int
    area: float
    density: float | None
    purity: float | None
    coverage: float | None

    @property
    def empty(self) -> bool:
        return not self.triangles

    def summary(self) -> dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "target": self.target,
            "good": self.good_total,
            "labelled": self.labelled_total,
            "triangles": len(self.triangles),
            "area": self.area,
            "density": self.density,
            "purity": self.purity,
            "coverage": self.coverage,
        }


def _orientation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def triangle_area(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    return abs(_orientation(np.asarray(a), np.asarray(b), np.asarray(c))) / 2.0


def convex_hull_area(points: Sequence[Sequence[float]]) -> float:
    """Area of the convex hull (monotone chain); 0 for fewer than 3 points."""

    unique = sorted({(float(x), float(y)) for x, y in points})
    if len(unique) < 3:
        return 0.0

    def build(sequence):
        hull: list[tuple[float, float]] = []
        for point in sequence:
            while len(hull) >= 2 and _orientation(
                np.asarray(hull[-2]), np.asarray(hull[-1]), np.asarray(point)
            ) <= 0:
                hull.pop()
            hull.append(point)
        return hull

    lower = build(unique)
    upper = build(reversed(unique))
    hull = lower[:-1] + upper[:-1]
    area = 0.0
    for index, (x1, y1) in enumerate(hull):
        x2, y2 = hull[(index + 1) % len(hull)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def delaunay(points: Sequence[Sequence[float]]) -> tuple[Triangle, ...]:
    """Bowyer-Watson Delaunay triangulation of a small 2D point set.

    Returns index triples into ``points`` in counter-clockwise order.
    Duplicate points are triangulated once (the first index is used) and
    degenerate (zero-area) triangles are dropped. Intended for the tens to
    hundreds of instances of a reference set, not for large meshes.
    """

    coordinates = np.asarray(points, dtype=float)
    if coordinates.ndim != 2 or (len(coordinates) and coordinates.shape[1] != 2):
        raise FootprintError("points must be an (n, 2) sequence")
    seen: dict[tuple[float, float], int] = {}
    order = []
    for index, (x, y) in enumerate(coordinates):
        key = (float(x), float(y))
        if key not in seen:
            seen[key] = index
            order.append(index)
    if len(order) < 3:
        return ()

    unique = coordinates[order]
    low = unique.min(axis=0)
    span = float(np.max(unique.max(axis=0) - low)) or 1.0
    normalized = (unique - low) / span
    super_points = np.array([[-10.0, -10.0], [11.0, -10.0], [0.5, 12.0]])
    work = np.vstack((normalized, super_points))
    n = len(normalized)

    def circumcircle(triangle):
        a, b, c = (work[i] for i in triangle)
        d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
        if abs(d) < _TOLERANCE:
            return None
        ux = (
            (a @ a) * (b[1] - c[1]) + (b @ b) * (c[1] - a[1]) + (c @ c) * (a[1] - b[1])
        ) / d
        uy = (
            (a @ a) * (c[0] - b[0]) + (b @ b) * (a[0] - c[0]) + (c @ c) * (b[0] - a[0])
        ) / d
        centre = np.array([ux, uy])
        return centre, float((a - centre) @ (a - centre))

    triangles = {(n, n + 1, n + 2): circumcircle((n, n + 1, n + 2))}
    for index in range(n):
        point = work[index]
        bad = [
            triangle
            for triangle, circle in triangles.items()
            if circle is None
            or float((point - circle[0]) @ (point - circle[0])) < circle[1] - 1e-12
        ]
        edges: dict[tuple[int, int], int] = {}
        for triangle in bad:
            for edge in (
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ):
                key = tuple(sorted(edge))
                edges[key] = edges.get(key, 0) + 1
            del triangles[triangle]
        for (first, second), count in edges.items():
            if count == 1:
                new = (first, second, index)
                triangles[new] = circumcircle(new)

    result = []
    for triangle in triangles:
        if any(vertex >= n for vertex in triangle):
            continue
        a, b, c = triangle
        orientation = _orientation(work[a], work[b], work[c])
        if abs(orientation) < 1e-14:
            continue
        if orientation < 0:
            b, c = c, b
        result.append((order[a], order[b], order[c]))
    return tuple(sorted(result))


def _inside_or_on(point: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, scale: float) -> bool:
    tolerance = 1e-9 * scale * scale
    d1 = _orientation(a, b, point)
    d2 = _orientation(b, c, point)
    d3 = _orientation(c, a, point)
    has_negative = d1 < -tolerance or d2 < -tolerance or d3 < -tolerance
    has_positive = d1 > tolerance or d2 > tolerance or d3 > tolerance
    return not (has_negative and has_positive)


def build_footprint(
    coordinates: Sequence[Sequence[float]],
    labels: Sequence[bool | None],
    *,
    algorithm: str = "",
    target: str = "",
    max_edge: float = DEFAULT_MAX_EDGE,
    min_purity: float = DEFAULT_MIN_PURITY,
) -> Footprint:
    """Footprint of the instances labelled ``True`` among labelled instances.

    ``labels`` aligns with ``coordinates``; ``None`` marks an instance whose
    label is unknown, which is ignored everywhere.
    """

    points = np.asarray(coordinates, dtype=float)
    if len(points) != len(labels):
        raise FootprintError("coordinates and labels must have the same length")
    if not (isfinite(max_edge) and max_edge > 0):
        raise FootprintError("max_edge must be positive")
    if not (isfinite(min_purity) and 0.0 <= min_purity <= 1.0):
        raise FootprintError("min_purity must be in [0, 1]")

    labelled = [index for index, value in enumerate(labels) if value is not None]
    good = [index for index in labelled if labels[index]]
    hull_area = convex_hull_area(points[labelled]) if labelled else 0.0
    if labelled:
        spread = points[labelled]
        diameter = float(
            np.max(np.linalg.norm(spread[:, None, :] - spread[None, :, :], axis=-1))
        )
    else:
        diameter = 0.0
    scale = diameter or 1.0

    kept: list[tuple[int, int, int]] = []
    if len(good) >= 3 and hull_area > 0:
        for triangle in delaunay(points[good]):
            corners = [good[vertex] for vertex in triangle]
            a, b, c = (points[i] for i in corners)
            longest = max(
                float(np.linalg.norm(a - b)),
                float(np.linalg.norm(b - c)),
                float(np.linalg.norm(c - a)),
            )
            if longest > max_edge * diameter:
                continue
            members = [
                index for index in labelled if _inside_or_on(points[index], a, b, c, scale)
            ]
            purity = sum(1 for index in members if labels[index]) / len(members)
            if purity + 1e-12 < min_purity:
                continue
            kept.append(tuple(corners))

    inside = sorted(
        {
            index
            for index in labelled
            for corners in kept
            if _inside_or_on(points[index], *(points[i] for i in corners), scale)
        }
    )
    good_inside = sum(1 for index in inside if labels[index])
    area = sum(triangle_area(*(points[i] for i in corners)) for corners in kept)
    area_share = area / hull_area if hull_area else 0.0
    return Footprint(
        algorithm=algorithm,
        target=target,
        triangles=tuple(
            tuple((float(points[i][0]), float(points[i][1])) for i in corners)
            for corners in kept
        ),
        good_total=len(good),
        labelled_total=len(labelled),
        inside=tuple(inside),
        good_inside=good_inside,
        area=area_share,
        density=(len(inside) / len(labelled)) / area_share if area_share else None,
        purity=good_inside / len(inside) if inside else None,
        coverage=good_inside / len(good) if good else None,
    )
