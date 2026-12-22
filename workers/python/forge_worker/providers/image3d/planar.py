"""Quality triangulation of an outlined region: conforming Delaunay with offset rings and a hex interior."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree

from .contour import Array, Outline, points_in_polygons, resample_uniform

Ints = NDArray[np.int64]


#: Extra points to insert for a given vertex spacing: (points, minimum gap) in priority order.
Layers = Callable[[float], list[tuple[Array, float]]]


#: Outlines with more vertices than this are noise rather than a shape.
_MOST_OUTLINE_POINTS = 9000


class MeshingError(Exception):
    """The outline could not be triangulated cleanly at this resolution."""


@dataclass
class PlanarMesh:
    """`points` starts with the outline vertices; `edges` are the oriented outline edges."""

    points: Array
    triangles: Ints
    edges: Ints
    #: Distance of every vertex to the outline, exactly 0 on it.
    distance: Array

    @property
    def outline_count(self) -> int:
        return len(self.edges)


def outline_tree(loops: list[Array]) -> cKDTree:
    return cKDTree(np.vstack([resample_uniform(loop, 0.25) for loop in loops]))


def _thin(points: Array, spacing: float) -> Array:
    """Greedy removal of points closer than `spacing` to an earlier one."""
    if len(points) < 2:
        return points
    pairs = cKDTree(points).query_pairs(spacing, output_type="ndarray")
    if len(pairs) == 0:
        return points
    pairs = np.sort(pairs, axis=1)
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    alive = np.ones(len(points), dtype=bool)
    for first, second in pairs.tolist():
        if alive[first]:
            alive[second] = False
    return points[alive]


def _inner_offsets(polygon: Array, distance: float) -> Array:
    """Mitred inward offset of polygon vertices."""
    forward = np.roll(polygon, -1, axis=0) - polygon
    forward /= np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack([forward[:, 1], -forward[:, 0]])
    bisector = normal + np.roll(normal, 1, axis=0)
    # |bisector|^2 / 2 = 1 + cos(turn): dividing by it puts the point at `distance` of both sides.
    scale = np.maximum(np.sum(bisector * bisector, axis=1, keepdims=True) / 2, 0.12)
    return np.asarray(polygon + distance * bisector / scale)


def hex_grid(low: Array, high: Array, spacing: float) -> Array:
    ys = np.arange(low[1], high[1] + spacing, spacing * np.sqrt(3) / 2)
    xs = np.arange(low[0], high[0] + spacing, spacing)
    grid = np.stack(np.meshgrid(xs, ys), axis=-1)
    grid[1::2, :, 0] += spacing / 2
    return np.asarray(grid.reshape(-1, 2))


def interior_points(
    loops: list[Array],
    tree: cKDTree,
    spacing: float,
    rings: list[float],
    layers: Layers,
    fill: float,
) -> Array:
    """Rings parallel to the outline, then the extra layers, then a hexagonal fill."""
    accepted = np.zeros((0, 2))
    boundary = np.vstack(loops)
    lengths = np.concatenate([np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1) for p in loops])
    local = cKDTree(boundary)

    def add(candidates: Array, gap: float, minimum: float) -> None:
        nonlocal accepted
        if len(candidates) == 0:
            return
        depth = tree.query(candidates)[0]
        candidates = candidates[depth > minimum]
        if len(accepted) and len(candidates):
            candidates = candidates[cKDTree(accepted).query(candidates)[0] > gap]
        if len(candidates):
            candidates = candidates[points_in_polygons(candidates, loops)]
        accepted = np.vstack([accepted, _thin(candidates, gap)])

    previous = 0.0
    for ring in rings:
        gap = min(0.55 * spacing, max(0.75 * (ring - previous), 0.3 * spacing))
        add(np.vstack([_inner_offsets(loop, ring) for loop in loops]), gap, 0.93 * ring)
        previous = ring
    for points, gap in layers(spacing):
        add(points, gap, 0.45 * (rings[0] if rings else 1.0))
    grid = hex_grid(boundary.min(axis=0), boundary.max(axis=0), fill * spacing)
    add(grid, 0.62 * fill * spacing, max(0.5 * spacing, previous))
    if len(accepted) == 0:
        return accepted
    # A point hugging a long outline edge would make a sliver: require some clearance.
    depth, nearest = local.query(accepted)
    return np.asarray(accepted[depth > 0.2 * np.minimum(lengths[nearest], spacing)])


def triangulate(loops: list[Array], interior: Array) -> PlanarMesh:
    """Delaunay triangulation of the region bounded by `loops`, containing every outline edge.

    Guarantees that each interior edge has at least one end inside, so that two height fields built on the
    result and sharing the outline form a closed 2-manifold.
    """
    outline = np.vstack(loops)
    following = np.concatenate(
        [np.roll(np.arange(len(p)), -1) + start for p, start in zip(loops, _starts(loops), strict=True)]
    )
    most = 1.5 * len(outline) + 2000
    inner = interior
    required = np.zeros((0, 2))  # Points splitting chords: never removed again, so that the loop converges.
    low, high = outline.min(axis=0), outline.max(axis=0)
    centre, size = (low + high) / 2, float((high - low).max()) + 1
    frame = centre + size * 12 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    for _ in range(40):
        count = len(outline)
        if count + len(required) > most:
            raise MeshingError("The outline crosses itself or is too intricate")
        points = np.vstack([outline, required, inner, frame])
        total = len(points)
        delaunay = Delaunay(points)
        simplices = delaunay.simplices.astype(np.int64)
        constraint = np.sort(np.column_stack([np.arange(count), following]), axis=1)
        constraint_keys = constraint[:, 0] * total + constraint[:, 1]
        corners = np.stack([simplices[:, [1, 2]], simplices[:, [2, 0]], simplices[:, [0, 1]]], axis=1)
        sides = np.sort(corners, axis=2)
        side_keys = sides[..., 0] * total + sides[..., 1]
        missing = ~np.isin(constraint_keys, side_keys)
        if missing.any():
            a, b = outline[missing.nonzero()[0]], outline[following[missing]]
            middle, radius = (a + b) / 2, np.linalg.norm(b - a, axis=1) / 2
            keep = np.ones(len(inner), dtype=bool)
            if len(inner):
                for hits in cKDTree(inner).query_ball_point(middle, radius):
                    keep[hits] = False
            if not keep.all():
                inner = inner[keep]
                continue
            split = np.nonzero(missing)[0]
            new_ids = count + np.arange(len(split))
            extended = np.append(following, following[split])
            extended[split] = new_ids
            following = extended
            outline = np.vstack([outline, middle])
            continue
        kept = _inside_triangles(points, simplices, delaunay.neighbors, side_keys, constraint_keys, loops)
        triangles = simplices[kept]
        kept_sides, kept_keys = sides[kept].reshape(-1, 2), side_keys[kept].reshape(-1)
        chord = (kept_sides < count).all(axis=1) & ~np.isin(kept_keys, constraint_keys)
        if chord.any():
            pairs = np.unique(kept_sides[chord], axis=0)
            required = np.vstack([required, (outline[pairs[:, 0]] + outline[pairs[:, 1]]) / 2])
            continue
        if (triangles >= total - 4).any() or len(triangles) == 0:
            raise MeshingError("Outline leaks")
        return _compact(points[:-4], triangles, np.column_stack([np.arange(count), following]))
    raise MeshingError("Triangulation did not converge")


def _starts(loops: list[Array]) -> list[int]:
    return [0, *np.cumsum([len(p) for p in loops])[:-1].tolist()]


def _inside_triangles(
    points: Array,
    simplices: Ints,
    neighbours: NDArray[np.int32],
    side_keys: Ints,
    constraint_keys: Ints,
    loops: list[Array],
) -> NDArray[np.bool_]:
    """Triangles are grouped by regions separated by outline edges; one test decides per region."""
    open_side = (neighbours >= 0) & ~np.isin(side_keys, constraint_keys)
    source, slot = np.nonzero(open_side)
    size = len(simplices)
    links = coo_array((np.ones(len(source)), (source, neighbours[source, slot])), shape=(size, size))
    regions, label = connected_components(links, directed=False)
    a, b, c = (points[simplices[:, i]] for i in range(3))
    area = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    order = np.argsort(area, kind="stable")
    largest = np.zeros(regions, dtype=np.int64)
    largest[label[order]] = order  # The last write per region wins: its largest triangle.
    inside = points_in_polygons((a + b + c)[largest] / 3, loops)
    return np.asarray(inside[label])


def _compact(points: Array, triangles: Ints, edges: Ints) -> PlanarMesh:
    """Drops unused points and orients triangles counter-clockwise on screen (y down)."""
    used = np.unique(triangles)
    count = len(edges)
    if not np.array_equal(used[:count], np.arange(count)):
        raise MeshingError("An outline vertex is not used")
    renumber = np.full(len(points), -1, dtype=np.int64)
    renumber[used] = np.arange(len(used))
    points, triangles = points[used], renumber[triangles]
    a, b, c = (points[triangles[:, i]] for i in range(3))
    cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    triangles[cross > 0] = triangles[cross > 0][:, ::-1]
    return PlanarMesh(points, triangles, edges, np.zeros(len(points)))


def mesh_region(
    outlines: list[Outline],
    budget: int,
    *,
    tolerance: float,
    rings: list[float] | None,
    layers: Layers,
    fill: float = 1.0,
) -> PlanarMesh:
    """Triangulates the region with about `budget` triangles.

    `rings` are absolute offsets from the outline, or None for offsets graded for a round edge. `fill` is
    the spacing of the background fill relative to the outline spacing.
    """
    area = max(sum(_polygon_area(o) for o in outlines), 4.0)
    spacing = float(np.sqrt(area / budget * 4 / np.sqrt(3)))
    best: PlanarMesh | None = None
    for _attempt in range(4):
        limited = float(np.clip(spacing, 0.9, 60.0))
        offsets = rings if rings is not None else [limited * k for k in (0.14, 0.5, 1.1)]
        mesh = _mesh_once(outlines, limited, tolerance, offsets, layers, fill)
        best = mesh
        ratio = len(mesh.triangles) / budget
        if 0.8 <= ratio <= 1.12 or (ratio < 1 and spacing <= 0.9):
            break
        spacing *= float(np.clip(ratio, 0.35, 2.5)) ** 0.55
        if ratio > 1:
            tolerance *= min(ratio, 2.0)
    assert best is not None
    return best


def _polygon_area(outline: Outline) -> float:
    points = np.vstack([p[:-1] for p in outline.pieces])
    x, y = points[:, 0], points[:, 1]
    return float(0.5 * np.sum(np.roll(x, -1) * y - x * np.roll(y, -1)))


def _mesh_once(
    outlines: list[Outline],
    spacing: float,
    tolerance: float,
    rings: list[float],
    layers: Layers,
    fill: float,
) -> PlanarMesh:
    error: MeshingError | None = None
    for refine in (1.0, 0.5, 0.2):
        loops = [o.sample(spacing * refine, tolerance * refine) for o in outlines]
        if sum(len(loop) for loop in loops) > _MOST_OUTLINE_POINTS:
            raise error or MeshingError("The outline has too many details")
        tree = outline_tree(loops)
        try:
            mesh = triangulate(loops, interior_points(loops, tree, spacing, rings, layers, fill))
        except MeshingError as exc:
            error = exc
            continue
        inner = mesh.points[mesh.outline_count :]
        mesh.distance[mesh.outline_count :] = np.maximum(tree.query(inner)[0], 1e-3)
        return mesh
    raise error or MeshingError("No triangulation")
