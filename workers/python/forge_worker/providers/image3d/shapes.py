"""Shape builders working on the flat silhouette: inflated volume, extruded logo and bas-relief."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from .atlas import Chart, Finish, Layout, back_view, bake, plan_layout
from .contour import Array, Outline, marching_squares, points_in_polygons, resample_uniform
from .heights import Volume, build_volume, ridge_points
from .planar import PlanarMesh, hex_grid, mesh_region, outline_tree
from .subject import Subject, find_outlines, luminance
from .surface import Surface

#: Resolution of the side strip along the outlines.
_STRIP_SAMPLES = 1024
NO_POINTS: Array = np.zeros((0, 4))


@dataclass(frozen=True)
class Options:
    depth: float
    detail: float
    smoothing: int
    bevel: float
    back: str
    finish: Finish
    texture_size: int
    base: str
    hollow: bool
    #: Triangle targets: the main mesh, then each level of detail.
    budgets: tuple[int, ...]
    #: Raised when a silhouette is too intricate to be meshed as it is.
    simplify: int = 0
    #: The artwork was pixel art before being smoothed.
    from_pixels: bool = False


@dataclass
class Model:
    """One surface per level of detail, sharing one material."""

    surfaces: list[Surface]
    material: Any
    crease_degrees: float


def _chart_uv(points: Array, size: tuple[int, int], layout: Layout, *, back: bool) -> Array:
    unit = (points + 0.5) / np.array(size, dtype=np.float64)
    if back:
        unit = unit * np.array([-1.0, 1.0]) + np.array([1.0, 0.0])
    return (layout.back if back else layout.front).map(np.clip(unit, 0, 1))


def _two_sided(
    mesh: PlanarMesh, front_z: Array, back_z: Array, size: tuple[int, int], layout: Layout
) -> Surface:
    """Closes a region with two sheets. Where the sheets differ on the outline, walls join them."""
    count, rim = len(mesh.points), mesh.outline_count
    flat = np.column_stack([mesh.points[:, 0], -mesh.points[:, 1]])
    front = np.column_stack([flat, front_z])
    back = np.column_stack([flat, back_z])
    front_uv = _chart_uv(mesh.points, size, layout, back=False)[mesh.triangles]
    flipped = mesh.triangles[:, ::-1]
    back_uv = _chart_uv(mesh.points, size, layout, back=True)[flipped]
    walled = bool((front_z[:rim] - back_z[:rim]).max() > 1e-9)
    if not walled:
        renumber = np.concatenate([np.arange(rim), np.arange(count, 2 * count - rim)])
        return Surface(
            np.vstack([front, back[rim:]]),
            np.vstack([mesh.triangles, renumber[flipped]]),
            np.concatenate([front_uv, back_uv]),
        )
    walls, wall_uv = side_walls(mesh, layout, bottom=np.arange(rim) + count)
    # Walls that shrink to nothing where the sheets meet would leave folded triangles: weld them.
    weld = np.arange(2 * count)
    meeting = np.flatnonzero(front_z[:rim] - back_z[:rim] < 1e-9)
    weld[meeting + count] = meeting
    walls = weld[walls]
    upright = (walls != np.roll(walls, 1, axis=1)).all(axis=1)
    used = np.unique(weld)
    faces = np.vstack([mesh.triangles, weld[flipped + count], walls[upright]])
    return Surface(
        np.vstack([front, back])[used],
        np.searchsorted(used, faces),
        np.concatenate([front_uv, back_uv, wall_uv[upright]]),
    )


def side_walls(
    mesh: PlanarMesh, layout: Layout, *, bottom: NDArray[np.int64]
) -> tuple[NDArray[np.int64], Array]:
    """Quads between the front outline and the vertices `bottom` below it, unrolled along the strip."""
    tail, head = mesh.edges[:, 0], mesh.edges[:, 1]
    start, end = _strip_coordinates(mesh)
    triangles = np.vstack(
        [np.column_stack([head, tail, bottom[tail]]), np.column_stack([head, bottom[tail], bottom[head]])]
    )
    upper, lower = np.full(len(tail), 0.25), np.full(len(tail), 0.75)
    a, b = np.column_stack([start, upper]), np.column_stack([start, lower])
    c, d = np.column_stack([end, upper]), np.column_stack([end, lower])
    corners = np.concatenate([np.stack([c, a, b], axis=1), np.stack([c, b, d], axis=1)])
    return triangles, layout.strip.map(corners)


def _strip_coordinates(mesh: PlanarMesh) -> tuple[Array, Array]:
    """Position (0..1) along all outlines, laid end to end, of both ends of every outline edge.

    A small gutter separates the outlines so that their colours never mix.
    """
    following = dict(mesh.edges.tolist())
    loops: list[list[int]] = []
    remaining = set(following)
    for first in mesh.edges[:, 0].tolist():
        if first in remaining:
            loops.append([])
        while first in remaining:
            remaining.discard(first)
            loops[-1].append(first)
            first = following[first]
    start, end = np.zeros(len(following)), np.zeros(len(following))
    lengths = np.linalg.norm(mesh.points[mesh.edges[:, 1]] - mesh.points[mesh.edges[:, 0]], axis=1)
    by_tail = np.zeros(len(following))
    by_tail[mesh.edges[:, 0]] = lengths
    gutter = min(3 / _STRIP_SAMPLES, 0.2 / len(loops))
    scale = (1 - 2 * gutter * len(loops)) / lengths.sum()
    at = 0.0
    for loop in loops:
        ends = at + gutter + np.cumsum(by_tail[loop]) * scale
        start[loop] = np.concatenate([[at + gutter], ends[:-1]])
        end[loop] = ends
        at = float(ends[-1]) + gutter
    return start, end


def _strip_colours(mesh: PlanarMesh, subject: Subject) -> NDArray[np.uint8]:
    """Side colours: the image just inside the outline, softened along it and slightly darker."""
    start, end = _strip_coordinates(mesh)
    order = np.argsort(start)
    at = (np.arange(_STRIP_SAMPLES) + 0.5) / _STRIP_SAMPLES
    edge = order[np.clip(np.searchsorted(start[order], at, side="right") - 1, 0, len(order) - 1)]
    height, width = subject.rgb.shape[:2]
    total = np.zeros((_STRIP_SAMPLES, 3), dtype=np.float32)
    along = np.clip((at - start[edge]) / np.maximum(end[edge] - start[edge], 1e-12), 0, 1)[:, None]
    a, b = mesh.points[mesh.edges[edge, 0]], mesh.points[mesh.edges[edge, 1]]
    direction = (b - a) / np.maximum(np.linalg.norm(b - a, axis=1, keepdims=True), 1e-9)
    inward = np.column_stack([direction[:, 1], -direction[:, 0]])
    offsets = (0,) if subject.pixel_art else (-3, -1.5, 0, 1.5, 3)
    for shift in offsets:
        points = a + along * (b - a) + 3.0 * inward + shift * direction
        pixel = np.floor((points + 0.5) * np.array([width, height]) / np.array(subject.size)).astype(int)
        total += subject.rgb[np.clip(pixel[:, 1], 0, height - 1), np.clip(pixel[:, 0], 0, width - 1)]
    return np.asarray(total / len(offsets) * 0.8, dtype=np.uint8)[None]


def _occlusion(volume: Volume, height: Array, size: tuple[int, int]) -> Array:
    """Darkens creases: how far a point lies below the average height around it."""
    result = np.ones(height.shape)
    for sigma, gain in ((3.0, 0.9), (8.0, 0.5)):
        around = ndimage.gaussian_filter(height, sigma) - height
        result -= gain * np.clip(around / (sigma * volume.step), 0, 0.5)
    inside = np.clip(volume.signed / (4 * volume.step), 0, 1)
    result = 1 - (1 - np.clip(result, 0.35, 1)) * inside
    rows, columns = round(size[1] / volume.step), round(size[0] / volume.step)
    return np.asarray(result[:rows, :columns])


def _grid_points(volume: Volume) -> tuple[Array, Array]:
    ys, xs = np.mgrid[0 : volume.signed.shape[0], 0 : volume.signed.shape[1]]
    points = np.column_stack([xs.reshape(-1), ys.reshape(-1)]) * volume.step
    return points, np.maximum(volume.signed.reshape(-1), 0)


def blockiness(outlines: list[Outline], extent: float) -> float:
    """Share of the main outline made of upright or level straight sides that have a counterpart."""
    points = np.vstack([p[:-1] for p in outlines[0].pieces])
    loop = resample_uniform(points, extent / 120)
    count, start = len(loop), 0
    low, high = loop.min(axis=0), loop.max(axis=0)
    centre, half = (low + high) / 2, (high - low) / 2
    tolerance = 0.006 * extent
    # Straight length facing right, down, left and up.
    facing = np.zeros(4)
    while start < count:
        length = 8
        while length < count and _sag(loop, start, length) < tolerance:
            length += 2
        length -= 2
        # An arc as wide as the subject leaves its chord after 0.16 of the extent.
        if length < 0.17 * 120:
            start += 1
            continue
        side = loop[(start + length) % count] - loop[start]
        quarter = np.arctan2(side[1], side[0]) / (np.pi / 2)
        middle = np.abs(loop[start] + side / 2 - centre) / half
        # A trunk or a bottleneck also has parallel sides, but close to the axis.
        if abs(quarter - round(quarter)) < 0.09 and middle[1 - round(quarter) % 2] > 0.4:
            facing[round(quarter) % 4] += length
        start += length
    return float(2 * max(min(facing[0], facing[2]), min(facing[1], facing[3])) / count)


def _sag(loop: Array, start: int, length: int) -> float:
    """Largest distance between a stretch of the loop and its chord."""
    run = loop[np.arange(start, start + length + 1) % len(loop)] - loop[start % len(loop)]
    chord = run[-1] / max(float(np.hypot(*run[-1])), 1e-9)
    return float(np.abs(run[:, 0] * chord[1] - run[:, 1] * chord[0]).max())


def solid(subject: Subject, options: Options) -> Model:
    """A built object: walls straight from front to back, rounded edges, thinner secondary parts."""
    outlines = find_outlines(
        subject, smoothing=options.smoothing // 2, corner_degrees=36, simplify=options.simplify
    )
    volume = build_volume(subject, outlines)
    widest = float(volume.girth.max())
    half = 0.85 * widest * options.depth
    radius = min(0.35 * half, 0.13 * widest) * (0.3 + 1.4 * options.bevel)
    layout = plan_layout(options.texture_size, subject.size[0] / subject.size[1])

    def thickness(points: Array) -> Array:
        # Chimneys, spoilers and masts are not as deep as the body carrying them.
        share = np.clip(volume.part_radius(points) / (0.36 * widest), 0, 1)
        return np.asarray(np.maximum(half * share * share * (3 - 2 * share), 1.6 * radius))

    def bulge(points: Array, distance: Array) -> Array:
        regions = volume.sculpted_height(points, distance, 1.0) / volume.peak
        fade = np.clip((distance - radius) / (0.03 * max(subject.size)), 0, 1)
        return np.asarray(0.09 * widest * options.detail * regions * fade)

    surfaces, first = [], None
    for budget in options.budgets:
        segments = 5 if budget >= 20_000 else 3 if budget >= 5_000 else 2
        mesh = mesh_region(
            outlines,
            int(budget * 0.45),
            tolerance=0.15,
            rings=_fillet_rings(radius, segments),
            layers=lambda s: [(ridge_points(volume, s), 0.6 * s)],
        )
        first = first or mesh
        body = thickness(mesh.points) + _fillet(mesh.distance, radius)
        surfaces.append(
            _two_sided(mesh, body + bulge(mesh.points, mesh.distance), -body, subject.size, layout)
        )
    assert first is not None
    points, distance = _grid_points(volume)
    raised = (thickness(points) + bulge(points, distance)).reshape(volume.signed.shape)
    material = bake(
        layout,
        Chart(subject.rgb, _occlusion(volume, raised, subject.size)),
        Chart(np.ascontiguousarray(back_view(subject, options.back)[:, ::-1])),
        _strip_colours(first, subject),
        options.finish,
        detail=options.detail * subject.sharpness,
        crisp=subject.pixel_art,
    )
    return Model(surfaces, material, 38.0)


def natural(subject: Subject, options: Options) -> Model:
    """Picks straight walls for built objects and an inflated volume for everything else."""
    outlines = find_outlines(subject, smoothing=options.smoothing // 2, corner_degrees=36)
    extent = max(subject.size)
    wide = float(ndimage.distance_transform_edt(subject.field > 0.5).max()) > 0.13 * extent
    # Every shape drawn on a pixel grid has some level and upright sides.
    least = 0.3 if options.from_pixels else 0.2
    return (solid if wide and blockiness(outlines, extent) > least else inflate)(subject, options)


def inflate(subject: Subject, options: Options) -> Model:
    outlines = find_outlines(
        subject, smoothing=options.smoothing, corner_degrees=48, simplify=options.simplify
    )
    volume = build_volume(subject, outlines, standing=True)
    # A little flatter than a true solid of revolution, which looks bloated.
    depth = 0.85 * options.depth
    surfaces, first = [], None
    layout = plan_layout(options.texture_size, subject.size[0] / subject.size[1])
    for budget in options.budgets:
        mesh = mesh_region(
            outlines,
            budget // 2,
            tolerance=0.25,
            rings=None,
            layers=lambda s: [(ridge_points(volume, s), 0.6 * s)],
        )
        first = first or mesh
        distance = volume.clearance(mesh.points)
        front = volume.sculpted_height(mesh.points, distance, options.detail)
        back = volume.round_height(mesh.points, distance) * 0.86
        rim = np.arange(len(distance)) < mesh.outline_count
        # Either closed on the outline, or cut by the ground and closed by a sole.
        front[rim & (distance < 0.5)] = back[rim & (distance < 0.5)] = 0
        surfaces.append(_two_sided(mesh, front * depth, -back * depth, subject.size, layout))
    assert first is not None
    points, distance = _grid_points(volume)
    sculpted = volume.sculpted_height(points, distance, options.detail).reshape(volume.signed.shape)
    chart = Chart(subject.rgb, _occlusion(volume, sculpted * depth, subject.size))
    behind = Chart(np.ascontiguousarray(back_view(subject, options.back)[:, ::-1]))
    material = bake(
        layout,
        chart,
        behind,
        _strip_colours(first, subject),
        options.finish,
        detail=options.detail * subject.sharpness,
        crisp=subject.pixel_art,
    )
    return Model(surfaces, material, 70.0)


def _fillet(distance: Array, radius: float) -> Array:
    """Quarter-round edge profile: -radius on the outline, 0 from `radius` inwards."""
    if radius <= 0:
        return np.zeros(len(distance))
    inward = np.clip(1 - distance / radius, 0, 1)
    return np.asarray(-radius * (1 - np.sqrt(1 - inward**2)))


def _fillet_rings(radius: float, segments: int) -> list[float]:
    if radius <= 0:
        return []
    angles = np.linspace(0, np.pi / 2, segments + 1)[1:]
    return [float(r) for r in radius * (1 - np.cos(angles))]


def extrude(subject: Subject, options: Options) -> Model:
    outlines = find_outlines(
        subject, smoothing=options.smoothing // 2, corner_degrees=36, simplify=options.simplify
    )
    volume = build_volume(subject, outlines)
    thickness = 0.16 * max(subject.size) * options.depth
    # Strokes thinner than the fillet would lose their flat top.
    widths = volume.signed[volume.signed > 0]
    usual = float(np.percentile(widths, 90)) if len(widths) else 1.0
    radius = min(0.48 * thickness, 0.9 * usual) * options.bevel
    layout = plan_layout(options.texture_size, subject.size[0] / subject.size[1])
    surfaces, first = [], None
    for budget in options.budgets:
        segments = 5 if budget >= 20_000 else 3 if budget >= 5_000 else 2
        mesh = mesh_region(
            outlines,
            int(budget * 0.45),
            tolerance=0.12,
            rings=_fillet_rings(radius, segments),
            layers=lambda s: [(ridge_points(volume, s), 0.6 * s)] if radius > 0 else [],
            fill=2.0,
        )
        first = first or mesh
        z = thickness / 2 + _fillet(mesh.distance, radius)
        surfaces.append(_two_sided(mesh, z, -z, subject.size, layout))
    assert first is not None
    behind = Chart(np.ascontiguousarray(back_view(subject, options.back)[:, ::-1]))
    material = bake(
        layout,
        Chart(subject.rgb),
        behind,
        _strip_colours(first, subject),
        options.finish,
        detail=0.5 * options.detail * subject.sharpness,
        crisp=subject.pixel_art,
    )
    return Model(surfaces, material, 32.0)


def _base_outline(base: str, subject: Subject, *, full_frame: bool) -> tuple[Outline, Array, Array]:
    """Plate outline around the subject, with its lower and upper corners."""
    width, height = subject.size
    centre = np.array([width - 1, height - 1]) / 2
    if base == "round":
        radius = (min(width, height) / 2 if full_frame else np.hypot(width, height) * 0.44) + 1.0
        if not full_frame:
            radius = max(radius, 0.6 * max(width, height))
        angle = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
        loop = centre + radius * np.column_stack([np.cos(angle), -np.sin(angle)])
    else:
        margin = -0.01 if full_frame else 0.13
        half = np.array([width, height]) / 2 + margin * max(width, height)
        corner = 0.09 * float(half.min())
        angle = np.linspace(0, np.pi / 2, 60)
        parts = []
        for turn, (sx, sy) in enumerate(((1, -1), (-1, -1), (-1, 1), (1, 1))):
            arc = angle + turn * np.pi / 2
            middle = centre + np.array([sx, sy]) * (half - corner)
            parts.append(middle + corner * np.column_stack([np.cos(arc), -np.sin(arc)]))
        loop = np.vstack(parts)
    return Outline(loop, smoothing=0, corner_degrees=80), loop.min(axis=0), loop.max(axis=0)


def _expand(subject: Subject, low: Array, high: Array, colour: Array) -> tuple[Subject, Array]:
    """Subject redrawn on a larger plate-coloured canvas; returns it with the shift of its coordinates."""
    before = np.ceil(np.maximum(-low, 0)).astype(int) + 2
    after = np.ceil(np.maximum(high - np.array(subject.size) + 1, 0)).astype(int) + 2
    field = np.pad(subject.field, ((before[1], after[1]), (before[0], after[0])))
    source = np.array([subject.rgb.shape[1], subject.rgb.shape[0]]) / np.array(subject.size)
    first, last = np.round(before * source).astype(int), np.round(after * source).astype(int)
    pad = ((first[1], last[1]), (first[0], last[0]))
    alpha = np.pad(subject.alpha, pad)
    rgb = np.pad(subject.rgb, (*pad, (0, 0)), mode="edge").astype(np.float32)
    blended = rgb * alpha[..., None] + colour * (1 - alpha[..., None])
    canvas = np.asarray(np.clip(blended, 0, 255), dtype=np.uint8)
    return Subject(canvas, alpha, field, subject.pixel_art, subject.scale), before.astype(np.float64)


def _plate_colour(subject: Subject) -> Array:
    """A quiet, darker relative of the subject's average colour."""
    solid = subject.alpha > 0.5
    mean = subject.rgb[solid].mean(axis=0) if solid.any() else np.full(3, 128.0)
    grey = mean.mean()
    level = 104.0 if grey > 125 else 165.0
    return np.asarray(np.clip((0.45 * (mean - grey) + grey) * level / max(grey, 20.0), 20, 200))


def relief(subject: Subject, options: Options, *, full_frame: bool) -> Model:
    if options.base == "none":
        return _free_relief(subject, options)
    plate, low, high = _base_outline(options.base, subject, full_frame=full_frame)
    if not full_frame:
        subject, shift = _expand(subject, low, high, _plate_colour(subject))
        plate = Outline(np.vstack([p[:-1] for p in plate.pieces]) + shift, smoothing=0, corner_degrees=80)
        low, high = low + shift, high + shift
    size = subject.size
    extent = float((high - low).max())
    volume, contours, cliffs = _relief_volume(subject, options, full_frame=full_frame)
    thickness = 0.055 * extent * max(options.depth, 0.3)
    fillet = min(0.4 * thickness, 0.02 * extent) * (0.25 + 0.75 * options.bevel)
    rim_width = 0.035 * extent
    rim_height = (0.045 if full_frame else 0.02) * extent * options.depth
    rings = [*_fillet_rings(fillet, 3), rim_width, rim_width + 0.35 * rim_height, rim_width + rim_height]
    layout = plan_layout(options.texture_size, size[0] / size[1])
    surfaces, first = [], None
    for budget in options.budgets:
        mesh = mesh_region(
            [plate],
            int(budget * 0.95),
            tolerance=0.1,
            rings=rings,
            layers=lambda s: _subject_layers(contours, cliffs, s),
            fill=1.0 if full_frame else 2.4,
        )
        first = first or mesh
        fall = np.clip((mesh.distance - rim_width) / rim_height, 0, 1)
        rim = rim_height * (1 - fall * fall * (3 - 2 * fall))
        z = thickness + rim + _fillet(mesh.distance, fillet) + volume(mesh.points) * fall
        surfaces.append(_flat_backed(mesh, z, size, layout))
    assert first is not None
    material = bake(
        layout,
        Chart(subject.rgb),
        Chart(_plain_back(subject, first)),
        _strip_colours(first, subject),
        options.finish,
        detail=options.detail * subject.sharpness,
        crisp=subject.pixel_art,
    )
    return Model(surfaces, material, 40.0)


def _plain_back(subject: Subject, mesh: PlanarMesh) -> NDArray[np.uint8]:
    colour = np.median(_strip_colours(mesh, subject)[0], axis=0)
    return np.full((8, 8, 3), colour, dtype=np.uint8)


def _subject_layers(contours: list[Array], cliffs: Array, spacing: float) -> list[tuple[Array, float]]:
    """Dense vertices along the foot of the relief and a fine fill inside it."""
    if len(cliffs):
        rows = [cliffs[:, :2] + side * 0.6 * spacing * cliffs[:, 2:] for side in (0, 1, -1)]
        return [(row, 0.45 * spacing) for row in rows]
    if not contours:
        return []
    # The rows are farther apart than half the vertex spacing along them: every edge of the foot is then
    # a Delaunay edge and the relief never leaks onto the plate.
    foot = [resample_uniform(loop, 0.45 * spacing) for loop in contours]
    layers = [(np.vstack(foot), 0.3 * spacing)]
    tree = outline_tree(contours)
    boundary = np.vstack(contours)
    grid = hex_grid(boundary.min(axis=0), boundary.max(axis=0), spacing)
    grid = grid[points_in_polygons(grid, contours)]
    depth = tree.query(grid)[0]
    for offset in (0.3 * spacing, 0.75 * spacing):
        layers.append((_offset_inside(foot, contours, offset), min(0.45 * spacing, 0.95 * offset)))
    layers.append((grid[depth > 1.1 * spacing], 0.6 * spacing))
    return layers


def _offset_inside(loops: list[Array], contours: list[Array], offset: float) -> Array:
    points = []
    for loop in loops:
        tangent = np.roll(loop, -1, axis=0) - np.roll(loop, 1, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        points.append(loop + offset * np.column_stack([tangent[:, 1], -tangent[:, 0]]))
    candidates = np.vstack(points)
    depth = outline_tree(contours).query(candidates)[0]
    return candidates[(depth > 0.85 * offset) & points_in_polygons(candidates, contours)]


def _relief_volume(subject: Subject, options: Options, *, full_frame: bool) -> tuple[Any, list[Array], Array]:
    """Height above the plate as a function of position, outlines of the raised part and cliff points."""
    amplitude = 0.075 * max(subject.size) * options.depth
    if full_frame:
        light = np.asarray(
            Image.fromarray(luminance(subject.rgb)).resize(subject.size, Image.Resampling.BOX),
            dtype=np.float64,
        )
        broad, fine = ndimage.gaussian_filter(light, 12), ndimage.gaussian_filter(light, 3.0)
        height = 0.55 * broad + (0.35 + 0.6 * options.detail) * (fine - broad) + 0.1 * fine
        height = height - np.percentile(height, 1)
        height *= amplitude * 0.55 / max(float(np.percentile(height, 99.5)), 0.12)

        def picture(points: Array) -> Array:
            return np.maximum(
                ndimage.map_coordinates(height, [points[:, 1], points[:, 0]], order=1, mode="nearest"), 0
            )

        return picture, [], _cliffs(height)
    outlines = find_outlines(
        subject, smoothing=options.smoothing, corner_degrees=48, simplify=options.simplify
    )
    volume = build_volume(subject, outlines)
    contours = [o.sample(4.0, 0.15) for o in outlines]
    tree = outline_tree(contours)

    def raised(points: Array) -> Array:
        distance = np.asarray(tree.query(points)[0])
        inside = points_in_polygons(points, contours) & (distance > 0.3)
        result = np.zeros(len(points))
        height = volume.sculpted_height(points[inside], distance[inside], min(1.0, 0.35 + options.detail))
        result[inside] = amplitude * (height / volume.peak) ** 0.75
        return result

    return raised, contours, NO_POINTS


def _cliffs(height: Array) -> Array:
    """Points along the steep steps of a height field, with the direction across them (x, y, nx, ny)."""
    slope_y, slope_x = np.gradient(ndimage.gaussian_filter(height, 1.0))
    slope = np.hypot(slope_x, slope_y)
    steep = 0.25 * float(slope.max(initial=0.0))
    found = [np.zeros((0, 4))]
    for level in np.linspace(height.min(), height.max(), 9)[1:-1]:
        for loop in marching_squares(height - level + 0.5):
            points = resample_uniform(loop, 2.0)
            at = np.clip(np.round(points).astype(int), 0, np.array(height.shape)[::-1] - 1)
            across = np.column_stack([slope_x[at[:, 1], at[:, 0]], slope_y[at[:, 1], at[:, 0]]])
            size = np.hypot(across[:, 0], across[:, 1])
            keep = size > steep
            found.append(np.hstack([points[keep], across[keep] / size[keep, None]]))
    return np.vstack(found)


def _flat_backed(mesh: PlanarMesh, z: Array, size: tuple[int, int], layout: Layout) -> Surface:
    """Relief on top, walls, and a fan as back: plates are star-shaped around their centre."""
    count, rim = len(mesh.points), mesh.outline_count
    flat = np.column_stack([mesh.points[:, 0], -mesh.points[:, 1]])
    centre = mesh.points[:rim].mean(axis=0)
    positions = np.vstack(
        [
            np.column_stack([flat, z]),
            np.column_stack([flat[:rim], np.zeros(rim)]),
            [[centre[0], -centre[1], 0.0]],
        ]
    )
    tail, head = mesh.edges[:, 0], mesh.edges[:, 1]
    fan = np.column_stack([np.full(rim, count + rim), head + count, tail + count])
    outline = _chart_uv(np.vstack([mesh.points[:rim], centre]), size, layout, back=True)
    fan_uv = outline[np.column_stack([np.full(rim, rim), head, tail])]
    walls, wall_uv = side_walls(mesh, layout, bottom=np.arange(rim) + count)
    front_uv = _chart_uv(mesh.points, size, layout, back=False)[mesh.triangles]
    return Surface(
        positions, np.vstack([mesh.triangles, fan, walls]), np.concatenate([front_uv, fan_uv, wall_uv])
    )


def _free_relief(subject: Subject, options: Options) -> Model:
    """Bas-relief without a plate: the subject itself on a flat back."""
    outlines = find_outlines(
        subject, smoothing=options.smoothing, corner_degrees=48, simplify=options.simplify
    )
    volume = build_volume(subject, outlines)
    extent = max(subject.size)
    # Slender subjects (swords, keys) stay in proportion with their own width.
    thickness = min(0.035 * extent, 0.45 * volume.peak) * options.depth
    amplitude = min(0.1 * extent, 0.9 * volume.peak) * options.depth
    layout = plan_layout(options.texture_size, subject.size[0] / subject.size[1])
    amount = min(1.0, 0.35 + options.detail)

    def shaped(points: Array, distance: Array) -> Array:
        return (
            thickness + amplitude * (volume.sculpted_height(points, distance, amount) / volume.peak) ** 0.75
        )

    surfaces, first = [], None
    for budget in options.budgets:
        mesh = mesh_region(
            outlines,
            budget // 2,
            tolerance=0.2,
            rings=None,
            layers=lambda s: [(ridge_points(volume, s), 0.6 * s)],
        )
        first = first or mesh
        z = shaped(mesh.points, mesh.distance)
        surfaces.append(_two_sided(mesh, z, np.zeros(len(z)), subject.size, layout))
    assert first is not None
    points, distance = _grid_points(volume)
    height = shaped(points, distance).reshape(volume.signed.shape)
    material = bake(
        layout,
        Chart(subject.rgb, _occlusion(volume, height, subject.size)),
        Chart(np.full((8, 8, 3), _plate_colour(subject), dtype=np.uint8)),
        _strip_colours(first, subject),
        options.finish,
        detail=options.detail * subject.sharpness,
        crisp=subject.pixel_art,
    )
    return Model(surfaces, material, 50.0)
