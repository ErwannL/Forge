"""Surface of revolution: finds the symmetry axis, extracts the profile and wraps the image around it."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from ..base import ProviderError
from .atlas import back_view, finish_orm, make_material, normal_map, tint
from .contour import Array, Outline, marching_squares, sample_path, signed_area
from .shapes import Model, Options
from .subject import Floats, Subject
from .surface import Surface

#: Steepest tilt that is still corrected.
_MAX_TILT = 40


def _asymmetry(alpha: Floats, angle: float) -> float:
    """Share of the rotated silhouette that its own mirror image does not cover (0 = symmetric)."""
    turned = ndimage.rotate(alpha, angle, reshape=False, order=1)
    profile = turned.sum(axis=0)
    # The mirror axis is searched around the centre of mass through the autocorrelation peak.
    centre = float(np.sum(profile * np.arange(len(profile))) / max(profile.sum(), 1e-6))
    best = 1.0
    for shift in np.arange(-3, 3.5, 0.5):
        moved = ndimage.shift(turned, (0, (turned.shape[1] - 1) / 2 - centre - shift), order=1)
        difference = np.abs(moved - moved[:, ::-1]).sum() / max(2 * moved.sum(), 1e-6)
        best = min(best, float(difference))
    return best


def find_tilt(field: Floats) -> float:
    """Rotation (degrees) that makes the symmetry axis vertical. Prefers no rotation when it is close."""
    side = 72
    height, width = field.shape
    diagonal = int(np.ceil(np.hypot(height, width))) + 4
    canvas = np.zeros((diagonal, diagonal), dtype=np.float32)
    top, left = (diagonal - height) // 2, (diagonal - width) // 2
    canvas[top : top + height, left : left + width] = field
    small = np.asarray(Image.fromarray(canvas).resize((side, side), Image.Resampling.BOX), dtype=np.float32)
    upright = _asymmetry(small, 0.0)
    if upright < 0.03:
        return 0.0
    coarse = {float(a): _asymmetry(small, float(a)) for a in range(-_MAX_TILT, _MAX_TILT + 1, 4)}
    angle = min(coarse, key=lambda a: (coarse[a], abs(a)))
    fine = {float(a): _asymmetry(small, float(a)) for a in np.arange(angle - 3, angle + 3.5, 0.5)}
    angle = min(fine, key=lambda a: (fine[a], abs(a)))
    return angle if fine[angle] < 0.7 * upright and abs(angle) >= 1 else 0.0


def straighten(subject: Subject, angle: float) -> Image.Image:
    """The cut-out subject rotated upright, ready to be cropped again."""
    rgba = Image.fromarray(np.dstack([subject.rgb, (subject.alpha * 255).astype(np.uint8)]), "RGBA")
    height, width = subject.alpha.shape
    diagonal = int(np.ceil(np.hypot(height, width))) + 4
    # Spread the (bled) colours over the whole canvas so that resampling never mixes in black.
    pad = ((diagonal - height) // 2 + 1, (diagonal - width) // 2 + 1)
    rgb = np.pad(np.asarray(rgba)[..., :3], ((pad[0],) * 2, (pad[1],) * 2, (0, 0)), mode="edge")
    alpha = np.pad(np.asarray(rgba)[..., 3], ((pad[0],) * 2, (pad[1],) * 2))
    canvas = Image.fromarray(np.dstack([rgb, alpha]), "RGBA")
    return canvas.rotate(angle, resample=Image.Resampling.BICUBIC)


def _axis(field: Floats) -> float:
    """Column of the symmetry axis: the middle shared by most rows, so that a handle does not shift it."""
    inside = field > 0.5
    rows = np.nonzero(inside.any(axis=1))[0]
    left = np.argmax(inside[rows], axis=1).astype(np.float64)
    right = field.shape[1] - 1 - np.argmax(inside[rows][:, ::-1], axis=1).astype(np.float64)
    middle, weight = (left + right) / 2, right - left + 1
    votes = np.bincount(np.round(middle * 2).astype(int), weights=weight, minlength=2 * field.shape[1])
    peak = int(np.argmax(ndimage.gaussian_filter1d(votes, 5.0, mode="constant"))) / 2
    close = np.abs(middle - peak) <= 5
    return float(np.average(middle[close], weights=weight[close])) if close.any() else peak


def find_profile(subject: Subject, axis: float, smoothing: int) -> Array:
    """Outer profile as (radius, y) from the top of the axis to its bottom."""
    field = ndimage.gaussian_filter(subject.field, 0.8)
    height, width = field.shape
    reach = int(np.ceil(max(axis, width - 1 - axis))) + 2
    ys, offsets = np.mgrid[0:height, 0 : reach + 1].astype(np.float64)
    right = ndimage.map_coordinates(field, [ys, axis + offsets], order=1)
    left = ndimage.map_coordinates(field, [ys, axis - offsets], order=1)
    # A side part (handle, spout) exists on one side only: keep what both sides share.
    lopsided = np.abs((right > 0.5).sum(axis=1) - (left > 0.5).sum(axis=1)) / width
    trim = np.clip(lopsided / 0.012 - 1, 0, 1)[:, None]
    half = (left + right) / 2 * (1 - trim) + np.minimum(left, right) * trim
    half = np.maximum.accumulate(half[:, ::-1], axis=1)[:, ::-1]  # Solid towards the axis.
    symmetric = np.hstack([half[:, :0:-1], half])
    loops = [loop for loop in marching_squares(symmetric) if signed_area(loop) > 0]
    if not loops:
        raise ProviderError("invalid_input", "No profile was found around a vertical axis", retryable=False)
    source_pixel = max(1.0, 1 / subject.scale)
    outline = Outline(
        loops[0], smoothing=0.8 + 0.06 * smoothing + 0.5 * min(source_pixel - 1, 16), corner_degrees=40
    )
    fine = np.vstack([piece[:-1] for piece in outline.pieces]) - np.array([reach, 0.0])
    top = int(np.argmin(fine[:, 1] + 0.02 * np.abs(fine[:, 0])))
    fine = np.roll(fine, -top, axis=0)
    bottom = int(np.argmax(fine[:, 1] - 0.02 * np.abs(fine[:, 0])))
    # Outer loops run counter-clockwise on screen: the left side comes first after the top.
    side = np.vstack([fine[bottom:], fine[:1]])[::-1]
    side = side[side[:, 0] > 0.3]
    if len(side) < 4:
        raise ProviderError("invalid_input", "The subject is too thin to be turned", retryable=False)
    return np.vstack([[0.0, side[0, 1]], side, [0.0, side[-1, 1]]])


def _hollowed(profile: Array, wall: float) -> tuple[Array, int]:
    """Opens the top and adds an inner wall. Also returns how many points belong to the inside."""
    outer = profile[1:-1]
    top = float(outer[:, 1].min())
    # The widest point of the flat or domed top is the rim: what lies before it is the lid.
    lid = outer[:, 1] < top + 0.5 * wall
    outer = outer[int(np.argmax(np.where(lid, outer[:, 0], -1))) :]
    if outer[0, 0] < 2 * wall:
        raise ProviderError("invalid_input", "The opening is too narrow to be hollowed", retryable=False)
    floor = float(profile[-1, 1]) - 1.4 * wall
    ys = np.linspace(floor, float(outer[0, 1]), 160)
    side = outer[outer[:, 1] < profile[-1, 1] - 0.05 * wall]
    order = np.argsort(side[:, 1], kind="stable")
    radius = np.interp(ys, side[order, 1], side[order, 0])
    radius = ndimage.minimum_filter1d(radius, max(1, round(0.8 * wall / (ys[0] - ys[1]))), mode="nearest")
    radius = np.maximum(ndimage.gaussian_filter1d(radius, 2.0, mode="nearest") - wall, 0.3 * wall)
    # Round the junction between the floor and the wall.
    lift = np.clip((ys[0] - ys) / (2.2 * wall), 0, 1)
    radius *= 0.6 + 0.4 * np.sqrt(1 - (1 - lift) ** 2)
    lip = [(radius[-1] + outer[0, 0]) / 2, outer[0, 1] - 0.3 * wall]
    inside = np.vstack([[0.0, floor], np.column_stack([radius, ys])])
    return np.vstack([inside, [lip], outer, profile[-1:]]), len(inside)


def _revolve(profile: Array, segments: int, v: Array) -> Surface:
    """Profile from the top pole (radius 0) to the bottom pole. The seam is at the back."""
    rings = len(profile) - 2
    angle = np.arange(segments) / segments * 2 * np.pi - np.pi  # 0 faces the camera (+Z).
    radius, y = profile[1:-1, 0], profile[1:-1, 1]
    positions = np.vstack(
        [
            np.column_stack(
                [
                    np.outer(radius, np.sin(angle)).reshape(-1),
                    np.repeat(-y, segments),
                    np.outer(radius, np.cos(angle)).reshape(-1),
                ]
            ),
            [[0.0, -profile[0, 1], 0.0], [0.0, -profile[-1, 1], 0.0]],
        ]
    )
    top, bottom = rings * segments, rings * segments + 1
    column = np.arange(segments)
    right = (column + 1) % segments
    u0, u1 = column / segments, (column + 1) / segments
    triangles, uvs = [], []

    def add(ids: list[NDArray[np.int64]], coordinates: list[tuple[Array, float]]) -> None:
        triangles.append(np.column_stack(ids))
        uvs.append(np.stack([np.column_stack([u, np.full(segments, at)]) for u, at in coordinates], axis=1))

    middle = (u0 + u1) / 2
    pole = np.full(segments, top)
    add([pole, column, right], [(middle, v[0]), (u0, v[1]), (u1, v[1])])
    for ring in range(rings - 1):
        a, b = ring * segments + column, ring * segments + right
        c, d = a + segments, b + segments
        above, below = v[ring + 1], v[ring + 2]
        add([a, c, d], [(u0, above), (u0, below), (u1, below)])
        add([a, d, b], [(u0, above), (u1, below), (u1, above)])
    last = (rings - 1) * segments
    add(
        [np.full(segments, bottom), last + right, last + column],
        [(middle, v[-1]), (u1, v[-2]), (u0, v[-2])],
    )
    return Surface(positions, np.vstack(triangles), np.concatenate(uvs))


def _wrap_texture(
    subject: Subject, axis: float, profile: Array, v: Array, size: tuple[int, int], back: str, inner: float
) -> NDArray[np.uint8]:
    """Unrolls the image: the front half is its exact projection, the back a tidied mirror of it."""
    width, height = size
    rows = (np.arange(height) + 0.5) / height
    y = np.interp(rows, v, profile[:, 1])
    radius = np.interp(rows, v, profile[:, 0])
    turn = (np.arange(width) + 0.5) / width * 2 * np.pi - np.pi
    source_h, source_w = subject.rgb.shape[:2]
    to_source = np.array([source_w, source_h]) / np.array(subject.size)
    # Stay slightly inside the silhouette, where the image has a usable colour.
    x = axis + np.outer(radius, np.sin(turn) * 0.965)
    row = np.repeat(((y + 0.5) * to_source[1] - 0.5)[:, None], width, axis=1)
    coordinates = np.stack([row, (x + 0.5) * to_source[0] - 0.5])
    order: Literal[0, 1] = 0 if subject.pixel_art else 1

    def project(rgb: NDArray[np.uint8]) -> Floats:
        planes = [
            ndimage.map_coordinates(rgb[..., c].astype(np.float32), coordinates, order=order, mode="nearest")
            for c in range(3)
        ]
        return np.stack(planes, axis=-1).astype(np.float32)

    front = project(subject.rgb)
    # Beyond ~55 degrees the projection compresses a lot of surface into a few pixels: blend to a row tone.
    facing = np.cos(turn)
    weight = np.clip(facing / 0.5, 0, 1)[None, :, None]
    band = (facing > 0.3) & (facing < 0.92)
    tone = np.median(front[:, band], axis=1, keepdims=True)
    if not subject.pixel_art:
        tone = ndimage.gaussian_filter1d(tone, 1.5, axis=0)
    if back == "mirror":
        rest = front
    elif back == "plain":
        rest = np.broadcast_to(tone, front.shape)
    else:
        behind = project(back_view(subject, "simplified"))
        rest = 0.45 * behind + 0.55 * tone
    colour = front * weight + rest * (1 - weight)
    # Flat tops and bottoms are not visible in the image: give them the colour of their rim.
    slope = np.abs(np.gradient(y)) / np.maximum(np.hypot(np.gradient(y), np.gradient(radius)), 1e-9)
    level = np.clip((slope - 0.12) / 0.2, 0, 1)
    if (level < 1).any() and (level > 0.99).any():
        solid = np.nonzero(level > 0.99)[0]
        cost = np.abs(np.arange(height)[:, None] - solid[None]).astype(np.float64)
        # A ledge belongs to the wider part next to it (the collar, not the cork standing on it).
        cost[radius[solid][None] < 0.98 * radius[:, None]] += height
        nearest = solid[cost.argmin(axis=1)]
        flat = tone[nearest]
        colour = colour * level[:, None, None] + flat * (1 - level[:, None, None])
    if inner > 0:  # Inside of a hollow vessel: darker towards the bottom.
        within = rows < inner
        depth = np.clip(1 - rows[within] / inner, 0, 1)
        colour[within] = tone[np.argmax(~within)] * (0.72 - 0.42 * depth)[:, None, None]
    return np.asarray(np.clip(colour, 0, 255), dtype=np.uint8)


def lathe(subject: Subject, options: Options) -> Model:
    axis = _axis(subject.field)
    profile = find_profile(subject, axis, options.smoothing)
    inside = 0
    if options.hollow:
        profile, inside = _hollowed(profile, max(3.0, 0.035 * max(subject.size)))
    steps = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))])
    v_fine = steps / steps[-1]
    inner = float(v_fine[inside]) if inside else 0.0
    girth = 2 * np.pi * float(profile[:, 0].mean())
    surfaces = []
    for budget in options.budgets:
        segments = int(np.clip(np.sqrt(budget / 2 * girth / steps[-1]) * 1.25, 12, 160)) // 4 * 4
        rings = max(6, budget // (2 * segments))
        sampled = _sample_profile(profile, rings)
        at = np.interp(_arc_position(sampled, profile, steps), steps, v_fine)
        squashed = _revolve(sampled, segments, at)
        squashed.positions[:, 2] *= options.depth
        surfaces.append(squashed)
    texture = options.texture_size
    colour = _wrap_texture(subject, axis, profile, v_fine, (2 * texture, texture), options.back, inner)
    colour = tint(colour, options.finish)
    bumpy = options.detail > 0 and not subject.pixel_art
    normals = normal_map(colour, options.detail * subject.sharpness * options.finish.bump) if bumpy else None
    material = make_material(colour, normals, finish_orm(colour, options.finish), crisp=subject.pixel_art)
    return Model(surfaces, material, 38.0)


def _sample_profile(profile: Array, rings: int) -> Array:
    """Curvature-aware resampling that keeps the poles and the sharp corners of the profile."""
    body = profile[1:-1]
    steps = np.linalg.norm(np.diff(body, axis=0), axis=1)
    length = float(steps.sum())
    direction = np.diff(body, axis=0) / np.maximum(steps, 1e-9)[:, None]
    turn = np.degrees(np.arccos(np.clip(np.sum(direction[1:] * direction[:-1], axis=1), -1, 1)))
    corners = [0, *(np.nonzero(turn > 25)[0] + 1).tolist(), len(body) - 1]
    spacing = length / rings * 1.6
    tolerance = 0.12 * (120 / max(rings, 12)) ** 2 * 0.5
    parts = [profile[:1], body[:1]]
    for a, b in zip(corners[:-1], corners[1:], strict=True):
        if b > a:
            parts.append(sample_path(body[a : b + 1], spacing, tolerance)[1:])
    parts.append(profile[-1:])
    result = np.vstack(parts)
    distinct = np.concatenate([[True], np.linalg.norm(np.diff(result, axis=0), axis=1) > 1e-6])
    result = result[distinct]
    return np.asarray(result)


def _arc_position(points: Array, profile: Array, steps: Array) -> Array:
    """Arc length of resampled points, matched in order along the original profile."""
    result = np.zeros(len(points))
    start = 0
    for i, point in enumerate(points):
        window = profile[start:]
        nearest = start + int(np.argmin(np.sum((window - point) ** 2, axis=1)))
        result[i] = steps[nearest]
        start = nearest
    result[-1] = steps[-1]
    return result
