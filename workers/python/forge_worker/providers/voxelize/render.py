"""Software renderer for the preview: orthographic three-quarter view, soft shadows, sky occlusion.

Light is gathered by marching rays through the voxel grid from a small lattice of points on every visible
face, then interpolated per pixel: smooth penumbrae without any sampling noise.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw
from scipy import ndimage

from ..cutout import oklab_to_srgb, srgb_to_oklab
from .color import linear_to_srgb, srgb_to_linear
from .mesh import DIRECTIONS

F = NDArray[np.float64]
I = NDArray[np.int64]  # noqa: E741
B = NDArray[np.bool_]

_YAW, _PITCH = np.radians(33.0), np.radians(27.0)
#: Direction towards the sun: high, on the left of the camera, so the front face stays bright.
_SUN = np.array([-0.42, 0.98, 0.72]) / np.linalg.norm([-0.42, 0.98, 0.72])
_SUN_COLOR = np.array([1.06, 0.99, 0.90]) * 0.98
_SKY_COLOR = np.array([0.92, 0.98, 1.10]) * 0.66
_BOUNCE = 0.62


@dataclass
class _Camera:
    right: F
    up: F
    eye: F
    scale: float
    cx: float
    cy: float

    def project(self, points: F) -> F:
        return np.stack(
            [self.cx + (points @ self.right) * self.scale, self.cy - (points @ self.up) * self.scale], -1
        )

    def on_plane(self, px: F, py: F, axis: int, level: F | float) -> F:
        """World points under the pixels, on the plane `coordinate[axis] == level`."""
        flat = ((px - self.cx) / self.scale)[..., None] * self.right
        flat = flat + ((self.cy - py) / self.scale)[..., None] * self.up
        t = (level - flat[..., axis]) / self.eye[axis]
        return np.asarray(flat + t[..., None] * self.eye)


def _camera(shape: tuple[int, ...], solid: B, size: int) -> _Camera:
    sy, cy, sp, cp = np.sin(_YAW), np.cos(_YAW), np.sin(_PITCH), np.cos(_PITCH)
    eye = np.array([sy * cp, sp, cy * cp])
    right = np.array([cy, 0.0, -sy])
    up = np.cross(eye, right)
    camera = _Camera(right, up, eye, 1.0, 0.0, 0.0)
    filled = np.argwhere(solid)
    corners = np.concatenate([filled + np.array(c) for c in np.ndindex(2, 2, 2)]).astype(np.float64)
    flat = camera.project(corners)
    low, high = flat.min(0), flat.max(0)
    camera.scale = size * 0.76 / float(max(high - low))
    middle = (low + high) / 2 * camera.scale
    camera.cx, camera.cy = size * 0.5 - middle[0], size * 0.485 - middle[1]
    return camera


def _fibonacci(count: int) -> F:
    """Cosine-weighted directions around +Z."""
    i = np.arange(count) + 0.5
    radius, angle = np.sqrt(i / count), i * np.pi * (3 - np.sqrt(5))
    return np.stack([radius * np.cos(angle), radius * np.sin(angle), np.sqrt(1 - radius**2)], 1)


def _frame(normal: F) -> F:
    helper = np.array([0.0, 1.0, 0.0]) if abs(normal[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    a = np.cross(helper, normal)
    a /= np.linalg.norm(a)
    return np.stack([a, np.cross(normal, a), normal])


class _Tracer:
    def __init__(self, solid: B, check: Callable[[], None]) -> None:
        self.flat = np.pad(solid, 1).ravel()
        self.shape = np.array(solid.shape) + 2
        self.check = check

    def free(self, points: F, direction: F, reach: float, step: float) -> B:
        """True for the points from which a ray travels `reach` without meeting a voxel."""
        self.check()
        out = np.ones(len(points), dtype=bool)
        # Stretch of the ray inside the grid, so that marching never needs a bounds test.
        safe = np.where(np.abs(direction) < 1e-9, 1e-9, direction)
        start = points + 1
        crossings = np.stack([(0.001 - start) / safe, (self.shape - 0.001 - start) / safe])
        enter = np.maximum(crossings.min(0).max(1), 0.0) + step * 0.5
        steps = np.floor((np.minimum(crossings.max(0).min(1), reach) - enter) / step).astype(np.int64) + 1
        alive = np.flatnonzero(steps > 0)
        # Longest rays first: those still running are always a leading slice.
        alive = alive[np.argsort(-steps[alive], kind="stable")]
        steps = steps[alive]
        first = start[alive] + enter[alive, None] * direction
        x, y, z = (first[:, i].astype(np.float32) for i in range(3))
        dx, dy, dz = (np.float32(v * step) for v in direction)
        stride_x, stride_y = int(self.shape[1] * self.shape[2]), int(self.shape[2])
        for number in range(int(steps[0]) if len(steps) else 0):
            count = int(np.searchsorted(-steps, -number, side="left"))
            if count == 0:
                break
            if number % 4 == 0 and number:
                # Forget the rays that already hit something.
                keep = np.flatnonzero(out[alive[:count]])
                alive, steps, x, y, z = alive[keep], steps[keep], x[keep], y[keep], z[keep]
                count = len(keep)
            x, y, z = x[:count], y[:count], z[:count]
            cell = x.astype(np.int32) * stride_x + y.astype(np.int32) * stride_y + z.astype(np.int32)
            out[alive[:count][self.flat[cell]]] = False
            x, y, z = x + dx, y + dy, z + dz
        return out

    def light(self, points: F, normal: F, quality: int) -> tuple[F, F]:
        """Sun visibility and sky irradiance (both 0..1) at the points."""
        reach = float(np.linalg.norm(self.shape))
        sun = np.zeros(len(points))
        spread = _fibonacci(quality) * np.array([0.10, 0.10, 1.0])
        for direction in spread @ _frame(_SUN):
            if direction @ normal > 0:
                sun += self.free(points, direction / np.linalg.norm(direction), reach, 0.6)
        sky = np.zeros(len(points))
        total = 0.0
        rays = _fibonacci(quality * 2) @ _frame(normal)
        far = min(reach, max(10.0, 0.45 * reach))
        for direction in rays:
            weight = 1.0 if direction[1] > 0 else _BOUNCE
            sky += weight * self.free(points, direction, far, 0.8)
            total += 1.0
        return sun / quality, sky / total


def _backdrop(palette: NDArray[np.uint8], used: I) -> F:
    """Pastel backdrop, in linear light, using the hue opposite to the dominant color of the model."""
    counts = np.bincount(used, minlength=len(palette))
    lab = srgb_to_oklab(palette)
    mean = (lab[:, 1:] * counts[:, None]).sum(0) / counts.sum()
    strength = float(np.hypot(*mean))
    direction = -mean / strength if strength > 0.015 else np.array([-0.3, -0.95])
    pastel = np.array([[0.90, *(direction * 0.032)]])
    return np.asarray(srgb_to_linear(oklab_to_srgb(pastel)[0] / 255.0))


def render_preview(
    color: I, palette: NDArray[np.uint8], bevel: float, check: Callable[[], None], size: int = 1024
) -> Image.Image:
    solid = color > 0
    side = size * 2
    camera = _camera(color.shape, solid, side)
    tracer = _Tracer(solid, check)
    detail = max(color.shape)
    lattice = 4 if detail <= 40 else 3 if detail <= 72 else 2
    quality = 20 if detail <= 72 else 14

    faces, axes, shades = [], [], []
    for f in (0, 2, 4):  # Only +X, +Y and +Z face the camera.
        normal, u, v = DIRECTIONS[f]
        neighbor = np.zeros_like(solid)
        shifted = [slice(None)] * 3
        kept = [slice(None)] * 3
        axis = int(np.abs(normal).argmax())
        shifted[axis], kept[axis] = slice(1, None), slice(None, -1)
        neighbor[tuple(kept)] = solid[tuple(shifted)]
        voxels = np.argwhere(solid & ~neighbor)
        t = 0.5 + (np.linspace(0, 1, lattice) - 0.5) * 0.94
        grid_v, grid_u = np.meshgrid(t, t, indexing="ij")
        spots = (
            (voxels + normal)[:, None].astype(np.float64)
            + grid_u.reshape(-1, 1) * u
            + grid_v.reshape(-1, 1) * v
            + normal * 0.02
        )
        sun, sky = tracer.light(spots.reshape(-1, 3), normal.astype(np.float64), quality)
        shades.append(np.stack([sun, sky], 1).reshape(len(voxels), lattice, lattice, 2))
        faces.append(voxels)
        axes.append(np.full(len(voxels), f))
    voxels, facing = np.concatenate(faces), np.concatenate(axes)
    light = np.concatenate(shades).astype(np.float32)
    check()

    ids = _rasterize(camera, voxels, facing, side)
    check()
    backdrop = _backdrop(palette, color[solid] - 1)
    image = _shade_ground(camera, tracer, solid, side, backdrop)
    linear = srgb_to_linear(palette / 255.0)
    for f in (0, 2, 4):
        py, px = np.nonzero((ids > 0) & np.isin(ids - 1, np.flatnonzero(facing == f)))
        if len(py):
            face = ids[py, px] - 1
            image[py, px] = _shade_face(camera, f, voxels[face], light, face, px, py, color, linear, bevel)
    check()
    rgb = linear_to_srgb(_tone(image))
    pixels = Image.fromarray((rgb * 255 + 0.5).astype(np.uint8))
    return pixels.resize((size, size), Image.Resampling.LANCZOS)


def _tone(linear: NDArray[np.float32]) -> F:
    """Leaves mid-tones untouched and rolls highlights off instead of clipping them."""
    x = linear.astype(np.float64)
    knee = 0.72
    over = np.maximum(x - knee, 0)
    return np.where(x > knee, knee + (1 - knee) * (1 - np.exp(-over / (1 - knee))), x)


def _rasterize(camera: _Camera, voxels: I, facing: I, side: int) -> I:
    """Face number + 1 of every pixel. Sorting cubes along the view is exact on a grid."""
    canvas = Image.new("I", (side, side), 0)
    draw = ImageDraw.Draw(canvas)
    order = np.argsort(voxels @ camera.eye, kind="stable")
    corners = np.empty((len(voxels), 4, 3))
    for f in (0, 2, 4):
        normal, u, v = DIRECTIONS[f]
        chosen = facing == f
        origin = voxels[chosen] + normal
        corners[chosen] = np.stack([origin, origin + u, origin + u + v, origin + v], 1)
    flat = camera.project(corners).reshape(len(voxels), 8)
    for number in order:
        draw.polygon(flat[number].tolist(), fill=int(number) + 1)
    return np.asarray(canvas).astype(np.int64)


def _bilinear(table: NDArray[np.float32], face: I, s: F, t: F) -> F:
    last = table.shape[1] - 1
    x, y = np.clip(s, 0, 1) * last, np.clip(t, 0, 1) * last
    x0, y0 = np.minimum(x.astype(np.int64), last - 1), np.minimum(y.astype(np.int64), last - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    low = table[face, y0, x0] * (1 - fx) + table[face, y0, x0 + 1] * fx
    high = table[face, y0 + 1, x0] * (1 - fx) + table[face, y0 + 1, x0 + 1] * fx
    return np.asarray(low * (1 - fy) + high * fy)


def _shade_face(
    camera: _Camera,
    f: int,
    voxel: I,
    light: NDArray[np.float32],
    face: I,
    px: I,
    py: I,
    color: I,
    linear: F,
    bevel: float,
) -> F:
    normal, u, v = DIRECTIONS[f]
    axis = int(normal.argmax())
    plane = (voxel[:, axis] + 1).astype(np.float64)
    point = camera.on_plane(px.astype(np.float64) + 0.5, py.astype(np.float64) + 0.5, axis, plane)
    s, t = (point - voxel) @ u, (point - voxel) @ v
    found = _bilinear(light, face, s, t)
    albedo = linear[color[voxel[:, 0], voxel[:, 1], voxel[:, 2]] - 1]
    facing = np.full(len(px), float(normal @ _SUN))
    open_sky = found[:, 1]
    if bevel > 0:
        # Same fillet as the beveled mesh: the normal leans outwards near the edges of each cube.
        lean_u = np.clip((s - 1 + bevel) / bevel, 0, 1) - np.clip((bevel - s) / bevel, 0, 1)
        lean_v = np.clip((t - 1 + bevel) / bevel, 0, 1) - np.clip((bevel - t) / bevel, 0, 1)
        bent = normal + 0.8 * (lean_u[:, None] * u + lean_v[:, None] * v)
        bent /= np.linalg.norm(bent, axis=1, keepdims=True)
        facing = np.maximum(bent @ _SUN, 0)
        open_sky = open_sky * (1 - 0.16 * np.maximum(np.abs(lean_u), np.abs(lean_v)))
    sun = facing * found[:, 0]
    return np.asarray(albedo * (_SUN_COLOR * sun[:, None] + _SKY_COLOR * open_sky[:, None]))


def _shade_ground(camera: _Camera, tracer: _Tracer, solid: B, side: int, backdrop: F) -> NDArray[np.float32]:
    """Seamless studio floor receiving the shadow of the model."""
    margin = max(solid.shape)
    low = np.array([-margin, -margin], dtype=np.float64)
    count = 150
    span = np.array([solid.shape[0], solid.shape[2]]) + 2 * margin
    xs, zs = (low[i] + np.linspace(0, span[i], count) for i in (0, 1))
    grid = np.stack(np.meshgrid(xs, zs, indexing="ij"), -1).reshape(-1, 2)
    points = np.stack([grid[:, 0], np.full(len(grid), 0.02), grid[:, 1]], 1)
    sun, sky = tracer.light(points, np.array([0.0, 1.0, 0.0]), 32)
    level = 0.50 * sun + 0.50 * sky**1.3
    table = ndimage.gaussian_filter(level.reshape(count, count), 0.7)

    axis = np.arange(0, side, 2) + 1.0
    px, py = np.meshgrid(axis, axis)
    ground = camera.on_plane(px, py, 1, 0.0)
    where = [(ground[..., k] - low[i]) / span[i] * (count - 1) for i, k in ((0, 0), (1, 2))]
    lit = ndimage.map_coordinates(table, where, order=1, mode="constant", cval=1.0)
    # Gentle vignette, brighter behind the subject.
    away = np.hypot((px / side - 0.5) * 1.1, py / side - 0.42)
    glow = 1.06 - 0.42 * away**1.7
    tint = 1 - (1 - lit)[..., None] * np.array([0.80, 0.77, 0.68])
    small = (backdrop * glow[..., None] * tint).astype(np.float32)
    return np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)
