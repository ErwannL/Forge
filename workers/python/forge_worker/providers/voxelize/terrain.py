"""Optional voxel ground tile or display plinth placed under the model."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .depth import Volume

I = NDArray[np.int64]  # noqa: E741
B = NDArray[np.bool_]
RGB = tuple[int, int, int]

BASES = ("none", "grass", "sand", "snow", "stone", "plinth")
#: Part number of the base voxels, next to the body parts of `anatomy`.
BASE_PART = 9

#: Surface shades (common to rare), then soil shades.
_GROUND: dict[str, tuple[tuple[RGB, ...], tuple[RGB, ...]]] = {
    "grass": (((134, 201, 82), (122, 190, 74), (150, 213, 92)), ((146, 101, 66), (128, 86, 56))),
    "sand": (((240, 212, 144), (232, 200, 128), (247, 224, 164)), ((214, 171, 104), (197, 152, 90))),
    "snow": (((244, 249, 255), (228, 239, 252), (255, 255, 255)), ((150, 178, 210), (132, 160, 196))),
    "stone": (((168, 174, 184), (154, 160, 171), (181, 187, 196)), ((112, 117, 128), (99, 104, 115))),
    "plinth": (((236, 230, 220),), ((66, 62, 74), (188, 150, 88))),
}
_FLOWERS: tuple[RGB, ...] = ((255, 112, 132), (255, 214, 84), (250, 250, 255), (178, 132, 245))


class _Paint:
    """Palette under construction."""

    def __init__(self, palette: NDArray[np.uint8]) -> None:
        self.colors = [tuple(int(v) for v in row) for row in palette]

    def __call__(self, rgb: RGB) -> int:
        """Voxel value (index + 1) of a color, added to the palette when new."""
        if rgb not in self.colors:
            self.colors.append(rgb)
        return self.colors.index(rgb) + 1


def add_base(volume: Volume, kind: str, rng: np.random.Generator) -> Volume:
    if kind == "none":
        return volume
    width, height, depth = volume.color.shape
    margin = max(2, round(0.16 * max(width, depth)))
    size_x = width + 2 * margin
    size_z = max(depth + 2 * margin, round(size_x * 0.72))
    size_z += (size_z - depth) % 2
    unit = max(1, round(max(size_x, size_z) / 26))
    paint = _Paint(volume.palette)
    if kind == "plinth":
        base = _plinth(size_x, size_z, unit, paint)
    else:
        base = _ground(size_x, size_z, unit, kind, rng, paint)
    oz = (size_z - depth) // 2
    level = base.shape[1]
    color = np.zeros((size_x, level + height, size_z), dtype=np.int64)
    part = np.zeros_like(color)
    color[:, :level] = base
    here = (slice(margin, margin + width), slice(level, None), slice(oz, oz + depth))
    color[here] = volume.color
    if kind != "plinth":
        footprint = np.zeros((size_x, size_z), dtype=bool)
        footprint[here[0], here[2]] = volume.color.any(axis=1)
        _decorate(color, level, footprint, kind, unit, rng, paint)
    part[color > 0] = BASE_PART
    solid = volume.color > 0
    part[here][solid] = volume.part[solid]
    return Volume(color, part, np.array(paint.colors, dtype=np.uint8))


def _rounded_plate(size_x: int, size_z: int, radius: float) -> B:
    x = np.abs(np.arange(size_x) - (size_x - 1) / 2) - (size_x / 2 - radius)
    z = np.abs(np.arange(size_z) - (size_z - 1) / 2) - (size_z / 2 - radius)
    gap = np.hypot(np.maximum(x, 0)[:, None], np.maximum(z, 0)[None])
    return np.asarray(gap <= radius)


def _plinth(size_x: int, size_z: int, unit: int, paint: _Paint) -> I:
    (top,), (dark, gold) = _GROUND["plinth"]
    levels = [(0, dark, 2 * unit), (unit, gold, 1), (unit, dark, unit), (unit, top, 1)]
    layers = []
    for inset, rgb, count in levels:
        plate = np.zeros((size_x, size_z), dtype=np.int64)
        inner = _rounded_plate(size_x - 2 * inset, size_z - 2 * inset, 2.2 * unit)
        plate[inset : size_x - inset, inset : size_z - inset][inner] = paint(rgb)
        layers += [plate] * count
    return np.stack(layers, axis=1)


def _patches(shape: tuple[int, int], rng: np.random.Generator, size: float) -> NDArray[np.float64]:
    """Smooth random field ranked to [0, 1]."""
    field = ndimage.gaussian_filter(rng.random(shape), size, mode="wrap")
    return np.asarray(field.ravel().argsort().argsort().reshape(shape) / field.size)


def _ground(size_x: int, size_z: int, unit: int, kind: str, rng: np.random.Generator, paint: _Paint) -> I:
    top, soil = _GROUND[kind]
    plate = _rounded_plate(size_x, size_z, max(1.5, 1.5 * unit))
    shape = (size_x, size_z)
    patch = _patches(shape, rng, 1.1 * unit)
    surface = np.where(patch < 0.68, paint(top[0]), np.where(patch < 0.9, paint(top[1]), paint(top[2])))
    if kind == "stone":
        surface = _paving(shape, unit, rng, [paint(c) for c in top], paint(soil[0]))
    layers = []
    depth = 2 * unit + 1
    for _ in range(depth):
        grain = _patches(shape, rng, 0.7 * unit)
        layers.append(np.where(grain < 0.72, paint(soil[0]), paint(soil[1])))
    # The surface material drips irregularly over the soil on the sides.
    drip = _patches(shape, rng, 0.8 * unit) < 0.45
    layers[-1] = np.where(drip, paint(top[1]), layers[-1])
    layers += [np.full(shape, paint(top[1]))] * (unit - 1) + [surface]
    base = np.stack(layers, axis=1)
    return np.where(plate[:, None, :], base, 0)


def _paving(shape: tuple[int, int], unit: int, rng: np.random.Generator, shades: list[int], joint: int) -> I:
    slab = 5 * unit
    rows = np.arange(shape[1]) // slab
    shift = np.where(rows % 2 == 0, 0, slab // 2)
    x = np.arange(shape[0])[:, None] + shift[None]
    z = np.arange(shape[1])[None]
    tone = np.array(shades)[rng.integers(0, len(shades), (shape[0] // slab + 3, shape[1] // slab + 2))]
    slabs = tone[x // slab, z // slab]
    return np.asarray(np.where((x % slab == 0) | (z % slab == 0), joint, slabs))


def _decorate(
    color: I, level: int, footprint: B, kind: str, unit: int, rng: np.random.Generator, paint: _Paint
) -> None:
    """A few low props, kept clear of the subject and of the tile corners."""
    size_x, _, size_z = color.shape
    free = ~ndimage.binary_dilation(footprint, iterations=1 + unit)
    free &= ndimage.binary_erosion(color[:, level - 1] > 0, iterations=1)
    room = color.shape[1] - level
    if room < 3 * unit + 1:
        return
    count = round(size_x * size_z / (34 * unit * unit)) if kind == "grass" else 4
    for _ in range(count):
        spots = np.argwhere(free)
        if not len(spots):
            return
        x, z = (int(v) for v in spots[rng.integers(len(spots))])
        box = (slice(x, x + unit), slice(level, level + unit), slice(z, z + unit))
        roll = rng.random()
        if kind == "grass" and roll < 0.3:
            color[box] = paint((104, 172, 66))
            bloom = (box[0], slice(level + unit, level + 2 * unit), box[2])
            color[bloom] = paint(_FLOWERS[int(rng.integers(len(_FLOWERS)))])
        elif kind == "grass" and roll < 0.85:
            blade = slice(level, level + unit * int(rng.integers(1, 3)))
            color[box[0], blade, box[2]] = paint((108, 178, 68))
        else:
            wide = slice(x, min(size_x, x + 2 * unit))
            rock = {"snow": (214, 228, 246), "sand": (206, 174, 122)}.get(kind, (176, 180, 188))
            target = color[wide, box[1], box[2]]
            allowed = free[wide, box[2]][:, None, :]
            target[np.broadcast_to(allowed, target.shape)] = paint(rock)
        free[max(0, x - 2 * unit) : x + 3 * unit, max(0, z - 2 * unit) : z + 3 * unit] = False
