"""Turns the input image into a clean subject: colour, coverage field, outlines and relief maps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from ..base import ProviderError
from ..cutout import has_transparency, remove_background
from .contour import Array, Outline, crossing_outlines, marching_squares, signed_area

Floats = NDArray[np.float32]

#: Long side of the working pixel grid; every 2D coordinate of the package is expressed in it.
WORK_SIDE = 640
#: Images are never processed above this size.
_SOURCE_SIDE = 2048
#: Up to this size an image is treated as pixel art: texels stay crisp.
_PIXEL_ART_SIDE = 128
_MARGIN = 6
#: Lightness under which a pixel may belong to a drawn outline.
_DARK = 0.42


@dataclass
class Subject:
    """The cropped subject. `field` is its coverage on the working grid (0..1, 0.5 = the outline)."""

    rgb: NDArray[np.uint8]
    alpha: Floats
    field: Floats
    pixel_art: bool
    #: Source pixels per working pixel.
    scale: float

    @property
    def sharpness(self) -> float:
        """Below 1 for enlarged images, whose blur and compression marks must not become relief."""
        return float(np.clip(self.scale, 0.25, 1.0))

    @property
    def size(self) -> tuple[int, int]:
        """Working grid (width, height)."""
        return self.field.shape[1], self.field.shape[0]


def _empty() -> ProviderError:
    return ProviderError("invalid_input", "No visible subject was found in the image", retryable=False)


def load_subject(
    image: Image.Image,
    *,
    cut_out: bool,
    tolerance: int,
    erase_outline: bool = False,
    keep_everything: bool = False,
) -> Subject:
    """Crops the image to its subject. `keep_everything` uses the whole frame as the subject.

    `erase_outline` replaces the dark line drawn around cartoon subjects by the colours it encloses: on a
    volume that line would otherwise be stretched over the sides.
    """
    if max(image.size) > _SOURCE_SIDE:
        image = image.copy()
        image.thumbnail((_SOURCE_SIDE, _SOURCE_SIDE), Image.Resampling.LANCZOS)
    pixel_art = max(image.size) <= _PIXEL_ART_SIDE
    if keep_everything:
        backdrop = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(backdrop, image)
    elif cut_out and not has_transparency(image):
        image = remove_background(image, tolerance=tolerance)
    pixels = np.asarray(image, dtype=np.uint8)
    alpha = np.asarray(pixels[..., 3] / 255, np.float32)
    solid = _drop_specks(alpha >= 0.5)
    if not solid.any():
        raise _empty()
    alpha = np.where(ndimage.binary_dilation(solid, iterations=2), alpha, 0).astype(np.float32, copy=False)
    ys, xs = np.nonzero(solid)
    top, bottom, left, right = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    scale = float(max(bottom - top, right - left)) / (WORK_SIDE - 2 * _MARGIN)
    margin = int(np.ceil(_MARGIN * scale))
    box = (left - margin, top - margin, right + margin, bottom + margin)
    line = drawn_outline(pixels[..., :3], alpha, pixel_art=pixel_art) if erase_outline else None
    clearance = 0.0 if pixel_art else max(1.0, 1.2 * scale)
    rgb = _bleed(pixels[..., :3], alpha, clearance=clearance, excluded=line)
    rgb_crop = _crop(rgb, box, mode="edge")
    alpha_crop = _crop(alpha, box, mode="constant")
    width = max(3, round((box[2] - box[0]) / scale))
    height = max(3, round((box[3] - box[1]) / scale))
    return Subject(rgb_crop, alpha_crop, _resample(alpha_crop, (width, height)), pixel_art, scale)


def _drop_specks(solid: NDArray[np.bool_]) -> NDArray[np.bool_]:
    label, count = ndimage.label(solid)
    if count < 2:
        return solid
    sizes = np.bincount(label.reshape(-1))[1:]
    return np.asarray(np.concatenate([[False], sizes >= max(4, 0.004 * sizes.max())])[label])


def _crop(array: NDArray[Any], box: tuple[int, int, int, int], *, mode: Any) -> NDArray[Any]:
    left, top, right, bottom = box
    height, width = array.shape[:2]
    pad = max(0, -left, -top, right - width, bottom - height)
    if pad:
        array = np.pad(array, [(pad, pad), (pad, pad)] + [(0, 0)] * (array.ndim - 2), mode=mode)
    return array[top + pad : bottom + pad, left + pad : right + pad]


def _resample(channel: NDArray[Any], size: tuple[int, int]) -> Floats:
    """Area average when shrinking, smooth interpolation when enlarging."""
    picture = Image.fromarray(channel.astype(np.float32))
    filtering = Image.Resampling.BICUBIC if size[0] > picture.width else Image.Resampling.HAMMING
    return np.clip(np.asarray(picture.resize(size, filtering), dtype=np.float32), 0, 1)


def drawn_outline(rgb: NDArray[np.uint8], alpha: Floats, *, pixel_art: bool) -> NDArray[np.bool_] | None:
    """Pixels of a dark line following most of the silhouette, or None when there is no such line."""
    solid = alpha > 0.5
    depth = ndimage.distance_transform_edt(np.pad(solid, 1))[1:-1, 1:-1]
    ys, xs = np.nonzero(solid)
    extent = max(int(np.ptp(ys)), int(np.ptp(xs))) + 1
    limit = max(0.03 * extent, 1.6 if pixel_art else 3.0)
    dark = solid & (luminance(rgb) < _DARK)
    if not (rim_dark := dark & (depth <= limit / 2)).any():
        return None
    # Dark clothes or hair next to the line are not part of it.
    dark &= _colour_distance(rgb, np.median(rgb[rim_dark], axis=0)) < 40
    seeds = dark & (depth <= max(0.35 * limit, 1.0))
    line = ndimage.binary_propagation(seeds, mask=dark & (depth <= limit))
    lit = solid & ~dark
    if not lit.any() or not line.any():
        return None
    away = ndimage.distance_transform_edt(~lit)
    thin = line & (away <= 1.2 * limit)
    at = 1.0 if pixel_art else min(2.0, 0.5 * limit)
    rim = solid & (depth >= at) & (depth < at + 1)
    if not rim.any() or float(thin[rim].mean()) < 0.5:
        return None
    if not pixel_art:
        thin = ndimage.binary_dilation(thin, iterations=max(1, round(extent / 500))) & solid
    return np.asarray(thin)


def _colour_distance(rgb: NDArray[np.uint8], colour: NDArray[Any]) -> Floats:
    """Largest channel difference with one colour."""
    return np.asarray(np.abs(rgb.astype(np.float32) - colour).max(axis=-1), np.float32)


def _bleed(
    rgb: NDArray[np.uint8],
    alpha: Floats,
    *,
    clearance: float,
    excluded: NDArray[np.bool_] | None = None,
) -> NDArray[np.uint8]:
    """Extends safe interior colours outwards, over the edge pixels mixed with the old background."""
    depth = ndimage.distance_transform_edt(np.pad(alpha > 0.96, 1))[1:-1, 1:-1]
    # Thin parts have no safe interior: fall back to their most opaque pixels.
    safe = depth > clearance
    if clearance:
        ridge = (depth > 0) & (depth >= ndimage.maximum_filter(depth, 3))
        safe |= ridge
    if excluded is not None and (safe & ~excluded).any():
        safe &= ~excluded
    if not safe.any():
        safe = alpha >= alpha.max() - 1e-6
    away, (rows, columns) = ndimage.distance_transform_edt(~safe, return_indices=True)
    lit = safe
    if excluded is not None:
        # Inner lines that end at the erased one must not spread along the sides either.
        ink = _colour_distance(rgb, np.median(rgb[excluded], axis=0)) < 18
        lit = safe & ~(ndimage.binary_dilation(ink) if clearance else ink)
    if excluded is not None and lit.any():
        away_lit, (rows_lit, columns_lit) = ndimage.distance_transform_edt(~lit, return_indices=True)
        prefer = ~safe & (away_lit < away + 0.05 * max(alpha.shape))
        rows, columns = np.where(prefer, rows_lit, rows), np.where(prefer, columns_lit, columns)
    filled = rgb[rows, columns]
    if clearance:  # Nearest colours leave streaks: soften them progressively.
        reach = max(2.0, 0.008 * max(alpha.shape))
        soft = np.stack(
            [ndimage.gaussian_filter(filled[..., c].astype(np.float32), reach) for c in range(3)], axis=-1
        )
        mix = np.clip((away.astype(np.float32) - 1) / reach, 0, 1)[..., None]
        filled = np.clip(filled * (1 - mix) + soft * mix + 0.5, 0, 255).astype(np.uint8)
    return np.asarray(filled)


def find_outlines(
    subject: Subject, *, smoothing: int, corner_degrees: float, simplify: int = 0
) -> list[Outline]:
    """Smooth outlines of the subject on the working grid, holes included.

    `simplify` (0 to 2) melts the details away, for silhouettes too intricate to be meshed.
    """
    # Enlarged images have wide blurry staircase edges: smooth at the scale of a source pixel.
    enlarge = max(1.0, 1 / subject.scale)
    blur = 0.7 + 0.45 * (enlarge - 1)
    amount = smoothing / 100
    field = ndimage.gaussian_filter(subject.field, min(blur, 10.0) + 5 * simplify)
    loops = marching_squares(field)
    if not loops:
        loops = marching_squares(subject.field)
    outer = [loop for loop in loops if signed_area(loop) > 0]
    if not outer:
        raise _empty()
    smallest = max(24.0, (0.002 + 0.01 * simplify) * signed_area(outer[0]))
    kept = [loop for loop in loops if abs(signed_area(loop)) >= smallest] or outer[:1]
    sigma = 0.8 + 6 * amount + 0.7 * min(enlarge - 1, 16) * (0.4 + amount)
    outlines = [Outline(loop, smoothing=sigma, corner_degrees=corner_degrees) for loop in kept]
    # Smoothing can make very intricate outlines cross: relax it where it does, down to none at all.
    relaxed = [0] * len(kept)
    for _ in range(2 * len(kept)):
        crossing = {i for i in crossing_outlines(outlines) if relaxed[i] < 2}
        if not crossing:
            break
        for i in crossing:
            relaxed[i] += 1
            amount_left = 0.25 * sigma if relaxed[i] == 1 else None
            outlines[i] = Outline(kept[i], smoothing=amount_left, corner_degrees=corner_degrees)
    return outlines


def raster_mask(outlines: list[Outline], size: tuple[int, int]) -> NDArray[np.bool_]:
    """Pixels of the working grid whose centre is inside the outlines."""
    width, height = size
    mask = np.zeros((height, width), dtype=np.int32)
    # Scanline parity: each edge toggles every pixel at the right of its crossing.
    for outline in outlines:
        points: Array = np.vstack([piece[:-1] for piece in outline.pieces])
        a, b = points, np.roll(points, -1, axis=0)
        low, high = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
        first, last = np.ceil(low).astype(int), np.ceil(high).astype(int)
        for i in np.nonzero(last > first)[0].tolist():
            for y in range(max(first[i], 0), min(last[i], height)):
                t = (y - a[i, 1]) / (b[i, 1] - a[i, 1])
                x = int(np.ceil(a[i, 0] + t * (b[i, 0] - a[i, 0])))
                if x < width:
                    mask[y, max(x, 0)] += 1
    return np.asarray(np.cumsum(mask, axis=1) % 2 == 1)


def luminance(rgb: NDArray[np.uint8]) -> Floats:
    """Perceptual lightness, 0..1."""
    linear = (rgb.astype(np.float32) / 255) ** 2.2
    return np.asarray(np.cbrt(linear @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)), np.float32)
