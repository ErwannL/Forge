"""Pixel art to smooth artwork: a sculpted model must not keep the staircases of a 16-pixel sprite."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from ..cutout import has_transparency, oklab_to_srgb, remove_background, srgb_to_oklab
from ..voxelize.color import nearest, quantize
from ..voxelize.grid import crop_to_content, detect_pixel_size, sample_native
from .subject import luminance

Pixels = NDArray[np.uint8]

_LARGEST = 128
#: An image this small cannot be anything but a sprite.
_SPRITE = 80
_COLOURS = 40
#: Long side aimed at after smoothing.
_TARGET = 720
#: Width of the vote, in sprite pixels: enough to round the steps, not enough to lose a one-pixel eye.
_SPREAD = 0.42


def smooth_pixel_art(image: Image.Image, *, cut_out: bool, tolerance: int, peel: bool) -> Image.Image | None:
    """Redraws pixel art with curved colour boundaries. None when the image is not pixel art.

    `peel` removes the dark line drawn around the sprite, which has no thickness of its own in 3D.
    """
    pixels = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    found = detect_pixel_size(pixels)
    if found is None and max(image.size) <= _SPRITE:
        found = 1.0, 0, 0
    if found is None:
        return None
    native = sample_native(pixels, *found)
    if max(native.shape[:2]) > _LARGEST:
        return None
    if cut_out and not has_transparency(Image.fromarray(native)):
        factor = max(1, 480 // max(native.shape[:2]))
        large = Image.fromarray(native.repeat(factor, axis=0).repeat(factor, axis=1))
        alpha = np.asarray(remove_background(large, tolerance=tolerance))[..., 3]
        native = np.dstack([native[..., :3], alpha[factor // 2 :: factor, factor // 2 :: factor]])
    if not (native[..., 3] >= 128).any():
        return None
    native = np.pad(crop_to_content(native), ((2, 2), (2, 2), (0, 0)))
    if peel:
        native = _peel(native)
    return Image.fromarray(_vote(native))


def _peel(native: Pixels) -> Pixels:
    solid = native[..., 3] >= 128
    rim = solid & ~ndimage.binary_erosion(solid)
    dark = luminance(native[..., :3]) < 0.42
    if (dark & rim).sum() < 0.6 * rim.sum():
        return native
    ink = np.median(native[..., :3][dark & rim], axis=0)
    line = rim & (np.abs(native[..., :3].astype(np.int64) - ink).max(axis=-1) < 40)
    rest = solid & ~line
    if rest.sum() < 0.35 * solid.sum():
        return native
    result = native.copy()
    result[line] = 0
    # Inner lines reaching the new silhouette (between two legs, under an arm) take the colour beside them.
    inked = np.abs(native[..., :3].astype(np.int64) - ink).max(axis=-1) < 40
    thin = inked & ~ndimage.binary_opening(inked, np.ones((2, 2), dtype=bool))
    border = rest & ~ndimage.binary_erosion(rest)
    stray = thin & border
    source = rest & ~inked
    if stray.any() and source.any():
        rows, cols = ndimage.distance_transform_edt(~source, return_distances=False, return_indices=True)
        result[stray] = native[rows[stray], cols[stray]]
    return result


def _vote(native: Pixels) -> Pixels:
    """Each fine pixel takes the colour that dominates around it, so every boundary becomes a curve."""
    solid = native[..., 3] >= 128
    lab = srgb_to_oklab(native[..., :3][solid]).astype(np.float64)
    centers = quantize(lab, np.ones(len(lab)), _COLOURS, 0.012)
    palette = oklab_to_srgb(centers)
    labels = np.zeros(solid.shape, dtype=np.int64)
    labels[solid] = nearest(lab, centers) + 1
    factor = max(4, _TARGET // max(solid.shape))
    size = (solid.shape[0] * factor, solid.shape[1] * factor)
    best = np.full(size, -1.0, dtype=np.float32)
    winner = np.zeros(size, dtype=np.int64)
    counts = np.bincount(labels.ravel(), minlength=len(palette) + 1)
    for label in np.flatnonzero(counts):
        mask = (labels == label).astype(np.float32).repeat(factor, axis=0).repeat(factor, axis=1)
        share = ndimage.gaussian_filter(mask, _SPREAD * factor)
        # Small accents (eyes, buttons) win ties against the large area around them.
        share *= 1.0 + 0.35 * float(np.exp(-counts[label] / 6))
        better = share > best
        best[better], winner[better] = share[better], label
    colours = np.vstack([np.zeros((1, 3), dtype=np.uint8), palette])
    alpha = np.where(winner > 0, 255, 0).astype(np.uint8)
    return np.dstack([colours[winner], alpha])
