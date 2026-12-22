"""Turns an untrusted image into a clean, cropped sprite at its native resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from ..base import ProviderError
from ..cutout import has_transparency, remove_background

F = NDArray[np.float64]
I = NDArray[np.int64]  # noqa: E741
B = NDArray[np.bool_]
U8 = NDArray[np.uint8]

PIXEL_MAX_SIDE = 320
MAX_PALETTE = 200


@dataclass(frozen=True)
class Sprite:
    """`index` holds 0 for transparent, `i + 1` for `palette[i]`; both are only used for pixel art."""

    rgba: U8
    mask: B
    pixel: bool
    index: I
    palette: U8

    @property
    def height(self) -> int:
        return int(self.mask.shape[0])

    @property
    def width(self) -> int:
        return int(self.mask.shape[1])


def luminance(rgb: NDArray[Any]) -> F:
    return np.asarray(rgb[..., :3] @ np.array([0.299, 0.587, 0.114]), dtype=np.float64)


def prepare(image: Image.Image, pixel_mode: str, smooth_side: int = 512) -> Sprite:
    """`smooth_side` caps the size of illustrations; pixel art stays at its native resolution."""
    if max(image.size) > 2048:
        image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    if has_transparency(image):
        cut = image
    else:
        # The key colour is exact on pixel art, so the scale is recovered before removing the background.
        native = _native(image, detect_scale(np.asarray(image)))
        cut = _flat_key(np.asarray(native, dtype=np.uint8)) or remove_background(native)
        if not (np.asarray(cut)[..., 3] >= 128).any():
            cut = image
    rgba = _crop(np.asarray(cut, dtype=np.uint8))
    scale = detect_scale(rgba)
    small = np.asarray(_native(Image.fromarray(rgba), scale), dtype=np.uint8)
    pixel = pixel_mode == "on" or (pixel_mode == "auto" and _is_pixel_art(small, scale[0]))
    if not pixel:
        return _smooth_sprite(rgba, smooth_side)
    return _pixel_sprite(_crop(small))


def _flat_key(rgba: U8) -> Image.Image | None:
    """Exact flood fill of a one-colour backdrop, so that pixel art keeps its colours untouched."""
    border = np.concatenate([rgba[0], rgba[-1], rgba[:, 0], rgba[:, -1]])
    colours, counts = np.unique(border[:, :3], axis=0, return_counts=True)
    if counts.max() < 0.7 * len(border) or len(np.unique(rgba.reshape(-1, 4), axis=0)) > 256:
        return None
    labels, _ = ndimage.label((rgba[..., :3] == colours[counts.argmax()]).all(axis=-1))
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    result = rgba.copy()
    result[np.isin(labels, edge[edge > 0])] = 0
    return Image.fromarray(result)


def _crop(rgba: U8) -> U8:
    solid = rgba[..., 3] >= 24
    if not solid.any():
        raise ProviderError("invalid_input", "The image is fully transparent", retryable=False)
    ys, xs = np.flatnonzero(solid.any(axis=1)), np.flatnonzero(solid.any(axis=0))
    return rgba[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]


def detect_scale(rgba: NDArray[Any]) -> tuple[int, int, int]:
    """Finds the block size of enlarged pixel art: (scale, x offset, y offset); scale 1 when there is none."""
    premult = rgba[..., :3].astype(np.float64) * (rgba[..., 3:4] / 255.0) + rgba[..., 3:4]
    col = np.abs(np.diff(premult, axis=1)).mean(axis=(0, 2))
    row = np.abs(np.diff(premult, axis=0)).mean(axis=(1, 2))
    if col.size < 8 or row.size < 8 or col.sum() <= 0 or row.sum() <= 0:
        return 1, 0, 0
    for k in range(min(64, min(rgba.shape[:2]) // 4), 1, -1):
        cols = np.bincount((np.arange(col.size) + 1) % k, weights=col, minlength=k) / col.sum()
        rows = np.bincount((np.arange(row.size) + 1) % k, weights=row, minlength=k) / row.sum()
        if cols.max() > 0.9 and rows.max() > 0.9:
            return k, int(cols.argmax()), int(rows.argmax())
    return 1, 0, 0


def _native(image: Image.Image, scale: tuple[int, int, int]) -> Image.Image:
    k, ox, oy = scale
    if k == 1:
        return image
    data = np.asarray(image)
    # Block centres; a partial leading block is kept.
    xs = np.arange(ox + k // 2 - (k if ox > k // 2 else 0), data.shape[1], k)
    ys = np.arange(oy + k // 2 - (k if oy > k // 2 else 0), data.shape[0], k)
    return Image.fromarray(data[np.ix_(ys[ys >= 0], xs[xs >= 0])])


def _is_pixel_art(rgba: U8, scale: int) -> bool:
    alpha = rgba[..., 3]
    hard = float(((alpha < 16) | (alpha > 239)).mean())
    if hard < 0.97 or max(rgba.shape[:2]) > PIXEL_MAX_SIDE:
        return False
    colours = len(np.unique(rgba[alpha > 239][:, :3], axis=0))
    if scale >= 2:
        return True
    return max(rgba.shape[:2]) <= 40 or colours <= max(32, 0.05 * float((alpha > 239).sum()))


def _smooth_sprite(rgba: U8, side: int) -> Sprite:
    image = Image.fromarray(rgba)
    if max(image.size) > side:
        premult = image.convert("RGBa")
        premult.thumbnail((side, side), Image.Resampling.LANCZOS)
        image = premult.convert("RGBA")
    data = np.asarray(image, dtype=np.uint8)
    mask = data[..., 3] >= 100
    if not mask.any():
        mask = data[..., 3] > 0
    return Sprite(data, mask, False, np.zeros(mask.shape, np.int64), np.zeros((0, 3), np.uint8))


def _pixel_sprite(rgba: U8) -> Sprite:
    if max(rgba.shape[:2]) > PIXEL_MAX_SIDE:
        step = max(rgba.shape[:2]) / PIXEL_MAX_SIDE
        size = (max(1, round(rgba.shape[1] / step)), max(1, round(rgba.shape[0] / step)))
        rgba = np.asarray(Image.fromarray(rgba).resize(size, Image.Resampling.NEAREST), dtype=np.uint8)
    mask = rgba[..., 3] >= 128
    if not mask.any():
        mask = rgba[..., 3] > 0
    mask = _drop_specks(mask)
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    window = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1))
    rgba, mask = rgba[window].copy(), mask[window]
    colours = rgba[mask][:, :3]
    palette, inverse = np.unique(colours, axis=0, return_inverse=True)
    if len(palette) > MAX_PALETTE:
        strip = Image.fromarray(colours[None]).quantize(64, dither=Image.Dither.NONE)
        palette, inverse = np.unique(np.asarray(strip.convert("RGB"))[0], axis=0, return_inverse=True)
    index = np.zeros(mask.shape, np.int64)
    index[mask] = inverse.reshape(-1) + 1
    rgba[mask, :3] = palette[index[mask] - 1]
    rgba[..., 3] = np.where(mask, 255, 0)
    rgba[~mask] = 0
    return Sprite(rgba, mask, True, index, palette.astype(np.uint8))


def _drop_specks(mask: B) -> B:
    """Removes stray pixels left by background removal; real detached parts are bigger."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    if count < 2:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = sizes >= max(1.0, 0.002 * sizes.max())
    return np.asarray(keep[labels], dtype=np.bool_)
