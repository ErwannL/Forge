"""Palette extraction and colour assignment in OKLab."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from ..cutout import Floats, Mask

Labels = NDArray[np.int64]

_BAYER = (
    np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) + 0.5
) / 16.0


#: Weight of the a and b axes against lightness; 1 would let vivid accents melt into neutral tones.
_HUE_COST = 2.6


def grade(lab: Floats, solid: Mask, contrast: float, saturation: float) -> Floats:
    """Contrast around the middle of the picture's own tones, and saturation. Both in -1..1."""
    out = lab.copy()
    if solid.any():
        low, high = np.quantile(lab[..., 0][solid], [0.02, 0.98])
        middle = float(low + high) / 2.0
        gain = 1.0 + 0.8 * contrast
        out[..., 0] = np.clip(middle + (lab[..., 0] - middle) * gain, 0.02, 1.0)
    if saturation > 0:
        # Dull colours gain the most: vivid ones would only clip.
        chroma = np.hypot(lab[..., 1], lab[..., 2])[..., None]
        out[..., 1:] *= 1.0 + 1.5 * saturation * np.clip(1.0 - chroma / 0.30, 0.0, 1.0)
    else:
        out[..., 1:] *= 1.0 + saturation
    return out


def sharpen(cells: Floats, solid: Mask, amount: float) -> Floats:
    """Local contrast between neighbouring cells, so that small features survive the palette."""
    weight = np.maximum(ndimage.gaussian_filter(solid.astype(np.float32), 1.6), 1e-4)
    out = cells.copy()
    for c, gain in ((0, 1.0), (1, 0.5), (2, 0.5)):
        local = ndimage.gaussian_filter(cells[..., c] * solid, 1.6) / weight
        # Strong edges are already readable; boosting them would create halos.
        out[..., c] += np.clip((cells[..., c] - local) * gain * amount, -0.06, 0.06)
    return out


def extract_palette(cells: Floats, solid: Mask, count: int) -> Floats:
    """At most `count` colours. Small vivid accents weigh more than their area."""
    pixels = cells[solid].astype(np.float64)
    bins, inverse, sizes = np.unique(
        np.round(pixels / 0.025).astype(np.int64), axis=0, return_inverse=True, return_counts=True
    )
    inverse = inverse.reshape(-1)
    points = np.stack([np.bincount(inverse, pixels[:, c]) / sizes for c in range(3)], axis=1)
    if len(bins) <= count:
        return points.astype(np.float32)
    chroma = np.hypot(points[:, 1], points[:, 2])
    weight = sizes**0.55 * (1.0 + 3.0 * chroma)

    # Seeds: farthest-point traversal, tempered by weight, from the most common colour.
    centres = [points[sizes.argmax()]]
    nearest = distances(points, points[sizes.argmax()][None])[:, 0]
    for _ in range(count - 1):
        index = int((nearest * weight**0.5).argmax())
        centres.append(points[index])
        nearest = np.minimum(nearest, distances(points, points[index][None])[:, 0])
    palette = np.array(centres)
    for _ in range(24):
        labels = _nearest(points, palette)
        moved = palette.copy()
        for k in range(len(palette)):
            mine = labels == k
            if mine.any():
                moved[k] = np.average(points[mine], axis=0, weights=weight[mine])
        if np.abs(moved - palette).max() < 1e-4:
            break
        palette = moved
    return _merge_twins(palette).astype(np.float32)


def _merge_twins(palette: NDArray[np.float64]) -> NDArray[np.float64]:
    """Drops colours the eye cannot tell apart."""
    kept: list[NDArray[np.float64]] = []
    for colour in palette:
        if all(np.linalg.norm(colour - other) > 0.028 for other in kept):
            kept.append(colour)
    return np.array(kept)


def _nearest(points: NDArray[Any], palette: NDArray[Any]) -> Labels:
    labels: Labels = distances(points, palette).argmin(axis=-1)
    return labels


def distances(points: NDArray[Any], palette: NDArray[Any]) -> NDArray[Any]:
    """Squared distance of every point to every palette colour. Hue errors cost more than light errors."""
    delta = points[..., None, :] - palette
    result: NDArray[Any] = delta[..., 0] ** 2 + _HUE_COST * (delta[..., 1] ** 2 + delta[..., 2] ** 2)
    return result


def adapt_to_palette(cells: Floats, solid: Mask, palette: Floats) -> Floats:
    """Stretches the picture's tones over those of a fixed palette, so few shades are used fully."""
    if not solid.any():
        return cells
    chroma = np.hypot(palette[:, 1], palette[:, 2])
    hue = np.arctan2(palette[:, 2], palette[:, 1])
    single_hue = chroma.max() < 0.03 or (np.abs(np.exp(1j * hue).mean()) > 0.97 and len(palette) <= 8)
    low, high = np.quantile(cells[..., 0][solid], [0.02, 0.98])
    dark, bright = float(palette[:, 0].min()), float(palette[:, 0].max())
    span = max(float(high - low), 0.15)
    stretched = dark + (cells[..., 0] - low) / span * (bright - dark)
    out = cells.copy()
    if single_hue:
        # Tones only: project every cell on the palette's own ramp.
        order = palette[:, 0].argsort()
        out[..., 0] = np.clip(stretched, dark, bright)
        for c in (1, 2):
            out[..., c] = np.interp(out[..., 0], palette[order, 0], palette[order, c])
        return out
    out[..., 0] = 0.6 * cells[..., 0] + 0.4 * stretched
    return out


def reduce_palette(cells: Floats, solid: Mask, palette: Floats, count: int) -> Floats:
    """The `count` most useful colours of a fixed palette (greedy selection)."""
    if len(palette) <= count or not solid.any():
        return palette
    points = cells[solid]
    cost = distances(points[:: max(1, len(points) // 6000)], palette)
    chosen: list[int] = []
    best = np.full(len(cost), 1.0)
    for _ in range(count):
        gain = np.minimum(cost, best[:, None]).sum(axis=0)
        gain[chosen] = np.inf
        chosen.append(int(gain.argmin()))
        best = np.minimum(best, cost[:, chosen[-1]])
    return palette[sorted(chosen)]


def assign(cells: Floats, solid: Mask, palette: Floats, smoothness: float) -> Labels:
    """Nearest colours, regularised so that soft shading becomes clean, compact clusters."""
    cost = distances(cells, palette)
    labels: Labels = cost.argmin(axis=-1)
    if smoothness <= 0 or len(palette) < 2:
        return labels
    height, width = labels.shape
    votes_shape = (height + 2, width + 2, len(palette))
    padded = np.pad(cells, ((1, 1), (1, 1), (0, 0)), mode="edge")
    weight = np.pad(solid.astype(np.float32), 1)
    links = []
    for dy, dx, gain in (
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (1, 1, 0.6),
        (1, -1, 0.6),
        (-1, 1, 0.6),
        (-1, -1, 0.6),
    ):
        area = np.s_[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
        gap = ((padded[area] - cells) ** 2).sum(axis=-1)
        # Neighbours only pull a cell when the source colours are alike.
        links.append((area, gain * weight[area] * np.exp(-gap / 0.0035)))
    rows, cols = np.mgrid[0:height, 0:width]
    parity = (rows + cols) % 2
    for turn in range(10):
        one_hot = np.zeros(votes_shape, dtype=np.float32)
        one_hot[rows + 1, cols + 1, labels] = 1.0
        support = np.zeros_like(cost)
        for area, link in links:
            support += one_hot[area] * link[..., None]
        update = (cost - 0.00055 * smoothness * support).argmin(axis=-1)
        labels = np.where(parity == turn % 2, update, labels)
    return labels


def dither(cells: Floats, palette: Floats, strength: float) -> Labels:
    """Ordered 4x4 dithering between the two palette colours that best reproduce each cell."""
    cost = distances(cells, palette)
    first = cost.argmin(axis=-1)
    base = palette[first]
    axis = palette[None, None] - base[:, :, None, :]
    power = (axis**2).sum(axis=-1)
    mix = np.clip(((cells - base)[:, :, None, :] * axis).sum(axis=-1) / np.maximum(power, 1e-9), 0.0, 0.5)
    error = (((cells - base)[:, :, None, :] - mix[..., None] * axis) ** 2).sum(axis=-1)
    # Distant pairs make harsh noise: prefer neighbours in the ramp.
    partner = (error + 0.06 * power * (mix > 0)).argmin(axis=-1)
    share = np.take_along_axis(mix, partner[..., None], axis=-1)[..., 0]
    height, width = first.shape
    threshold = np.tile(_BAYER, (height // 4 + 1, width // 4 + 1))[:height, :width]
    # Below full strength only the middle of each transition is dithered.
    active = share > 0.5 - 0.5 * strength
    labels: Labels = np.where(active & (threshold < share), partner, first)
    return labels
