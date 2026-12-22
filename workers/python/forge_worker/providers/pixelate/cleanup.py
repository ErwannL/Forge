"""Pixel-level finishing: silhouettes, stray pixels and outlines."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from ..cutout import Floats, Mask, has_transparency
from .quantize import Labels, distances

_CROSS = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
_NEIGHBOURS = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))


def silhouette(coverage: Floats) -> Mask:
    """Binary shape of the sprite: no lone bumps, notches or crumbs."""
    solid: Mask = coverage >= 0.5
    if solid.all() or not solid.any():
        return solid
    for _ in range(2):
        beside = ndimage.convolve(solid.astype(int), _CROSS, mode="constant")
        solid = (solid & ~((beside <= 1) & (coverage < 0.8))) | (~solid & (beside >= 3) & (coverage > 0.2))
    labels, count = ndimage.label(solid, np.ones((3, 3)))
    if count > 1:
        areas = np.bincount(labels.ravel())
        areas[0] = 0
        solid = (areas >= max(3, 0.004 * areas.max()))[labels]
    return solid


def drop_flat_background(sprite: Image.Image) -> Image.Image:
    """Clears the single colour that surrounds an existing sprite, if at least three corners share it."""
    pixels = np.array(sprite, dtype=np.uint8)
    corners = pixels[[0, 0, -1, -1], [0, -1, 0, -1]].astype(np.int16)
    alike = (np.abs(corners[:, None] - corners[None]).max(axis=2) <= 12).sum(axis=1)
    if alike.max() < 3 or has_transparency(sprite):
        return sprite
    key = corners[int(alike.argmax())]
    labels, _ = ndimage.label(np.abs(pixels - key).max(axis=2) <= 12)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    outside = np.isin(labels, edge[edge > 0])
    if outside.mean() > 0.95:
        return sprite
    pixels[outside] = 0
    return Image.fromarray(pixels, "RGBA")


def _shifted(plane: NDArray[np.int64], dy: int, dx: int, fill: int) -> NDArray[np.int64]:
    height, width = plane.shape
    padded = np.pad(plane, 1, constant_values=fill)
    return padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]


def remove_strays(labels: Labels, solid: Mask, palette: Floats, passes: int = 3) -> Labels:
    """Merges isolated pixels and pairs into the surrounding colour, except strong accents (glints)."""
    gaps = np.sqrt(distances(palette, palette))
    current = np.where(solid, labels, -1)
    for _ in range(passes):
        small = np.zeros(current.shape, dtype=bool)
        for colour in np.unique(current[solid]):
            parts, _ = ndimage.label(current == colour, np.ones((3, 3)))
            areas = np.bincount(parts.ravel())
            areas[0] = 10**9
            small |= (areas <= 2)[parts] & (parts > 0)
        votes = np.zeros((*current.shape, len(palette)), dtype=np.float32)
        for index, (dy, dx) in enumerate(_NEIGHBOURS):
            other = _shifted(current, dy, dx, -1)
            rows, cols = np.nonzero(small & (other >= 0))
            votes[rows, cols, other[rows, cols]] += 1.5 if index < 4 else 1.0
        rows, cols = np.nonzero(small)
        if len(rows) == 0:
            break
        mine = current[rows, cols]
        votes[rows, cols, mine] = 0.0
        # The replacement is common around the pixel and close to its colour.
        score = votes[rows, cols] * np.exp(-gaps[mine] / 0.12)
        best = score.argmax(axis=1)
        merge = (score.max(axis=1) > 0) & (gaps[mine, best] < 0.17)
        if not merge.any():
            break
        current[rows[merge], cols[merge]] = best[merge]
    return np.where(solid, current, labels)


def straighten(labels: Labels, solid: Mask, palette: Floats) -> Labels:
    """Smooths jagged borders between colour areas: fills one-pixel notches, trims one-pixel bumps."""
    gaps = np.sqrt(distances(palette, palette))
    current = np.where(solid, labels, -1)
    for _ in range(2):
        around = np.stack([_shifted(current, dy, dx, -1) for dy, dx in _NEIGHBOURS], axis=-1)
        beside = around[..., :4]
        for a, b, c in ((0, 1, 2), (1, 2, 3), (2, 3, 0), (3, 0, 1)):
            same = (beside[..., a] == beside[..., b]) & (beside[..., b] == beside[..., c])
            other = beside[..., a]
            bump = same & (other >= 0) & solid & (other != current)
            support = (around == other[..., None]).sum(axis=-1)
            bump &= (support >= 5) & (gaps[current, other] < 0.14)
            current = np.where(bump, other, current)
    return np.where(solid, current, labels)


def add_outline(labels: Labels, solid: Mask, palette: Floats, selective: bool) -> tuple[Labels, Mask]:
    """One-pixel contour around the silhouette (arrays must have a free margin of one pixel).

    Selective: each contour pixel takes a darker shade of the colour it touches, lighter towards the
    top-left light, and is skipped where the drawing already has a dark edge. Otherwise: darkest colour.
    """
    ring = ndimage.binary_dilation(solid) & ~solid
    darkest = int(palette[:, 0].argmin())
    if not selective:
        return np.where(ring, darkest, labels), solid | ring
    out = labels.copy()
    shape = solid.copy()
    for row, col in zip(*np.nonzero(ring), strict=True):
        touching = []
        lit = 0
        for dy, dx in _NEIGHBOURS[:4]:
            y, x = row + dy, col + dx
            if 0 <= y < solid.shape[0] and 0 <= x < solid.shape[1] and solid[y, x]:
                touching.append(int(labels[y, x]))
                lit += dy + dx
        base = palette[min(touching, key=lambda k: float(palette[k, 0]))]
        if base[0] < 0.33:
            continue
        # A neighbour below or to the right means that this contour pixel faces the light.
        drop = 0.62 if lit > 0 else 0.46
        target = base * np.array([drop, 0.9, 0.9], dtype=np.float32)
        darker = palette[:, 0] < base[0] - 0.12
        # Staying in the same hue family matters more than the exact depth.
        cost = ((palette - target) ** 2 * (1.0, 6.0, 6.0)).sum(axis=1) + np.where(darker, 0.0, 1.0)
        shade = int(cost.argmin())
        if cost[shade] > 0.05:  # Nothing darker in this hue: extend the colour itself.
            shade = int(distances(base, palette).argmin())
        out[row, col] = shade
        shape[row, col] = True
    return out, shape
