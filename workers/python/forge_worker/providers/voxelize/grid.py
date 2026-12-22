"""From an image to a small grid of palette cells: the "sprite" every later step works on."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from ..cutout import oklab_to_srgb, srgb_to_oklab
from .color import nearest, quantize

I = NDArray[np.int64]  # noqa: E741
B = NDArray[np.bool_]
F = NDArray[np.float64]

#: Largest grid side the module ever produces.
MAX_CELLS = 96
_EIGHT = np.ones((3, 3), dtype=bool)


@dataclass
class Cells:
    """`index[row, col]` is a palette index, -1 where the sprite is empty. Row 0 is the top."""

    index: I
    palette: NDArray[np.uint8]

    @property
    def mask(self) -> B:
        return self.index >= 0

    @property
    def lab(self) -> F:
        return srgb_to_oklab(self.palette).astype(np.float64)


def detect_pixel_size(rgba: NDArray[np.uint8]) -> tuple[float, int, int] | None:
    """Finds the (period, x offset, y offset) of enlarged pixel art, None for ordinary images.

    In enlarged pixel art all the color changes sit on a regular lattice. The background level of the
    gradient profile is removed first, which makes the test survive JPEG noise.
    """
    alpha = rgba[..., 3:4].astype(np.float32) / 255
    data = np.concatenate([rgba[..., :3] * alpha, alpha * 255], axis=2)
    profiles = [np.abs(np.diff(data, axis=axis)).sum(2).mean(axis=1 - axis) for axis in (1, 0)]
    height, width = rgba.shape[:2]
    if min(height, width) < 2:
        return None
    profiles = [np.clip(p - 1.5 * np.median(p) - 0.02 * p.max(initial=0), 0, None) for p in profiles]
    colors = len(np.unique(rgba[rgba[..., 3] > 0], axis=0))
    tiny = max(width, height) <= 80 or (max(width, height) <= 128 and colors <= 72)
    if min(p.sum() for p in profiles) <= 0:
        return (1.0, 0, 0) if tiny else None
    limit = min(64.0, min(width, height) / 8)
    periods = {float(p) for p in range(2, int(limit) + 1)}
    # Below 3 pixels, the tolerance around fractional lattice lines covers nearly every pixel.
    periods |= {width / n for n in range(12, 193) if 3 <= width / n <= limit}
    for period in sorted(periods, reverse=True):
        offsets = []
        for profile in profiles:
            score, offset = _lattice_score(profile, period)
            if score < 0.86:
                break
            offsets.append(offset)
        if len(offsets) == 2:
            return period, offsets[0], offsets[1]
    return (1.0, 0, 0) if tiny else None


def _lattice_score(profile: NDArray[np.float32], period: float) -> tuple[float, int]:
    """Share of the gradient energy found on the best lattice of this period, and its offset."""
    total = float(profile.sum())
    # profile[i] is the change between pixels i and i + 1, hence the shift by one.
    if period == int(period):
        step = int(period)
        padded = np.zeros(-(-(len(profile) + 1) // step) * step)
        padded[1 : len(profile) + 1] = profile
        by_phase = padded.reshape(-1, step).sum(0)
        return float(by_phase.max()) / total, int(by_phase.argmax())
    lines = np.round(np.arange(1, int(len(profile) / period) + 1) * period).astype(np.int64) - 1
    hit = np.zeros(len(profile), dtype=bool)
    for shift in (-1, 0) if period < 5 else (-1, 0, 1):
        hit[np.clip(lines + shift, 0, len(profile) - 1)] = True
    # Wider windows collect more by chance: ask for proportionally more.
    chance = float(hit.mean())
    return (float(profile[hit].sum()) / total - chance) / max(1 - chance, 1e-6), 0


def sample_native(rgba: NDArray[np.uint8], period: float, ox: int, oy: int) -> NDArray[np.uint8]:
    """Shrinks enlarged pixel art back to one pixel per original pixel (median of the cell heart)."""
    height, width = rgba.shape[:2]
    axes = []
    for size, offset in ((height, oy), (width, ox)):
        start = offset - period if offset else 0.0
        centers = start + (np.arange(int(np.ceil((size - start) / period))) + 0.5) * period
        axes.append(centers[(centers >= 0) & (centers < size)])
    reach = [0.0] if period < 4 else [-period / 5, 0.0, period / 5]
    layers = [
        rgba[
            np.ix_(
                np.floor(axes[0] + dy).astype(np.int64) % height,
                np.floor(axes[1] + dx).astype(np.int64) % width,
            )
        ]
        for dy in reach
        for dx in reach
    ]
    return np.asarray(np.median(np.stack(layers), axis=0), dtype=np.uint8)


def crop_to_content(rgba: NDArray[np.uint8]) -> NDArray[np.uint8]:
    solid = rgba[..., 3] >= 128
    rows, cols = np.flatnonzero(solid.any(1)), np.flatnonzero(solid.any(0))
    return rgba[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def cells_from_native(rgba: NDArray[np.uint8], colors: int) -> Cells:
    """One pixel is one cell. Original colors are kept exactly when they fit in the palette."""
    solid = rgba[..., 3] >= 128
    rgb = rgba[solid][:, :3]
    index = np.full(solid.shape, -1, dtype=np.int64)
    uniq, inverse = np.unique(rgb, axis=0, return_inverse=True)
    if len(uniq) <= colors:
        index[solid] = inverse.ravel()
        return Cells(index, uniq)
    lab = srgb_to_oklab(rgb).astype(np.float64)
    centers = quantize(lab, np.ones(len(lab)), colors, 0.02)
    index[solid] = nearest(lab, centers)
    return _compact(Cells(index, oklab_to_srgb(centers)))


def cells_from_image(rgba: NDArray[np.uint8], resolution: int, colors: int) -> Cells:
    """Reduces an ordinary image: every cell takes its dominant color, never a muddy average."""
    height, width = rgba.shape[:2]
    if max(height, width) < resolution * 4:
        factor = resolution * 4 / max(height, width)
        size = (max(1, round(width * factor)), max(1, round(height * factor)))
        rgba = np.asarray(Image.fromarray(rgba).resize(size, Image.Resampling.BICUBIC))
        height, width = rgba.shape[:2]
    step = max(height, width) / resolution
    rows, cols = max(1, round(height / step)), max(1, round(width / step))
    cell_of = (np.arange(height) * rows // height)[:, None] * cols + (np.arange(width) * cols // width)
    solid = rgba[..., 3] >= 128
    coverage = np.bincount(cell_of.ravel(), weights=solid.ravel(), minlength=rows * cols)
    coverage /= np.bincount(cell_of.ravel(), minlength=rows * cols)
    filled = (coverage >= 0.42).reshape(rows, cols)
    if not filled.any():
        filled = (coverage >= coverage.max()).reshape(rows, cols)

    lab = srgb_to_oklab(rgba[solid][:, :3]).astype(np.float64)
    stride = max(1, len(lab) // 30000)
    working = quantize(lab[::stride], np.ones(len(lab[::stride])), 40, 0.02)
    k = len(working)
    counts = np.bincount(cell_of[solid] * k + nearest(lab, working), minlength=rows * cols * k)
    votes = counts.reshape(rows, cols, k).astype(np.float64)
    # A color rare around the cell but well present inside it is a detail (eye, button): favor it.
    around = ndimage.uniform_filter(votes, size=(3, 3, 1), mode="constant")
    share = around / np.maximum(around.sum(2, keepdims=True), 1e-9)
    winner = (votes * (1 + 0.8 * (1 - share))).argmax(2)

    chosen = working[winner[filled]]
    centers = quantize(chosen, np.ones(len(chosen)), colors, 0.035)
    index = np.full((rows, cols), -1, dtype=np.int64)
    index[filled] = nearest(chosen, centers)
    return _compact(_despeckle(Cells(index, oklab_to_srgb(centers))))


def _compact(cells: Cells) -> Cells:
    used, inverse = np.unique(cells.index[cells.mask], return_inverse=True)
    index = cells.index.copy()
    index[cells.mask] = inverse.ravel()
    return Cells(index, cells.palette[used])


def _despeckle(cells: Cells) -> Cells:
    """Lone cells that barely differ from what surrounds them are quantization noise."""
    index, lab = cells.index.copy(), cells.lab
    for r, c in np.argwhere(cells.mask):
        block = cells.index[max(0, r - 1) : r + 2, max(0, c - 1) : c + 2].ravel()
        values, counts = np.unique(block[block >= 0], return_counts=True)
        own = cells.index[r, c]
        best = values[counts.argmax()]
        if counts[values == own][0] == 1 and np.linalg.norm(lab[own] - lab[best]) < 0.13:
            index[r, c] = best
    return Cells(index, cells.palette)


def drop_specks(cells: Cells) -> Cells:
    """Removes crumbs left around the subject by the cut-out."""
    labels, count = ndimage.label(cells.mask, structure=_EIGHT)
    if count < 2:
        return cells
    sizes = np.bincount(labels.ravel())[1:]
    keep = np.flatnonzero(sizes >= max(2.0, sizes.max() * 0.012)) + 1
    index = np.where(np.isin(labels, keep), cells.index, -1)
    rows, cols = np.flatnonzero((index >= 0).any(1)), np.flatnonzero((index >= 0).any(0))
    return _compact(Cells(index[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1], cells.palette))


def soften_outline(cells: Cells) -> tuple[Cells, B]:
    """Repaints a dark drawn outline with the color it encloses.

    Extruded as is, the outline of a sprite would paint every side of the model black. Also returns the
    repainted cells that ran inside the drawing: such lines tell where limbs are separated.
    """
    mask, lab = cells.mask, cells.lab
    border = mask & ndimage.binary_dilation(~np.pad(mask, 1), _EIGHT)[1:-1, 1:-1]
    inner = mask & ~border
    none = np.zeros_like(mask)
    ink = int(np.bincount(cells.index[border]).argmax())
    if lab[ink, 0] > 0.42 or np.hypot(lab[ink, 1], lab[ink, 2]) > 0.09:
        return cells, none
    inked = mask & (np.linalg.norm(lab - lab[ink], axis=1) < 0.09)[cells.index]
    if inner.sum() < 6 or inked[border].mean() < 0.6 or inked[inner].mean() > 0.4:
        return cells, none
    labels, _ = ndimage.label(inked)
    reached = np.unique(labels[inked & border])
    # On fine grids a drawn line is several cells wide.
    pen = max(3, round(0.08 * max(mask.shape)))
    thin = inked & ~ndimage.binary_opening(inked, np.ones((pen, pen)))
    line = (inked & border) | (thin & np.isin(labels, reached[reached > 0]))
    source = mask & ~inked
    if not source.any():
        return cells, none
    # Sideways neighbors first: rows of a character rarely change color, columns do.
    near = ndimage.distance_transform_edt(
        ~source, sampling=(1.35, 1.0), return_distances=False, return_indices=True
    )
    index = np.where(line, cells.index[near[0], near[1]], cells.index)
    # The drawn thickness is where the paint starts behind the outline; ink lying deeper is a seam.
    depth = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    behind = mask & ~inked & ndimage.binary_dilation(line, _EIGHT)
    thickness = float(np.median(depth[behind])) - 1 if behind.any() else 1.0
    seams = line & inner & (depth > thickness + 0.5)
    for y in range(1, len(seams)):
        # A line between two legs runs down to the ground, through the border.
        seams[y] |= seams[y - 1] & line[y]
    return _compact(Cells(index, cells.palette)), seams
