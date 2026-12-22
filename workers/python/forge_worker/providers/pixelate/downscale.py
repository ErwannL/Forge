"""From a full-size picture to clean sprite cells: grid recovery, smoothing and shape-aware downscale."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from ..cutout import Floats, srgb_to_oklab


def native_grid(rgba: NDArray[np.uint8]) -> tuple[float, float, float] | None:
    """(cell size, x phase, y phase) when the picture is enlarged pixel art, else None."""
    height, width = rgba.shape[:2]
    if min(height, width) < 16:
        return None
    rgb = rgba[..., :3].astype(np.int16) * (rgba[..., 3:] > 127)
    columns = _edge_energy(rgb, 1)
    rows = _edge_energy(rgb, 0)
    if min(np.count_nonzero(columns > 0.02 * columns.max()), np.count_nonzero(rows > 0.02 * rows.max())) < 5:
        return None
    if min(_peak_share(columns), _peak_share(rows)) < 0.86:
        return None
    longest = min(64.0, min(height, width) / 6.0)
    best: tuple[float, float, float] | None = None
    integers = np.arange(2, int(longest) + 1, dtype=np.float64)
    fractions = np.arange(4.0, longest, 0.05)
    for sizes in (integers, fractions):
        for size in sizes[::-1]:
            share_x, phase_x = _grid_share(columns, float(size))
            if share_x < 0.86:
                continue
            share_y, phase_y = _grid_share(rows, float(size))
            if share_y >= 0.86:
                best = (float(size), phase_x, phase_y)
                break
        if best:
            return best
    return None


def _peak_share(energy: NDArray[np.float64]) -> float:
    """Energy share of the strongest half of the lines: low for ordinary pictures, checked first."""
    ranked = np.sort(energy)[::-1]
    return float(ranked[: len(ranked) // 2 + 2].sum() / max(ranked.sum(), 1e-9))


def _edge_energy(rgb: NDArray[np.int16], axis: int) -> NDArray[np.float64]:
    """Visible steps between consecutive columns (axis 1) or rows (axis 0); index i = before pixel i + 1."""
    step = np.abs(np.diff(rgb, axis=axis)).max(axis=2).astype(np.float64)
    energy: NDArray[np.float64] = np.maximum(step - 14.0, 0.0).mean(axis=1 - axis)
    return energy


def _grid_share(energy: NDArray[np.float64], size: float) -> tuple[float, float]:
    """Share of the edge energy lying on the best grid of this size, corrected for chance."""
    slack = 0 if size < 6 else 1
    chance = (2 * slack + 1) / size
    total = energy.sum()
    if total <= 0:
        return 0.0, 0.0
    # `near[i]` is the energy around line i; positions past the end count for nothing.
    near = np.convolve(energy, np.ones(2 * slack + 1), mode="same") if slack else energy
    near = np.append(near, 0.0)
    starts = np.arange(0.0, size, 1.0 if size == int(size) else 0.5)
    lines = np.round(starts[:, None] + np.arange(int(len(energy) / size) + 2) * size).astype(np.int64) - 1
    lines = np.where((lines < 0) | (lines >= len(energy)), len(energy), lines)
    shares = near[lines].sum(axis=1) / total
    best = int((shares > shares.max() - 1e-9).argmax())
    return (float(shares[best]) - chance) / (1.0 - chance), float(starts[best])


def sample_grid(rgba: NDArray[np.uint8], grid: tuple[float, float, float]) -> NDArray[np.uint8]:
    """One median colour per native cell, read away from the (possibly blurred) cell borders."""
    size, phase_x, phase_y = grid

    def spans(length: int, phase: float) -> list[tuple[int, int]]:
        found = []
        start = phase - size if phase >= 0.5 * size else phase
        while start < length - 0.5 * size:
            low = max(0.0, start) + 0.25 * size
            high = min(float(length), start + size) - 0.25 * size
            found.append((int(low), max(int(low) + 1, round(high))))
            start += size
        return found

    xs, ys = spans(rgba.shape[1], phase_x), spans(rgba.shape[0], phase_y)
    out = np.zeros((len(ys), len(xs), 4), dtype=np.uint8)
    for j, (top, bottom) in enumerate(ys):
        for i, (left, right) in enumerate(xs):
            out[j, i] = np.median(rgba[top:bottom, left:right].reshape(-1, 4), axis=0)
    return out


def fit_size(size: tuple[int, int], target: int) -> tuple[int, int]:
    ratio = target / max(size)
    return max(1, round(size[0] * ratio)), max(1, round(size[1] * ratio))


def to_cells(image: Image.Image, size: tuple[int, int]) -> tuple[Floats, Floats, int]:
    """Resamples so that every sprite pixel covers exactly `step` x `step` pixels. OKLab, alpha, step."""
    step = max(4, min(10, 800 // max(size)))
    big = (size[0] * step, size[1] * step)
    # Premultiplied resampling: hidden colours must not bleed into the edges.
    resample = Image.Resampling.BOX if big[0] < image.width else Image.Resampling.BICUBIC
    planes = np.asarray(image.convert("RGBa").resize(big, resample), dtype=np.float32)
    alpha = planes[..., 3] / 255.0
    rgb = np.clip(planes[..., :3] / np.maximum(alpha, 1e-3)[..., None] + 0.5, 0, 255).astype(np.uint8)
    return srgb_to_oklab(rgb), alpha, step


def flatten(lab: Floats, alpha: Floats, strength: float, step: int) -> Floats:
    """Edge-preserving smoothing (sparse bilateral filter): erases grain, JPEG noise and fine texture."""
    if strength <= 0:
        return lab
    # The colour gap that is considered as texture; edges are larger.
    sigma = 0.02 + 0.055 * strength
    solid = (alpha > 0.5).astype(np.float32)
    current = lab
    radius = 1
    while radius <= max(1, step // 3):
        total = np.full(lab.shape[:2], 1.0, dtype=np.float32)
        summed = current.copy()
        guide = np.stack([ndimage.uniform_filter(current[..., c], 3) for c in range(3)], axis=-1)
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            for sign in (1, -1):
                shift = (sign * dy * radius, sign * dx * radius)
                other = np.roll(guide, shift, axis=(0, 1))
                gap = ((other - guide) ** 2).sum(axis=-1)
                weight = np.exp(-gap / (2.0 * sigma * sigma)) * np.roll(solid, shift, axis=(0, 1))
                total += weight
                summed += weight[..., None] * np.roll(current, shift, axis=(0, 1))
        current = summed / total[..., None]
        radius *= 2
    return current


def align(lab: Floats, alpha: Floats, step: int) -> tuple[Floats, Floats]:
    """Shifts the picture by a fraction of a cell so that its edges fall between sprite pixels.

    Straight strokes and symmetric features (eyes) then cover whole cells instead of straddling two.
    """
    reach = step // 2 - 1
    if reach < 1:
        return lab, alpha
    offsets = range(-reach, reach + 1, max(1, step // 6))
    solid = np.maximum(alpha, 0.02)
    planes = np.dstack([lab * (1.0, 1.6, 1.6), 1.2 * alpha]).astype(np.float32)

    def shifted(plane: Floats, move: tuple[int, int], cut: bool) -> Floats:
        pad = [(reach, reach), (reach, reach), (0, 0)][: plane.ndim]
        padded = np.pad(plane, pad) if cut else np.pad(plane, pad, mode="edge")
        top, left = reach + move[0], reach + move[1]
        moved: Floats = padded[top : top + plane.shape[0], left : left + plane.shape[1]]
        return moved

    def spread(axis: int, offset: int) -> float:
        """Colour variance inside bands of one cell along `axis`, over a line of pixels."""
        move = (offset, 0) if axis == 0 else (0, offset)
        weight = shifted(solid, move, False)
        values = shifted(planes, move, False)
        bands = values if axis == 0 else values.swapaxes(0, 1)
        mass = weight if axis == 0 else weight.T
        bands = bands.reshape(bands.shape[0] // step, step, bands.shape[1], 4)
        mass = mass.reshape(mass.shape[0] // step, step, mass.shape[1])
        # Deviation rather than variance: many small edges matter as much as one strong edge.
        return float((bands.std(axis=1).sum(axis=-1) * mass.mean(axis=1)).sum())

    move = [0, 0]
    for axis in (0, 1):
        costs = {offset: spread(axis, offset) for offset in offsets}
        best = min(costs, key=lambda offset: (costs[offset], abs(offset)))
        if costs[best] < 0.97 * spread(axis, 0):
            move[axis] = best
    target = (move[0], move[1])
    transparent = bool((alpha < 0.5).any())
    return shifted(lab, target, False), shifted(alpha, target, transparent)


def _blocks(plane: NDArray[Any], step: int) -> NDArray[Any]:
    """(H*step, W*step) -> (H, W, step*step)."""
    height, width = plane.shape[0] // step, plane.shape[1] // step
    return plane.reshape(height, step, width, step).swapaxes(1, 2).reshape(height, width, step * step)


def condense(lab: Floats, alpha: Floats, step: int, detail: float) -> tuple[Floats, Floats]:
    """One colour per cell, chosen instead of averaged, and the coverage of each cell.

    A cell takes the mean of its dominant colour group, so edges stay crisp and no muddy in-between
    colour appears. Dark or light strokes thinner than a cell are detected first and drawn one pixel
    wide where they are strongest: that keeps outlines, eyes and glints.
    """
    solid = alpha > 0.5
    coverage: Floats = _blocks(alpha, step).mean(axis=2).astype(np.float32)
    colours = np.stack([_blocks(lab[..., c], step) for c in range(3)], axis=-1)
    weight = _blocks(np.where(solid, 1.0, 1e-4).astype(np.float32), step)
    # Parts of the silhouette thinner than a cell (blades, straps, antennae) stay one pixel wide.
    thin = (
        solid
        & ~ndimage.binary_opening(
            np.pad(solid, step, mode="edge"), np.ones((step - 1, step - 1), dtype=bool)
        )[step:-step, step:-step]
    )
    slender = _blocks(thin.astype(np.float32), step).mean(axis=2)
    coverage = np.where((slender > 0.25) & _ridge(slender), np.maximum(coverage, 0.85), coverage)
    cells = _dominant(colours, weight)
    if detail <= 0:
        return cells, coverage

    light = np.where(solid, lab[..., 0], ndimage.uniform_filter(lab[..., 0], step))
    size = (step + step // 2,) * 2
    threshold = 0.20 - 0.10 * detail
    needed = 0.50 - 0.28 * detail
    for sign, need in ((-1.0, needed + 0.08), (1.0, needed)):
        # Light strokes are drawn first: dark ones (outlines, pupils) win where both compete.
        plane = light if sign > 0 else -light
        contrast = ndimage.grey_closing(plane, size=size) - plane
        strokes = _blocks(((contrast > threshold) & solid).astype(np.float32), step)
        share = strokes.mean(axis=2)
        chosen = (share > need) & _ridge(share)
        rest = _dominant(colours, weight * np.where(strokes > 0, 0.02, 1.0).astype(np.float32))
        stroke = (colours * strokes[..., None]).sum(axis=2) / np.maximum(strokes.sum(axis=2), 1.0)[..., None]
        thin = (share > 0.04) & (share < 0.75)
        cells = np.where((thin & ~chosen)[..., None], rest, cells)
        cells = np.where(chosen[..., None], stroke, cells).astype(np.float32)
    return cells, coverage


def _ridge(share: NDArray[Any]) -> NDArray[np.bool_]:
    """Cells where a stroke is centred: at least as strong as both neighbours along x or along y."""
    padded = np.pad(share, 1)
    middle = padded[1:-1, 1:-1]
    across = (middle > padded[1:-1, :-2]) & (middle >= padded[1:-1, 2:])
    along = (middle > padded[:-2, 1:-1]) & (middle >= padded[2:, 1:-1])
    ridge: NDArray[np.bool_] = across | along | (middle > 0.6)
    return ridge


def _dominant(colours: NDArray[Any], weight: NDArray[Any]) -> Floats:
    """Mean of the heaviest of two colour groups in each cell (vectorised 2-means)."""
    total = weight.sum(axis=2)[..., None]
    mean = (colours * weight[..., None]).sum(axis=2) / total
    offset = colours - mean[:, :, None, :]
    distance = (offset**2).sum(axis=-1) * weight
    # Seeds: the pixel furthest from the mean, and the one furthest from that pixel.
    first = np.take_along_axis(colours, distance.argmax(axis=2)[..., None, None], axis=2)
    gap = ((colours - first) ** 2).sum(axis=-1) * weight
    second = np.take_along_axis(colours, gap.argmax(axis=2)[..., None, None], axis=2)
    pick = np.zeros(weight.shape, dtype=bool)
    for _ in range(4):
        pick = ((colours - first) ** 2).sum(axis=-1) < ((colours - second) ** 2).sum(axis=-1)
        in_first, in_second = weight * pick, weight * ~pick
        first = _group_mean(colours, in_first, first)
        second = _group_mean(colours, in_second, second)
    in_first = (weight * pick).sum(axis=2)[..., None]
    winner = np.where(in_first >= total - in_first, first[:, :, 0], second[:, :, 0])
    spread = np.linalg.norm(first[:, :, 0] - second[:, :, 0], axis=-1)[..., None]
    # Two close groups are the same surface: their mean is smoother.
    blend = np.clip((spread - 0.04) / 0.05, 0.0, 1.0)
    result: Floats = (mean * (1.0 - blend) + winner * blend).astype(np.float32)
    return result


def _group_mean(colours: NDArray[Any], weight: NDArray[Any], fallback: NDArray[Any]) -> NDArray[Any]:
    total = weight.sum(axis=2)[..., None]
    mean = (colours * weight[..., None]).sum(axis=2) / np.maximum(total, 1e-6)
    return np.where(total > 1e-6, mean, fallback[:, :, 0])[:, :, None, :]
