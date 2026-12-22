"""Recognizes a standing, front-facing humanoid in a sprite and splits it into body parts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .grid import Cells

I = NDArray[np.int64]  # noqa: E741
B = NDArray[np.bool_]
F = NDArray[np.float64]

HEAD, TORSO, ARM_LEFT, ARM_RIGHT, LEG_LEFT, LEG_RIGHT = 1, 2, 3, 4, 5, 6
#: Names as seen by the viewer (image left is the character's own right hand).
PART_NAMES = {
    HEAD: "head",
    TORSO: "torso",
    ARM_LEFT: "arm_left",
    ARM_RIGHT: "arm_right",
    LEG_LEFT: "leg_left",
    LEG_RIGHT: "leg_right",
}


@dataclass
class Body:
    """Part number of every cell (0 outside), first torso row and first leg row."""

    parts: I
    neck: int
    hips: int


def _mirror_axis(mask: B) -> tuple[float, float]:
    """Best vertical symmetry axis (in half cells: column * 2) and the overlap it gives."""
    cols = mask.shape[1]
    padded = np.pad(mask, ((0, 0), (cols, cols)))
    best = (float(cols - 1), 0.0)
    for twice in range(int(cols * 0.6), int(cols * 1.4) + 1):
        shift = twice - (cols - 1)
        mirrored = np.roll(padded[:, ::-1], shift, axis=1)
        overlap = float((padded & mirrored).sum() / (padded | mirrored).sum())
        if overlap > best[1] + 0.004:
            best = (float(twice), overlap)
    return best


def _run(row: B, start: int, stop: int) -> tuple[int, int]:
    """Extends [start, stop) to the filled run around it."""
    while start > 0 and row[start - 1]:
        start -= 1
    while stop < len(row) and row[stop]:
        stop += 1
    return start, stop


def find_body(cells: Cells, seams: B) -> Body | None:
    """None whenever the silhouette is not convincing: a wrong rig is worse than no rig.

    `seams` are cells drawn as inner outlines; they separate limbs exactly like empty gaps do. Those
    between the legs are erased from `cells` once a body is found.
    """
    if seams.any():
        opened = Cells(np.where(seams, -1, cells.index), cells.palette)
        body = find_body(opened, np.zeros_like(seams))
        if body is not None:
            near = ndimage.distance_transform_edt(
                body.parts == 0, return_distances=False, return_indices=True
            )
            body.parts = np.where(seams, body.parts[near[0], near[1]], body.parts)
            left_side = np.maximum.accumulate((body.parts == LEG_LEFT) & ~seams, axis=1)
            right_side = np.maximum.accumulate(((body.parts == LEG_RIGHT) & ~seams)[:, ::-1], axis=1)[:, ::-1]
            erased = seams & left_side & right_side
            cells.index[erased] = -1
            body.parts[erased] = 0
            return body
    mask = cells.mask
    rows, cols = mask.shape
    if rows < 12 or cols < 5 or not 0.95 <= rows / cols <= 4.5:
        return None
    twice, overlap = _mirror_axis(mask)
    if overlap < 0.62:
        return None
    mid = slice(int(np.floor(twice / 2)), int(np.ceil(twice / 2)) + 1)

    legs = _find_legs(mask, mid)
    if legs is None:
        return None
    hips, left, right = legs
    neck = _find_neck(cells, mid, hips)
    if neck is None:
        return None
    parts = _label_parts(mask, mid, neck, hips, left, right)
    return Body(parts, neck, hips) if _plausible(parts, mask) else None


def _find_legs(mask: B, mid: slice) -> tuple[int, int, int] | None:
    """Row where the legs start, and the outer columns of the hips."""
    rows = len(mask)
    open_middle = ~mask[:, mid].all(1) if mid.stop - mid.start == 2 else ~mask[:, mid].any(1)
    hips = rows
    while hips > 0 and open_middle[hips - 1]:
        hips -= 1
    height = rows - hips
    if height < max(2, rows * 0.07) or height > rows * 0.55 or hips == 0:
        return None
    spans = []
    for y in range(hips, rows):
        left = np.flatnonzero(mask[y, : mid.start + 1])
        right = np.flatnonzero(mask[y, mid.stop - 1 :])
        if len(left) and len(right):
            a = _run(mask[y], int(left[-1]), int(left[-1]) + 1)
            b = _run(mask[y], int(right[0]) + mid.stop - 1, int(right[0]) + mid.stop)
            spans.append((*a, *b))
    if len(spans) < height * 0.75:
        return None
    median = np.median(np.array(spans[: max(1, len(spans) * 2 // 3)]), axis=0)
    widths = median[1] - median[0], median[3] - median[2]
    if max(widths) > 2.2 * min(widths):
        return None
    return hips, int(median[0]), int(median[3])


def _find_neck(cells: Cells, mid: slice, hips: int) -> int | None:
    """Boundary between head and torso: where width and colors change the most at once."""
    mask, lab = cells.mask, cells.lab
    rows = len(mask)
    widths, tones = np.zeros(hips), np.zeros((hips, 3))
    for y in range(hips):
        if mask[y, mid].any():
            a, b = _run(mask[y], mid.start, mid.stop)
            widths[y] = b - a
            tones[y] = lab[cells.index[y, a:b][mask[y, a:b]]].mean(0)
    best, best_score = None, 0.0
    lowest = hips - max(2, round(rows * 0.12))
    for y in range(max(3, round(rows * 0.14)), lowest + 1):
        above, below = slice(max(0, y - 2), y), slice(y, y + 2)
        if widths[above].min() == 0 or widths[below].min() == 0:
            continue
        w_above, w_below = widths[above].mean(), widths[below].mean()
        step = abs(w_above - w_below) / max(w_above, w_below)
        tone = float(np.linalg.norm(tones[above].mean(0) - tones[below].mean(0)))
        pinch = max(0.0, 1 - widths[y - 1] / max(widths[:y].max(), 1))
        # The hairline is also a strong change: heads usually end lower, near 40 % of the height.
        prior = float(np.exp(-(((y / rows - 0.42) / 0.2) ** 2)))
        score = (step + 1.6 * tone + 0.3 * pinch) * prior
        if score > best_score:
            best, best_score = y, score
    return best if best_score > 0.12 else None


def _label_parts(mask: B, mid: slice, neck: int, hips: int, left: int, right: int) -> I:
    rows, cols = mask.shape
    parts = np.where(mask, TORSO, 0).astype(np.int64)
    # Gaps between arms and body tell exactly where the torso ends; else use the hips.
    gaps_left, gaps_right = [], []
    for y in range(neck, hips):
        if not mask[y, mid].any():
            continue
        a, b = _run(mask[y], mid.start, mid.stop)
        if mask[y, :a].any():
            gaps_left.append(a)
        if mask[y, b:].any():
            gaps_right.append(b)
    needed = max(1, (hips - neck) * 0.3)
    if len(gaps_left) >= needed:
        left = int(np.median(gaps_left))
    if len(gaps_right) >= needed:
        right = int(np.median(gaps_right))

    column = np.arange(cols)
    center = (mid.start + mid.stop - 1) / 2
    for y in range(rows):
        row = mask[y]
        if y < neck:
            inside = _run(row, mid.start, mid.stop) if row[mid].any() else (mid.start, mid.stop)
            head = row & (column >= inside[0]) & (column < inside[1])
            # Detached cells far to the side belong to a raised hand or to what it holds.
            head |= row & (column >= left - 2) & (column < right + 2)
            parts[y][row] = np.where(column[row] < center, ARM_LEFT, ARM_RIGHT)
            parts[y][head] = HEAD
        elif y < hips:
            parts[y][row & (column < left)] = ARM_LEFT
            parts[y][row & (column >= right)] = ARM_RIGHT
        else:
            legs_row = np.flatnonzero(row & (column >= left - 1) & (column <= right))
            parts[y][row & (column < center)] = LEG_LEFT
            parts[y][row & (column >= center)] = LEG_RIGHT
            if len(legs_row):
                a = _run(row, int(legs_row[0]), int(legs_row[0]) + 1)[0]
                b = _run(row, int(legs_row[-1]), int(legs_row[-1]) + 1)[1]
                parts[y][row & (column < a)] = ARM_LEFT
                parts[y][row & (column >= b)] = ARM_RIGHT
    for arm in (ARM_LEFT, ARM_RIGHT):
        _keep_arm(parts, arm, neck, hips)
    return parts


def _keep_arm(parts: I, arm: int, neck: int, hips: int) -> None:
    """An arm must run along a good part of the torso, otherwise it is only a bulge."""
    cells = parts == arm
    along = int(cells[neck:hips].any(1).sum())
    if along < max(2, (hips - neck) * 0.4):
        parts[:neck][cells[:neck]] = HEAD
        parts[neck:hips][cells[neck:hips]] = TORSO
        below = cells[hips:]
        parts[hips:][below] = LEG_LEFT if arm == ARM_LEFT else LEG_RIGHT
        return
    # Loose crumbs of the arm that touch another part more than the arm itself stay reachable.
    labels, count = ndimage.label(cells, structure=np.ones((3, 3)))
    if count > 1:
        sizes = np.bincount(labels.ravel())[1:]
        for i in np.flatnonzero(sizes < 2) + 1:
            r, c = np.argwhere(labels == i)[0]
            parts[r, c] = HEAD if r < neck else TORSO if r < hips else parts[r, c]


def _plausible(parts: I, mask: B) -> bool:
    area = np.bincount(parts.ravel(), minlength=7) / mask.sum()
    legs = area[LEG_LEFT], area[LEG_RIGHT]
    if area[HEAD] < 0.08 or area[TORSO] < 0.08 or min(legs) < 0.015 or max(legs) > 2.4 * min(legs):
        return False
    head = np.flatnonzero((parts == HEAD).any(0))
    torso = np.flatnonzero((parts == TORSO).any(0))
    return bool(len(head) >= 3 and len(torso) >= 2 and len(head) <= len(torso) * 3.5)
