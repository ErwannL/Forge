"""Sub-pixel outlines: marching squares, corner-preserving smoothing and curvature-aware resampling.

Points are (x, y) in pixels, y down, pixel centres on integers. Loops are closed (the last point is not
repeated) and keep the shape on their left as seen on screen, so outer loops run counter-clockwise and
holes clockwise.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.spatial import cKDTree

Array = NDArray[np.float64]

_TOP, _RIGHT, _BOTTOM, _LEFT = 0, 1, 2, 3
#: Cell code (corners tl=1, tr=2, br=4, bl=8) -> oriented segments between cell sides.
_SEGMENTS: dict[int, tuple[tuple[int, int], ...]] = {
    1: ((_LEFT, _TOP),),
    2: ((_TOP, _RIGHT),),
    3: ((_LEFT, _RIGHT),),
    4: ((_RIGHT, _BOTTOM),),
    6: ((_TOP, _BOTTOM),),
    7: ((_LEFT, _BOTTOM),),
    8: ((_BOTTOM, _LEFT),),
    9: ((_BOTTOM, _TOP),),
    11: ((_BOTTOM, _RIGHT),),
    12: ((_RIGHT, _LEFT),),
    13: ((_RIGHT, _TOP),),
    14: ((_TOP, _LEFT),),
}
#: Ambiguous cells: (segments when the cell centre is inside, segments when it is outside).
_SADDLES: dict[int, tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] = {
    5: (((_RIGHT, _TOP), (_LEFT, _BOTTOM)), ((_LEFT, _TOP), (_RIGHT, _BOTTOM))),
    10: (((_TOP, _LEFT), (_BOTTOM, _RIGHT)), ((_TOP, _RIGHT), (_BOTTOM, _LEFT))),
}


def marching_squares(field: NDArray[np.floating[Any]], level: float = 0.5) -> list[Array]:
    """Iso-contours of `field`; everything beyond the border counts as outside."""
    f = np.pad(field.astype(np.float64), 1, constant_values=min(0.0, level - 0.5))
    height, width = f.shape
    inside = f >= level
    code = (
        inside[:-1, :-1] * 1 + inside[:-1, 1:] * 2 + inside[1:, 1:] * 4 + inside[1:, :-1] * 8
    )  # one code per cell
    centre = (f[:-1, :-1] + f[:-1, 1:] + f[1:, 1:] + f[1:, :-1]) / 4 >= level

    def side(ys: NDArray[np.intp], xs: NDArray[np.intp], which: int) -> NDArray[np.intp]:
        """Global id of a cell side; ids at or above height * width are vertical grid edges."""
        base = height * width if which in (_RIGHT, _LEFT) else 0
        return np.asarray(base + (ys + (which == _BOTTOM)) * width + xs + (which == _RIGHT))

    starts: list[NDArray[np.intp]] = []
    ends: list[NDArray[np.intp]] = []

    def emit(selection: NDArray[np.bool_], segments: tuple[tuple[int, int], ...]) -> None:
        ys, xs = np.nonzero(selection)
        for a, b in segments:
            starts.append(side(ys, xs, a))
            ends.append(side(ys, xs, b))

    for value, segments in _SEGMENTS.items():
        emit(code == value, segments)
    for value, (joined, separate) in _SADDLES.items():
        emit((code == value) & centre, joined)
        emit((code == value) & ~centre, separate)
    if not starts or not sum(len(s) for s in starts):
        return []
    following = dict(zip(np.concatenate(starts).tolist(), np.concatenate(ends).tolist(), strict=True))
    loops = []
    while following:
        first, current = following.popitem()
        chain = [first]
        while current != first:
            chain.append(current)
            current = following.pop(current)
        ids = np.array(chain)
        vertical = ids >= height * width
        ys, xs = np.divmod(np.where(vertical, ids - height * width, ids), width)
        ys2, xs2 = ys + vertical, xs + ~vertical
        a, b = f[ys, xs], f[ys2, xs2]
        t = (level - a) / (b - a)
        loops.append(np.column_stack([xs + t * (xs2 - xs), ys + t * (ys2 - ys)]) - 1.0)
    loops.sort(key=lambda loop: (-abs(signed_area(loop)), loop[0, 0], loop[0, 1]))
    return [_canonical_start(loop) for loop in loops]


def _canonical_start(loop: Array) -> Array:
    start = int(np.lexsort((loop[:, 1], loop[:, 0]))[0])
    return np.roll(loop, -start, axis=0)


def signed_area(loop: Array) -> float:
    """Positive for outer loops, negative for holes (see the module conventions)."""
    x, y = loop[:, 0], loop[:, 1]
    return float(0.5 * np.sum(np.roll(x, -1) * y - x * np.roll(y, -1)))


def resample_uniform(points: Array, step: float, *, closed: bool = True) -> Array:
    path = np.vstack([points, points[:1]]) if closed else points
    length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    count = max(int(round(length[-1] / step)), 6 if closed else 2)
    targets = np.linspace(0, length[-1], count + 1)
    if closed:
        targets = targets[:-1]
    return np.column_stack([np.interp(targets, length, path[:, i]) for i in (0, 1)])


def find_corners(
    loop: Array, reach: int, threshold_degrees: float, *, closed: bool = True
) -> NDArray[np.intp]:
    """Indices of sharp turns of a uniformly sampled polyline, strongest first within `reach`."""
    count = len(loop)
    if count < 4 * reach:
        return np.zeros(0, dtype=np.intp)
    index = np.arange(count)
    before = np.take(loop, index - reach, axis=0, mode="wrap" if closed else "clip")
    after = np.take(loop, index + reach, axis=0, mode="wrap" if closed else "clip")
    a, b = loop - before, after - loop
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    angle = np.degrees(np.abs(np.arctan2(cross, np.sum(a * b, axis=1))))
    if not closed:
        angle[:reach] = angle[-reach:] = 0
    peak = ndimage.maximum_filter1d(angle, 2 * reach + 1, mode="wrap" if closed else "nearest")
    candidates = np.nonzero((angle >= threshold_degrees) & (angle >= peak - 1e-9))[0]
    kept: list[int] = []
    for candidate in candidates.tolist():  # Plateaus give adjacent equal peaks: keep one of each.
        if not kept or candidate - kept[-1] > reach:
            kept.append(candidate)
    if closed and len(kept) > 1 and kept[0] + count - kept[-1] <= reach:
        kept.pop()
    return np.array(kept, dtype=np.intp)


def _pieces(loop: Array, corners: NDArray[np.intp]) -> list[Array]:
    """Splits a closed loop at its corners into open paths that include both end points."""
    count = len(loop)
    ends = np.append(corners[1:], corners[0] + count)
    return [loop[np.arange(a, b + 1) % count] for a, b in zip(corners, ends, strict=True)]


def _smooth_open(path: Array, sigma: float) -> Array:
    """Gaussian smoothing with fixed end points (odd reflection keeps the end tangents)."""
    if sigma <= 0 or len(path) < 5:
        return path
    pad = min(len(path) - 1, int(4 * sigma) + 1)
    head = 2 * path[0] - path[pad:0:-1]
    tail = 2 * path[-1] - path[-2 : -pad - 2 : -1]
    smooth = ndimage.gaussian_filter1d(np.vstack([head, path, tail]), sigma, axis=0, mode="nearest")
    result = smooth[pad:-pad]
    result[0], result[-1] = path[0], path[-1]
    return np.asarray(result)


def _smooth_closed(loop: Array, sigma: float) -> Array:
    """Gaussian smoothing followed by the inverse correction that cancels first-order shrinkage."""
    if sigma <= 0:
        return loop
    once = ndimage.gaussian_filter1d(loop, sigma, axis=0, mode="wrap")
    return np.asarray(once + (once - ndimage.gaussian_filter1d(once, sigma, axis=0, mode="wrap")))


def _sharpen_corner(before: Array, after: Array, corner: Array, skip: int, reach: float) -> Array:
    """Moves a corner to where its two sides, extrapolated, meet (undoes the mask blur)."""
    a, b = before[-skip - 1], after[skip]
    da, db = a - before[max(-3 * skip - 1, -len(before))], b - after[min(3 * skip, len(after) - 1)]
    denominator = da[0] * db[1] - da[1] * db[0]
    if abs(denominator) < 0.35 * np.linalg.norm(da) * np.linalg.norm(db):
        return corner
    offset = b - a
    t = (offset[0] * db[1] - offset[1] * db[0]) / denominator
    meeting = a + t * da
    return meeting if t > 0 and np.linalg.norm(meeting - corner) <= reach else corner


class Outline:
    """A smooth closed curve, stored as finely sampled pieces between sharp corners.

    `smoothing` None keeps the loop as it is: marching squares loops never touch each other.
    """

    def __init__(
        self, loop: Array, *, smoothing: float | None, corner_degrees: float = 42.0, step: float = 0.5
    ):
        self.has_corners = False
        self.pieces: list[Array] = [np.vstack([loop, loop[:1]])]
        if smoothing is None:
            return
        fine = resample_uniform(loop, step)
        reach = max(3, int(round(5.0 / step)))
        lightly = _smooth_closed(fine, 1.2 / step)
        corners = find_corners(lightly, reach, corner_degrees)
        sigma = smoothing / step
        if len(corners) == 0:
            smooth = _smooth_closed(fine, min(sigma, len(fine) / 12))
            self.pieces = [np.vstack([smooth, smooth[:1]])]
            return
        self.has_corners = True
        pieces = _pieces(lightly, corners)
        skip = max(2, int(round(2.0 / step)))
        for i, piece in enumerate(pieces):
            previous = pieces[i - 1]
            if min(len(piece), len(previous)) > 6 * skip:
                corner = _sharpen_corner(previous, piece, piece[0], skip, 3.0)
                piece = np.vstack([corner[None], piece[skip:]])
                pieces[i] = piece
                pieces[i - 1] = np.vstack([pieces[i - 1][:-skip], corner[None]])
        resampled = [resample_uniform(p, step, closed=False) for p in pieces]
        self.pieces = [_smooth_open(p, min(sigma, len(p) / 8)) for p in resampled]

    def sample(self, max_spacing: float, tolerance: float) -> Array:
        """Closed polygon: fine where the curve bends, coarse where it is straight, corners exact."""
        parts = []
        for piece in self.pieces:
            minimum = 1 if len(self.pieces) > 2 else 3 if self.has_corners else 8
            parts.append(sample_path(piece, max_spacing, tolerance, minimum=minimum)[:-1])
        return np.vstack(parts)


def crossing_outlines(outlines: list[Outline]) -> set[int]:
    """Indices of the outlines that cross themselves or another one."""
    starts, ends, owner, serial = [], [], [], []
    for number, outline in enumerate(outlines):
        path = np.vstack([piece[:-1] for piece in outline.pieces])
        starts.append(path)
        ends.append(np.roll(path, -1, axis=0))
        owner.append(np.full(len(path), number))
        serial.append(np.arange(len(path)))
    a, b = np.vstack(starts), np.vstack(ends)
    who, rank = np.concatenate(owner), np.concatenate(serial)
    count = np.bincount(who)[who]
    reach = float(np.linalg.norm(b - a, axis=1).max())
    pairs = cKDTree((a + b) / 2).query_pairs(reach, output_type="ndarray")
    first, second = pairs[:, 0], pairs[:, 1]
    gap = np.abs(rank[first] - rank[second])
    apart = (who[first] != who[second]) | ((gap > 1) & (gap < count[first] - 1))
    first, second = first[apart], second[apart]

    def side(p: Array, q: Array, r: Array) -> Array:
        return np.asarray((q - p)[:, 0] * (r - p)[:, 1] - (q - p)[:, 1] * (r - p)[:, 0])

    crossed = (side(a[first], b[first], a[second]) * side(a[first], b[first], b[second]) <= 0) & (
        side(a[second], b[second], a[first]) * side(a[second], b[second], b[first]) <= 0
    )
    return set(np.concatenate([who[first[crossed]], who[second[crossed]]]).tolist())


def sample_path(path: Array, max_spacing: float, tolerance: float, *, minimum: int = 1) -> Array:
    """Resamples an open path so that chords stay within `tolerance` of the curve; keeps both ends."""
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    length = np.concatenate([[0.0], np.cumsum(steps)])
    if length[-1] <= 0:
        return path[[0, -1]]
    if len(path) > 4:
        tangent = np.unwrap(np.arctan2(*np.gradient(path, axis=0).T[::-1]))
        curvature = np.abs(
            np.gradient(
                ndimage.gaussian_filter1d(tangent, 1.5, mode="nearest"),
                length + 1e-9 * np.arange(len(length)),
            )
        )
    else:
        curvature = np.zeros(len(path))
    density = np.maximum(np.sqrt(curvature / (8 * tolerance)), 1 / max_spacing)
    # Spread the density a little: neighbouring segments should not differ wildly in length.
    density = np.maximum(density, ndimage.gaussian_filter1d(density, 3.0, mode="nearest"))
    cumulative = np.concatenate([[0.0], np.cumsum((density[1:] + density[:-1]) / 2 * steps)])
    count = max(minimum, int(np.ceil(cumulative[-1])))
    at = np.interp(np.linspace(0, cumulative[-1], count + 1), cumulative, length)
    return np.column_stack([np.interp(at, length, path[:, i]) for i in (0, 1)])


def points_in_polygons(points: Array, loops: list[Array]) -> NDArray[np.bool_]:
    """Even-odd test against all loops together."""
    a = np.vstack(loops)
    b = np.vstack([np.roll(loop, -1, axis=0) for loop in loops])
    result = np.zeros(len(points), dtype=bool)
    slope = (b[:, 0] - a[:, 0]) / np.where(b[:, 1] == a[:, 1], 1.0, b[:, 1] - a[:, 1])
    for start in range(0, len(points), 512):
        x, y = points[start : start + 512, 0:1], points[start : start + 512, 1:2]
        crosses = (a[None, :, 1] > y) != (b[None, :, 1] > y)
        left = x < a[None, :, 0] + (y - a[None, :, 1]) * slope[None]
        result[start : start + 512] = np.count_nonzero(crosses & left, axis=1) % 2 == 1
    return result
