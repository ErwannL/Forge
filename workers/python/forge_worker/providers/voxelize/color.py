"""Color helpers and a small deterministic palette quantizer working in OKLab."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]
I = NDArray[np.int64]  # noqa: E741


def srgb_to_linear(rgb: F) -> F:
    """sRGB in [0, 1] to linear light."""
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb: F) -> F:
    c = np.clip(rgb, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def nearest(points: F, centers: F) -> I:
    """Index of the closest center for every point, computed in bounded-memory chunks."""
    out = np.empty(len(points), dtype=np.int64)
    for start in range(0, len(points), 20000):
        chunk = points[start : start + 20000]
        out[start : start + 20000] = ((chunk[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
    return out


def quantize(lab: F, weights: F, count: int, merge: float) -> F:
    """Weighted k-means in OKLab with a farthest-point start, so that small vivid accents survive.

    Centers closer than `merge` are fused: a clean palette never holds two shades nobody can tell apart.
    """
    uniq, inverse = np.unique(np.round(lab, 3), axis=0, return_inverse=True)
    mass = np.bincount(inverse.ravel(), weights=weights, minlength=len(uniq))
    if len(uniq) > count:
        chosen = [int(mass.argmax())]
        dist = ((uniq - uniq[chosen[0]]) ** 2).sum(1)
        importance = mass**0.4
        while len(chosen) < count:
            chosen.append(int((dist * importance).argmax()))
            dist = np.minimum(dist, ((uniq - uniq[chosen[-1]]) ** 2).sum(1))
        centers = uniq[chosen]
        for _ in range(12):
            label = nearest(uniq, centers)
            total = np.bincount(label, weights=mass, minlength=len(centers))
            sums = np.stack(
                [np.bincount(label, weights=mass * uniq[:, c], minlength=len(centers)) for c in range(3)], 1
            )
            keep = total > 0
            centers[keep] = sums[keep] / total[keep, None]
    else:
        centers = uniq.copy()
    label = nearest(uniq, centers)
    total = np.bincount(label, weights=mass, minlength=len(centers))
    while len(centers) > 1:
        gaps = np.sqrt(((centers[:, None] - centers[None]) ** 2).sum(-1)) + np.eye(len(centers)) * 9
        a, b = np.unravel_index(int(gaps.argmin()), gaps.shape)
        if gaps[a, b] >= merge:
            break
        both = max(total[a] + total[b], 1e-9)
        centers[a] = (centers[a] * total[a] + centers[b] * total[b]) / both
        total[a] = both
        centers, total = np.delete(centers, b, 0), np.delete(total, b)
    return centers
