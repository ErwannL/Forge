"""Triangle surface with per-corner UVs, crease-aware normals and closedness checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from ..meshio import Mesh

Array = NDArray[np.float64]
Ints = NDArray[np.int64]


@dataclass
class Surface:
    """`positions` are welded; `uvs` holds one coordinate per triangle corner, shape (M, 3, 2)."""

    positions: Array
    triangles: Ints
    uvs: Array

    def is_closed(self) -> bool:
        """True for a consistently oriented 2-manifold without boundary."""
        edges = self.triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        if (edges[:, 0] == edges[:, 1]).any():
            return False
        size = len(self.positions)
        forward = np.sort(edges[:, 0] * size + edges[:, 1])
        backward = np.sort(edges[:, 1] * size + edges[:, 0])
        return bool((np.diff(forward) > 0).all() and np.array_equal(forward, backward))


def corner_normals(surface: Surface, crease_degrees: float) -> Array:
    """Angle-weighted normals (M, 3, 3), smoothed only across edges flatter than the crease angle."""
    triangles = surface.triangles
    count = len(triangles)
    corners = surface.positions[triangles]
    face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(face, axis=1, keepdims=True)
    unit = face / np.maximum(length, 1e-30)
    # Pair the two triangles around every edge.
    tail = triangles[:, [0, 1, 2]].reshape(-1)
    head = triangles[:, [1, 2, 0]].reshape(-1)
    size = len(surface.positions)
    key = np.minimum(tail, head) * size + np.maximum(tail, head)
    order = np.argsort(key, kind="stable")
    first, second = order[0::2], order[1::2]
    face_a, face_b = first // 3, second // 3
    degenerate = length[:, 0] < 1e-14
    smooth = np.sum(unit[face_a] * unit[face_b], axis=1) > np.cos(np.radians(crease_degrees))
    smooth |= degenerate[face_a] | degenerate[face_b]
    first, second, face_a, face_b = first[smooth], second[smooth], face_a[smooth], face_b[smooth]
    # The edge runs in opposite directions in its two triangles: its tail in one is the head in the other.
    side_a, side_b = first % 3, second % 3
    link_from = np.concatenate([first, face_a * 3 + (side_a + 1) % 3])
    link_to = np.concatenate([face_b * 3 + (side_b + 1) % 3, second])
    links = coo_array((np.ones(len(link_from)), (link_from, link_to)), shape=(count * 3, count * 3))
    groups, label = connected_components(links, directed=False)
    weighted = np.zeros((count, 3, 3))
    for i in range(3):
        a = corners[:, (i + 1) % 3] - corners[:, i]
        b = corners[:, (i + 2) % 3] - corners[:, i]
        angle = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1))
        weighted[:, i] = unit * angle[:, None]
    total = np.column_stack(
        [np.bincount(label, weights=weighted[..., k].reshape(-1), minlength=groups) for k in range(3)]
    )
    total /= np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-30)
    return np.asarray(total[label].reshape(count, 3, 3))


def to_mesh(surface: Surface, crease_degrees: float) -> Mesh:
    """Splits vertices only where the normal or the UV differs."""
    normals = corner_normals(surface, crease_degrees)
    rows = np.hstack(
        [
            surface.triangles.reshape(-1, 1).astype(np.float64),
            np.round(normals.reshape(-1, 3), 4),
            np.round(surface.uvs.reshape(-1, 2), 6),
        ]
    )
    unique, inverse = np.unique(rows, axis=0, return_inverse=True)
    return Mesh(
        positions=surface.positions[unique[:, 0].astype(np.int64)].astype(np.float32),
        normals=unique[:, 1:4].astype(np.float32),
        indices=inverse.reshape(-1, 3).astype(np.uint32),
        uvs=unique[:, 4:6].astype(np.float32),
    )


def place(surface: Surface, size_metres: float) -> Surface:
    """Scales the longest side to `size_metres` and puts the pivot at the bottom centre."""
    low, high = surface.positions.min(axis=0), surface.positions.max(axis=0)
    scale = size_metres / float((high - low).max())
    pivot = np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2])
    return Surface((surface.positions - pivot) * scale, surface.triangles, surface.uvs)
