"""Voxels to triangles: hidden-face culling, greedy merging, baked ambient occlusion, bevels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .color import srgb_to_linear

I = NDArray[np.int64]  # noqa: E741
B = NDArray[np.bool_]
F = NDArray[np.float64]

_X, _Y, _Z = np.eye(3, dtype=np.int64)
#: (normal, u, v) with u x v = normal, so corners 00, 10, 11, 01 turn counter-clockwise.
DIRECTIONS: tuple[tuple[I, I, I], ...] = (
    (_X, _Y, _Z),
    (-_X, _Z, _Y),
    (_Y, _Z, _X),
    (-_Y, _X, _Z),
    (_Z, _X, _Y),
    (-_Z, _Y, _X),
)
#: Brightness for 0..3 free neighbors around a corner.
_AO_LEVELS = np.array([0.45, 0.63, 0.81, 1.0])
_CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))


@dataclass
class MeshData:
    """Triangles in voxel units. `colors` are linear RGB with the occlusion multiplied in."""

    positions: F
    normals: F
    colors: F
    triangles: I


@dataclass
class Quads:
    """Merged faces of one direction: `corners` (N, 4, 3), voxel value and corner occlusion levels."""

    normal: I
    corners: I
    value: I
    shade: I


def _exposed(solid: B, normal: I) -> I:
    """(N, 3) indices of the voxels whose face along `normal` is visible."""
    padded = np.pad(solid, 1)
    neighbor = np.roll(padded, tuple(-normal), axis=(0, 1, 2))
    return np.argwhere((padded & ~neighbor)[1:-1, 1:-1, 1:-1])


def _corner_shade(occupied: B, voxels: I, normal: I, u: I, v: I) -> I:
    """Classic voxel occlusion (0 dark - 3 open) at the four corners of each face."""
    padded = np.pad(occupied, 1)
    front = voxels + 1 + normal

    def filled(offset: I) -> I:
        p = front + offset
        return padded[p[:, 0], p[:, 1], p[:, 2]].astype(np.int64)

    shades = []
    for cu, cv in _CORNERS:
        du, dv = (2 * cu - 1) * u, (2 * cv - 1) * v
        side_u, side_v = filled(du), filled(dv)
        shades.append(np.where(side_u & side_v, 0, 3 - side_u - side_v - filled(du + dv)))
    return np.stack(shades, 1)


def merged_quads(color: I, occupied: B, *, occlusion: bool) -> list[Quads]:
    """Visible faces of `color` merged into rectangles of one color.

    Occlusion is computed against `occupied`, which may hold other parts of the model. Faces only merge
    along directions where the baked shade is constant, so the merge is visually lossless.
    """
    out = []
    for normal, u, v in DIRECTIONS:
        voxels = _exposed(color > 0, normal)
        if not len(voxels):
            continue
        value = color[voxels[:, 0], voxels[:, 1], voxels[:, 2]]
        shade = (
            _corner_shade(occupied, voxels, normal, u, v)
            if occlusion
            else np.full((len(voxels), 4), 3, dtype=np.int64)
        )
        key = value * 256 + shade @ np.array([1, 4, 16, 64])
        plane, a, b = voxels @ np.abs(normal), voxels @ u, voxels @ v
        along_u = (shade[:, 0] == shade[:, 1]) & (shade[:, 3] == shade[:, 2])
        along_v = (shade[:, 0] == shade[:, 3]) & (shade[:, 1] == shade[:, 2])

        order = np.lexsort((a, b, plane))
        first, length = _runs(a[order], along_u[order], plane[order], b[order], key[order])
        rows = order[first]
        order2 = np.lexsort((b[rows], length, a[rows], plane[rows]))
        rows, length = rows[order2], length[order2]
        first, height = _runs(b[rows], along_v[rows], plane[rows], a[rows], length, key[rows])
        rows, length = rows[first], length[first]

        origin = voxels[rows] + np.maximum(normal, 0)
        du, dv = length[:, None] * u, height[:, None] * v
        corners = np.stack([origin, origin + du, origin + du + dv, origin + dv], 1)
        out.append(Quads(normal, corners, value[rows], shade[rows]))
    return out


def _runs(position: I, allowed: B, *same: I) -> tuple[I, I]:
    """Start index and length of the runs of consecutive positions sharing every `same` key."""
    joins = (position[1:] == position[:-1] + 1) & allowed[1:]
    for key in same:
        joins &= key[1:] == key[:-1]
    first = np.flatnonzero(np.concatenate([[True], ~joins]))
    return first, np.diff(np.append(first, len(position)))


def build_mesh(color: I, occupied: B, palette: NDArray[np.uint8], *, occlusion: bool) -> MeshData:
    linear = srgb_to_linear(palette / 255.0)
    positions, normals, colors, triangles = [], [], [], []
    base = 0
    for quads in merged_quads(color, occupied, occlusion=occlusion):
        n = len(quads.value)
        positions.append(quads.corners.reshape(-1, 3))
        normals.append(np.tile(quads.normal, (n * 4, 1)))
        colors.append((linear[quads.value - 1][:, None] * _AO_LEVELS[quads.shade][..., None]).reshape(-1, 3))
        # Split along the diagonal that keeps the shading gradient symmetrical.
        s = quads.shade
        flip = s[:, 0] + s[:, 2] > s[:, 1] + s[:, 3]
        split = np.where(flip[:, None], [1, 2, 3, 1, 3, 0], [0, 1, 2, 0, 2, 3])
        triangles.append((split + base + np.arange(n)[:, None] * 4).reshape(-1, 3))
        base += n * 4
    return MeshData(
        np.concatenate(positions).astype(np.float64),
        np.concatenate(normals).astype(np.float64),
        np.concatenate(colors),
        np.concatenate(triangles),
    )


def count_faces(solid: B) -> int:
    return sum(len(_exposed(solid, normal)) for normal, _, _ in DIRECTIONS)


def _bevel_template() -> tuple[list[tuple[int, int, I]], list[tuple[tuple[int, int, int], I]]]:
    """Edge strips (face, face, 2 triangles) and corner triangles over the 24 inset face vertices."""
    points = np.array(
        [
            0.5 * n + 0.4 * ((2 * cu - 1) * u + (2 * cv - 1) * v)
            for n, u, v in DIRECTIONS
            for cu, cv in _CORNERS
        ]
    )
    cube_corner = [tuple(p) for p in np.sign(points).astype(int)]

    def oriented(a: int, b: int, c: int) -> list[int]:
        outward = points[[a, b, c]].mean(0) @ np.cross(points[b] - points[a], points[c] - points[a])
        return [a, b, c] if outward > 0 else [a, c, b]

    strips = []
    for f in range(6):
        for g in range(f + 1, 6):
            shared = [
                (i, j)
                for i in range(4 * f, 4 * f + 4)
                for j in range(4 * g, 4 * g + 4)
                if cube_corner[i] == cube_corner[j]
            ]
            if len(shared) == 2:
                (a, b), (c, d) = shared
                strips.append((f, g, np.array([oriented(a, b, c), oriented(b, d, c)])))
    tips = []
    for corner in sorted(set(cube_corner)):
        a, b, c = (i for i in range(24) if cube_corner[i] == corner)
        tips.append(((a // 4, b // 4, c // 4), np.array([oriented(a, b, c)])))
    return strips, tips


_STRIPS, _TIPS = _bevel_template()


def build_beveled_mesh(
    color: I, occupied: B, palette: NDArray[np.uint8], bevel: float, *, occlusion: bool
) -> MeshData:
    """One rounded cube per visible voxel. Vertices keep the normal of their face, which makes the
    narrow strips between faces shade like a smooth fillet."""
    solid = color > 0
    visible = np.zeros((*solid.shape, 6), dtype=bool)
    shade = np.zeros((*solid.shape, 24), dtype=np.float64)
    shade[...] = 0.55 if occlusion else 1.0
    offsets = np.zeros((24, 3))
    normals = np.zeros((24, 3))
    for f, (normal, u, v) in enumerate(DIRECTIONS):
        voxels = _exposed(solid, normal)
        x, y, z = voxels.T
        visible[x, y, z, f] = True
        if occlusion and len(voxels):
            levels = _AO_LEVELS[_corner_shade(occupied, voxels, normal, u, v)]
            for c in range(4):
                shade[x, y, z, 4 * f + c] = levels[:, c]
        for c, (cu, cv) in enumerate(_CORNERS):
            offsets[4 * f + c] = 0.5 * normal + (0.5 - bevel) * ((2 * cu - 1) * u + (2 * cv - 1) * v)
            normals[4 * f + c] = normal
    cubes = np.argwhere(visible.any(-1))
    x, y, z = cubes.T
    shown = visible[x, y, z]
    linear = srgb_to_linear(palette / 255.0)[color[x, y, z] - 1]
    positions = (cubes[:, None] + 0.5 + offsets[None]).reshape(-1, 3)
    colors = (linear[:, None] * shade[x, y, z][..., None]).reshape(-1, 3)

    groups: list[tuple[B, I]] = [(shown[:, f], 4 * f + np.array([[0, 1, 2], [0, 2, 3]])) for f in range(6)]
    groups += [(shown[:, f] | shown[:, g], tri) for f, g, tri in _STRIPS]
    groups += [(shown[:, list(faces)].any(1), tri) for faces, tri in _TIPS]
    triangles = np.concatenate(
        [(np.flatnonzero(use)[:, None, None] * 24 + tri[None]).reshape(-1, 3) for use, tri in groups]
    )
    used, compact = np.unique(triangles, return_inverse=True)
    return MeshData(
        positions[used], np.tile(normals, (len(cubes), 1))[used], colors[used], compact.reshape(-1, 3)
    )
