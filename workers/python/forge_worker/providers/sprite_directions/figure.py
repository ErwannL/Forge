"""The voxel figure behind the sprite, as a cloud of coloured surface points that limbs can move."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from ..voxelize.anatomy import ARM_LEFT, ARM_RIGHT, HEAD, LEG_LEFT, LEG_RIGHT, TORSO
from ..voxelize.depth import Volume

F = NDArray[np.float64]
I = NDArray[np.int64]  # noqa: E741
B = NDArray[np.bool_]

#: Samples along the side of a voxel face: dense enough to leave no gap once turned and magnified.
_PER_SIDE = 8
_FACES = ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1))
#: Largest leg swing of a walk, in degrees.
_STRIDE = 34.0
#: Share of the depth lost at the sides of a rounded part.
_TAPER = 0.5


@dataclass
class Figure:
    """Points are centred on the vertical axis of the subject, the ground at y = 0, front to +Z."""

    points: F
    #: Smooth surface normals, for shading.
    normals: F
    #: Flat normal of the voxel face, to discard what faces away.
    faces: F
    color: I
    part: I
    height: float
    radius: float
    #: Hinge of each limb (shoulder, hip).
    hinges: dict[int, F]

    @property
    def articulated(self) -> bool:
        return LEG_LEFT in self.hinges


def build_figure(volume: Volume, quarter_turn: int) -> Figure:
    """`quarter_turn` is +1 (-1) for artwork showing the subject facing right (left)."""
    solid = volume.color > 0
    if solid.shape[2] > 1:
        soft = ndimage.gaussian_filter(np.pad(solid.astype(np.float64), 3), 1.6)
        slope = [-np.gradient(soft, axis=axis)[3:-3, 3:-3, 3:-3] for axis in range(3)]
    else:
        slope = [np.zeros(solid.shape), np.zeros(solid.shape), np.ones(solid.shape)]
    ticks = (np.arange(_PER_SIDE) + 0.5) / _PER_SIDE
    u, v = (g.ravel() for g in np.meshgrid(ticks, ticks))
    padded = np.pad(solid, 1)
    points, normals, faces, where = [], [], [], []
    for axis, sign in _FACES:
        covered = np.roll(padded, -sign, axis=axis)[1:-1, 1:-1, 1:-1]
        cells = np.argwhere(solid & ~covered)
        offset = np.zeros((len(u), 3))
        offset[:, axis] = 1.0 if sign > 0 else 0.0
        offset[:, (axis + 1) % 3], offset[:, (axis + 2) % 3] = u, v
        points.append((cells[:, None, :] + offset[None]).reshape(-1, 3))
        flat = np.zeros(3)
        flat[axis] = sign
        count = len(cells) * len(u)
        faces.append(np.broadcast_to(flat, (count, 3)))
        index = np.repeat(np.ravel_multi_index(tuple(cells.T), solid.shape), len(u))
        normals.append(np.stack([s.ravel()[index] for s in slope], axis=1) + 0.03 * flat)
        where.append(index)
    everywhere, cell = np.concatenate(points), np.concatenate(where)
    colors = _calm_sides(volume)
    if quarter_turn == 0 and not volume.part.any():
        colors = _bare_back(colors)
    smooth = np.concatenate(normals)
    smooth /= np.linalg.norm(smooth, axis=1, keepdims=True)
    size = np.array(solid.shape, dtype=np.float64)
    origin = np.array([size[0] / 2, 0.0, size[2] / 2])
    hinges = {}
    for number in (ARM_LEFT, ARM_RIGHT, LEG_LEFT, LEG_RIGHT):
        voxels = np.argwhere(volume.part == number)
        if len(voxels):
            low, high = voxels.min(axis=0), voxels.max(axis=0) + 1
            reach = min(high[0] - low[0], high[1] - low[1]) / 2
            hinges[number] = np.array([(low[0] + high[0]) / 2, high[1] - reach, size[2] / 2]) - origin
    figure = Figure(
        everywhere - origin,
        smooth,
        np.concatenate(faces),
        colors.ravel()[cell] - 1,
        volume.part.ravel()[cell],
        float(size[1]),
        float(np.hypot(size[0], size[2]) / 2),
        hinges,
    )
    if figure.articulated:
        _round(figure)
    if quarter_turn:
        turn = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        turn = turn if quarter_turn > 0 else turn.T
        for name in ("points", "normals", "faces"):
            setattr(figure, name, getattr(figure, name) @ turn.T)
    return figure


def _calm_sides(volume: Volume) -> I:
    """Away from the front, shading strokes copied from the drawing would run around as stripes."""
    color = volume.color
    solid = color > 0
    behind = np.cumsum(solid[:, :, ::-1], axis=2)[:, :, ::-1] > 2
    best, winner = np.zeros(color.shape), color.copy()
    for value in np.unique(color[solid]):
        share = ndimage.uniform_filter((color == value).astype(np.float64), (3, 5, 3))
        better = share > best
        best[better], winner[better] = share[better], value
    return np.where(solid & behind, winner, color)


def _bare_back(color: I) -> I:
    """Beards, buttons and stripes belong to the front: behind, each row only keeps its edge colours."""
    out = color.copy()
    behind = np.arange(color.shape[2]) < color.shape[2] // 2
    for y in range(color.shape[1]):
        columns = np.flatnonzero((color[:, y] > 0).any(axis=1))
        if len(columns) < 5:
            continue
        reach = max(1, len(columns) // 6)
        sides = color[np.r_[columns[:reach], columns[-reach:]], y]
        usual = np.bincount(sides[sides > 0], minlength=int(color.max()) + 1)
        strange = (color[:, y] > 0) & behind & (usual[color[:, y]] == 0)
        out[:, y][strange] = usual.argmax()
    return out


def _round(figure: Figure) -> None:
    """Gives heads and bodies an oval section. The front view does not change, only the depth does."""
    x, z = figure.points[:, 0], figure.points[:, 2]
    row = np.clip(figure.points[:, 1], 0, figure.height - 0.5).astype(np.int64)
    group = figure.part * int(figure.height) + row
    count = int(group.max()) + 1
    low, high = np.full(count, 1e6), np.full(count, -1e6)
    np.minimum.at(low, group, x)
    np.maximum.at(high, group, x)
    half = np.maximum((high - low)[group] / 2, 0.5)
    across = np.clip((x - (low + high)[group] / 2) / half, -1, 1)
    facing = figure.faces[:, 2] != 0
    slope = 4 * _TAPER * across**3 * np.abs(z) / half
    figure.faces = figure.faces.copy()
    figure.faces[facing, 0] = slope[facing]
    figure.points[:, 2] = z * (1 - _TAPER * across**4)


def posed(figure: Figure, animation: str, phase: float) -> tuple[F, F, F]:
    """Points, normals and face normals at `phase` (0..1) of a looping animation."""
    points, normals, faces = figure.points, figure.normals, figure.faces
    if animation == "none":
        return points, normals, faces
    wave = float(np.sin(2 * np.pi * phase))
    points = points.copy()
    if animation == "idle":
        # Breathing: everything above the knees settles a little, and the arms follow.
        above = np.clip(points[:, 1] / (0.4 * figure.height), 0, 1)
        points[:, 1] -= above * 0.022 * figure.height * (0.5 - 0.5 * np.cos(2 * np.pi * phase))
        return points, normals, faces
    if not figure.articulated:
        # Without legs to move, the subject hops and leans.
        points[:, 1] *= 1 - 0.07 * np.cos(4 * np.pi * phase)
        points[:, 1] += 0.09 * figure.height * abs(wave)
        points[:, 0] += 0.05 * points[:, 1] * wave
        return points, normals, faces
    normals, faces = normals.copy(), faces.copy()
    swings = {LEG_LEFT: 1.0, LEG_RIGHT: -1.0, ARM_LEFT: -0.75, ARM_RIGHT: 0.75}
    for number, share in swings.items():
        if number not in figure.hinges:
            continue
        chosen = figure.part == number
        turn = _about_x(np.radians(_STRIDE) * share * wave)
        hinge = figure.hinges[number]
        points[chosen] = (points[chosen] - hinge) @ turn.T + hinge
        normals[chosen] = normals[chosen] @ turn.T
        faces[chosen] = faces[chosen] @ turn.T
    # The body is highest when the legs pass each other, and the head follows a little late.
    dip = 0.035 * figure.height * abs(wave)
    upper = (figure.part == TORSO) | (figure.part == ARM_LEFT) | (figure.part == ARM_RIGHT)
    points[upper | (figure.part == HEAD), 1] -= dip
    # Bent legs do not go through the floor.
    legs = (figure.part == LEG_LEFT) | (figure.part == LEG_RIGHT)
    points[legs, 1] = np.maximum(points[legs, 1], 0.0)
    return points, normals, faces


def _about_x(angle: float) -> F:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
