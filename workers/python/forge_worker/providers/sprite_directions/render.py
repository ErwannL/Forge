"""From surface points to clean pixel art: each output pixel takes the colour that dominates it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from ..cutout import oklab_to_srgb, srgb_to_oklab
from .figure import F, Figure, I, posed

U8 = NDArray[np.uint8]

#: Depth samples per output pixel side.
_SUB = 4
#: Tones of every colour: shade, base, light.
_TONES = 3
_LIGHT = np.array([-0.45, 0.62, 0.64])
_CROSS = ndimage.generate_binary_structure(2, 1)


@dataclass(frozen=True)
class Frame:
    """Canvas in output pixels; (`cx`, `ground`) is where the pivot of the figure falls."""

    width: int
    height: int
    cx: float
    ground: float


def frame_for(figure: Figure, pitch: float) -> Frame:
    """The same canvas for all directions, so that the subject does not jump when it turns."""
    half = int(np.ceil(figure.radius * 1.12)) + 2
    above = figure.height * np.cos(pitch) * 1.1 + figure.radius * np.sin(pitch)
    below = figure.radius * np.sin(pitch)
    top, bottom = int(np.ceil(above)) + 2, int(np.ceil(below)) + 2
    return Frame(2 * half, top + bottom, float(half), float(top))


class Painter:
    def __init__(self, figure: Figure, palette: U8, *, pitch: float, shading: float, ink: U8 | None) -> None:
        self.figure = figure
        self.pitch = pitch
        self.frame = frame_for(figure, pitch)
        self.shading = shading
        self.ink = ink
        lab = srgb_to_oklab(palette).astype(np.float64)
        ramp = np.repeat(lab[:, None], _TONES, axis=1)
        # Shades drift towards blue, lights towards yellow, as pixel artists draw them.
        ramp[:, 0] = ramp[:, 0] * (1 - 0.2 * shading, 0.97, 0.97) + np.array([0.0, 0.002, -0.022]) * shading
        ramp[:, 2] = ramp[:, 2] * (1 - 0.03 * shading, 1, 1) + np.array([0.055, 0.0, 0.01]) * shading
        self.ramp = oklab_to_srgb(ramp.reshape(-1, 3))
        counts = np.bincount(figure.color, minlength=len(palette)) / max(1, len(figure.color))
        #: Small accents (eyes, buckles) must survive the vote.
        self.weight = 1.0 + 0.9 * np.exp(-counts / 0.012)

    def paint(self, yaw: float, animation: str, phase: float) -> U8:
        points, normals, faces = posed(self.figure, animation, phase)
        c, s = np.cos(yaw), np.sin(yaw)
        turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        c, s = np.cos(self.pitch), np.sin(self.pitch)
        view = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]) @ turn
        front = np.flatnonzero(faces @ view[2] > 1e-6)
        placed = points[front] @ view.T
        frame = self.frame
        # Seen square on, the resting silhouette starts on a pixel boundary: no half-covered column.
        square = turn[0] if abs(np.sin(2 * yaw)) < 1e-6 else np.array([1.0, 0.0, 0.0])
        left = frame.cx + float((self.figure.points @ square).min())
        snap = round(left) - left
        columns = np.floor((frame.cx + snap + placed[:, 0]) * _SUB + 1e-6).astype(np.int64)
        rows = np.floor((frame.ground - placed[:, 1]) * _SUB - 1e-6).astype(np.int64)
        width, height = frame.width * _SUB, frame.height * _SUB
        inside = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
        front, placed = front[inside], placed[inside]
        cell = rows[inside] * width + columns[inside]
        order = np.argsort(placed[:, 2], kind="stable")
        nearest = np.full(width * height, -1, dtype=np.int64)
        nearest[cell[order]] = order  # The last write, the closest point, wins.
        hit = nearest >= 0
        chosen = front[nearest[hit]]
        color = np.full(width * height, -1, dtype=np.int64)
        color[hit] = self.figure.color[chosen]
        light = np.zeros(width * height)
        # Light turns with the camera: every direction is lit alike.
        light[hit] = normals[chosen] @ turn.T @ (_LIGHT / np.linalg.norm(_LIGHT))
        return self._vote(color.reshape(height, width), light.reshape(height, width))

    def _vote(self, color: I, light: F) -> U8:
        height, width = self.frame.height, self.frame.width

        def blocks(values: NDArray[np.generic]) -> NDArray[np.generic]:
            split = values.reshape(height, _SUB, width, _SUB)
            return split.transpose(0, 2, 1, 3).reshape(height * width, _SUB * _SUB)

        samples = blocks(color).astype(np.int64)
        covered = samples >= 0
        solid = covered.mean(axis=1) >= 0.45
        score = np.zeros((height * width, len(self.weight)))
        rows = np.broadcast_to(np.arange(height * width)[:, None], samples.shape)
        np.add.at(score, (rows[covered], samples[covered]), self.weight[samples[covered]])
        winner = score.argmax(axis=1)
        glow = blocks(light).astype(np.float64).sum(axis=1) / np.maximum(covered.sum(axis=1), 1)
        glow = _even(glow.reshape(height, width), solid.reshape(height, width)).ravel()
        tone = (
            np.where(glow < 0.16, 0, np.where(glow > 0.9, 2, 1)) if self.shading > 0 else np.ones(len(glow))
        )
        out = np.zeros((height * width, 4), dtype=np.uint8)
        out[solid, :3] = self.ramp[winner[solid] * _TONES + tone[solid].astype(np.int64)]
        out[solid, 3] = 255
        picture = out.reshape(height, width, 4)
        return picture if self.ink is None else _outlined(picture, self.ink)


def _even(values: F, mask: NDArray[np.bool_]) -> F:
    """Blur inside the silhouette, so that tones form clean patches instead of noise."""
    weight = ndimage.gaussian_filter(mask.astype(np.float64), 0.8)
    return np.asarray(ndimage.gaussian_filter(values * mask, 0.8) / np.maximum(weight, 1e-6))


def _outlined(picture: U8, ink: U8) -> U8:
    solid = picture[..., 3] > 0
    border = ndimage.binary_dilation(solid, _CROSS) & ~solid
    picture[border, :3], picture[border, 3] = ink, 255
    return picture
