"""Supersampled forward renderer. Pixel art is resolved by a majority vote between palette colours, so a
deformed sprite never gets blended or semi-transparent pixels; illustrations are averaged instead."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .anatomy import Anatomy
from .pose import Pose
from .prepare import U8, B, F, I, Sprite, luminance
from .rig import Points, Rig

F32 = NDArray[np.float32]
I32 = NDArray[np.int32]
Window = tuple[slice, slice]


@dataclass(frozen=True)
class Canvas:
    """Common frame rectangle, in sprite coordinates."""

    left: int
    top: int
    width: int
    height: int


def _scale2x(index: I) -> I:
    """EPX: doubles pixel art while keeping diagonals sharp, without creating colours."""
    p = np.pad(index, 1)
    up, down, left, right = p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]
    out = index.repeat(2, 0).repeat(2, 1)
    clear = (up != down) & (left != right)
    out[::2, ::2] = np.where(clear & (left == up), left, index)
    out[::2, 1::2] = np.where(clear & (up == right), right, index)
    out[1::2, ::2] = np.where(clear & (left == down), left, index)
    out[1::2, 1::2] = np.where(clear & (down == right), right, index)
    return out


class Renderer:
    def __init__(self, sprite: Sprite, anatomy: Anatomy) -> None:
        self.sprite = sprite
        side = max(sprite.width, sprite.height)
        self.colours: F32 = np.zeros((0, 4), np.float32)
        if sprite.pixel:
            doublings = 3 if side <= 128 else 2
            index = sprite.index
            for _ in range(doublings):
                index = _scale2x(index)
            self.factor = 2**doublings
            self.index = index.ravel()
            occupied: B = index > 0
            self._darker = _darker_palette(sprite.palette)
            lum = luminance(sprite.palette.astype(np.float64))
            # Contour lines are one pixel wide: without a bonus they would lose votes and break up.
            weights: F = np.where(lum < min(60.0, 0.6 * float(np.median(lum))), 1.35, 1.0)
            self._votes = np.concatenate([[1.0], weights])
        else:
            self.factor = 3 if side <= 256 else 2
            image = Image.fromarray(sprite.rgba).convert("RGBa")
            size = (sprite.width * self.factor, sprite.height * self.factor)
            resized = np.asarray(image.resize(size, Image.Resampling.BICUBIC))
            big: F32 = (resized / 255).astype(np.float32)
            self.colours = big.reshape(-1, 4)
            occupied = np.asarray(big[..., 3] > 0.02, dtype=np.bool_)
        self.rig = Rig(sprite, anatomy, occupied, self.factor)
        self._outline = Rig(sprite, anatomy, sprite.mask, 1)

    def bounds(self, poses: Sequence[Pose]) -> tuple[float, float, float, float]:
        """Extent of all the poses, measured on a cheap one-sample-per-pixel rig."""
        box = [np.inf, np.inf, -np.inf, -np.inf]
        for pose in poses:
            for layer in self._outline.deform(pose):
                if layer.x.size:
                    box[0] = min(box[0], float(layer.x.min()) - 0.5)
                    box[1] = min(box[1], float(layer.y.min()) - 0.5)
                    box[2] = max(box[2], float(layer.x.max()) + 0.5)
                    box[3] = max(box[3], float(layer.y.max()) + 0.5)
        return box[0], box[1], box[2], box[3]

    def render(self, pose: Pose, canvas: Canvas) -> U8:
        """RGBA frame of the sprite alone, before any effect."""
        layers = self.rig.deform(pose)
        if self.sprite.pixel:
            return self._render_pixels(layers, canvas)
        return self._render_smooth(layers, canvas)

    def _splat(self, layer: Points, canvas: Canvas) -> tuple[Window, I32]:
        """Rectangle covered by the layer and the source sample seen at each place, -1 for none."""
        k = self.factor
        xi = ((layer.x - canvas.left) * k + 1e-6).astype(np.int64)
        yi = ((layer.y - canvas.top) * k + 1e-6).astype(np.int64)
        ok = (xi >= 0) & (yi >= 0) & (xi < canvas.width * k) & (yi < canvas.height * k)
        if not ok.all():
            xi, yi, source = xi[ok], yi[ok], layer.source[ok]
        else:
            source = layer.source
        if not source.size:
            return (slice(0, 0), slice(0, 0)), np.zeros((0, 0), np.int32)
        left, top = int(xi.min()), int(yi.min())
        cols, rows = int(xi.max()) - left + 1, int(yi.max()) - top + 1
        grid: I32 = np.full((rows, cols), -1, dtype=np.int32)
        grid[yi - top, xi - left] = source
        # Stretched areas leave one-sample cracks; two passes close them.
        for _ in range(2):
            for low, middle, high in (
                (grid[:-2], grid[1:-1], grid[2:]),
                (grid[:, :-2], grid[:, 1:-1], grid[:, 2:]),
            ):
                np.copyto(middle, low.copy(), where=(middle < 0) & (low >= 0) & (high >= 0))
        return (slice(top, top + rows), slice(left, left + cols)), grid

    def _render_pixels(self, layers: list[Points], canvas: Canvas) -> U8:
        k = self.factor
        label = np.zeros((canvas.height * k, canvas.width * k), dtype=np.int64)
        for layer in layers:
            window, grid = self._splat(layer, canvas)
            hit = grid >= 0
            colour = self.index[grid[hit]]
            label[window][hit] = self._darker[colour] if layer.dark else colour
        out = np.zeros((canvas.height, canvas.width, 4), dtype=np.uint8)
        # Strips keep the vote table small whatever the size of the sprite and of its palette.
        for row in range(0, canvas.height, 32):
            out[row : row + 32] = self._vote(label[row * k : (row + 32) * k])
        return out

    def _vote(self, label: I) -> U8:
        """Resolves supersampled palette labels: the most frequent colour of each pixel wins."""
        k, count = self.factor, len(self._votes)
        height, width = label.shape[0] // k, label.shape[1] // k
        cells = np.arange(height * width).reshape(height, width).repeat(k, 0).repeat(k, 1)
        votes = np.bincount((cells * count + label).ravel(), minlength=height * width * count)
        table = votes.reshape(-1, count).astype(np.float64)
        empty = table[:, 0] * 2 > k * k
        winner = np.argmax(table[:, 1:] * self._votes[1:], axis=1)
        out = np.zeros((height * width, 4), dtype=np.uint8)
        out[~empty, :3] = self.sprite.palette[winner[~empty]]
        out[~empty, 3] = 255
        return out.reshape(height, width, 4)

    def _render_smooth(self, layers: list[Points], canvas: Canvas) -> U8:
        k = self.factor
        image = np.zeros((canvas.height * k, canvas.width * k, 4), dtype=np.float32)
        for layer in layers:
            window, grid = self._splat(layer, canvas)
            hit = grid >= 0
            colour = self.colours[grid[hit]]
            if layer.dark:
                colour = colour * np.array([0.72, 0.72, 0.78, 1.0], dtype=np.float32)
            image[window][hit] = colour + image[window][hit] * (1 - colour[:, 3:4])
        small = image.reshape(canvas.height, k, canvas.width, k, 4).mean(axis=(1, 3))
        alpha = small[..., 3:4]
        rgb = np.divide(small[..., :3], alpha, out=np.zeros_like(small[..., :3]), where=alpha > 1e-3)
        out: F = np.clip(np.concatenate([rgb, alpha], axis=-1) * 255 + 0.5, 0, 255)
        return out.astype(np.uint8)


def _darker_palette(palette: U8) -> I:
    """For every label, the palette colour closest to its shaded version (labels are palette index + 1)."""
    colours = palette.astype(np.float64)
    lum = luminance(colours)
    table = np.arange(len(palette) + 1)
    for i, colour in enumerate(colours):
        target = colour * np.array([0.68, 0.68, 0.76])
        distance = ((colours - target) ** 2).sum(axis=1)
        distance[lum >= lum[i]] = np.inf
        best = int(distance.argmin())
        # Better keep the colour than jump to an unrelated hue.
        if distance[best] < 55.0**2:
            table[i + 1] = best + 1
    return table
