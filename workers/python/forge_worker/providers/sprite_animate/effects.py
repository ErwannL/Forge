"""Effects drawn around the sprite. Hard-edged on the pixel grid for pixel art, antialiased otherwise."""

from __future__ import annotations

import colorsys
import math

import numpy as np

from .pose import Effect, Pose
from .prepare import U8, B, F, Sprite
from .render import Canvas

Colour = tuple[int, int, int]
SHADOW_ALPHA = 90


class _Layer:
    """Premultiplied accumulation buffer, `k` samples per pixel. Nothing is allocated until painted."""

    def __init__(self, canvas: Canvas, k: int, x: F, y: F) -> None:
        self.canvas, self.k, self.x, self.y = canvas, k, x, y
        self.data: F | None = None

    def paint(self, where: B, colour: Colour, alpha: float = 1.0) -> None:
        if self.data is None:
            self.data = np.zeros((*self.x.shape, 4))
        self.data[where] = np.array([*(c / 255 * alpha for c in colour), alpha])

    def around(self, x: float, y: float, reach: float) -> _Layer:
        """The part of the buffer within `reach` of a point: small shapes need not scan the whole frame."""
        if self.data is None:
            self.data = np.zeros((*self.x.shape, 4))
        k, c = self.k, self.canvas
        rows = slice(max(0, int((y - reach - c.top) * k)), max(0, int((y + reach - c.top) * k) + 2))
        cols = slice(max(0, int((x - reach - c.left) * k)), max(0, int((x + reach - c.left) * k) + 2))
        part = _Layer(c, k, self.x[rows, cols], self.y[rows, cols])
        part.data = self.data[rows, cols]
        return part

    def resolve(self) -> F | None:
        if self.data is None:
            return None
        shape = (self.canvas.height, self.k, self.canvas.width, self.k, 4)
        return np.asarray(self.data.reshape(shape).mean(axis=(1, 3)), dtype=np.float64)


class EffectPainter:
    def __init__(self, sprite: Sprite, forward: int, centre_x: float, seed: int) -> None:
        self.sprite = sprite
        self.forward = forward
        self.centre_x = centre_x
        self.seed = seed
        self.samples = 1 if sprite.pixel else 2
        self.accent = _accent(sprite)
        self._noise: tuple[Canvas, F] | None = None
        self._grid: tuple[Canvas, F, F] | None = None

    # --- Bounds --------------------------------------------------------------------------------------

    def reach(self, effect: Effect) -> tuple[float, float, float, float]:
        """Rectangle (sprite space) an effect may draw in."""
        w, h, f = float(self.sprite.width), float(self.sprite.height), self.forward
        cx = self.centre_x
        if effect.name == "slash":
            x, y, r = self._slash_disc()
            return min(x - 0.35 * f * r, x + f * r), y - r, max(x - 0.35 * f * r, x + f * r), y + r
        if effect.name in ("dust", "land"):
            return cx - 0.72 * w, 0.75 * h, cx + 0.72 * w, h
        if effect.name == "glow":
            x, y, r = self._glow_disc()
            return min(x, x + f * 0.5 * h) - 2 * r, y - 2 * r, max(x, x + f * 0.5 * h) + 2 * r, y + 2 * r
        return -0.12 * w, -0.12 * h, 1.12 * w, h

    # --- Drawing -------------------------------------------------------------------------------------

    def finish(self, frame: U8, pose: Pose, canvas: Canvas, *, effects: bool, shadow: bool) -> U8:
        """Applies dissolve and flash to the sprite, then stacks shadow, sprite and effects."""
        out = frame.astype(np.float64) / 255
        embers = None
        if pose.visible < 1:
            out, embers = self._dissolve(out, pose.visible, canvas)
        if effects and pose.flash > 0:
            tint = np.array([1.0, 1.0, 1.0])
            out[..., :3] += (tint - out[..., :3]) * pose.flash
        out[..., :3] *= out[..., 3:4]
        under, over = self._layer(canvas), self._layer(canvas)
        if shadow:
            self._shadow(under, frame, pose)
        if effects:
            for effect in pose.effects:
                behind = effect.name in ("dust",)
                getattr(self, f"_{effect.name}")(under if behind else over, effect.progress)
            if embers is not None and embers.any():
                self._embers(over, embers, pose.visible)
        for buffer, below in ((under.resolve(), True), (over.resolve(), False)):
            if buffer is None:
                continue
            top, base = (out, buffer) if below else (buffer, out)
            out = top + base * (1 - top[..., 3:4])
        alpha = out[..., 3:4]
        rgb = np.divide(out[..., :3], alpha, out=np.zeros_like(out[..., :3]), where=alpha > 1e-3)
        result: U8 = np.clip(np.concatenate([rgb, alpha], axis=-1) * 255 + 0.5, 0, 255).astype(np.uint8)
        result[result[..., 3] == 0] = 0
        return result

    def _layer(self, canvas: Canvas) -> _Layer:
        if self._grid is None or self._grid[0] != canvas:
            k = self.samples
            ys, xs = np.mgrid[0 : canvas.height * k, 0 : canvas.width * k]
            self._grid = canvas, (xs + 0.5) / k + canvas.left, (ys + 0.5) / k + canvas.top
        return _Layer(canvas, self.samples, self._grid[1], self._grid[2])

    def _shadow(self, layer: _Layer, frame: U8, pose: Pose) -> None:
        solid = np.flatnonzero((frame[..., 3] > 127).any(axis=0))
        if not solid.size:
            return
        rows = np.flatnonzero((frame[..., 3] > 127).any(axis=1))
        low = rows[-1] + 1 + layer.canvas.top
        high = max(0.0, self.sprite.height - low) / self.sprite.height
        centre = (solid[0] + solid[-1] + 1) / 2 + layer.canvas.left
        half = 0.5 * min(float(np.ptp(solid)) + 1, 1.25 * self.sprite.width) * max(0.45, 1 - 0.7 * high)
        thick = max(1.0, 0.13 * half + 0.012 * self.sprite.height)
        oval = ((layer.x - centre) / half) ** 2 + (
            (layer.y - self.sprite.height + 0.25 * thick) / thick
        ) ** 2 < 1
        layer.paint(oval, (12, 10, 24), SHADOW_ALPHA / 255 * max(0.0, min(1.0, 2 * pose.visible)))

    def _slash_disc(self) -> tuple[float, float, float]:
        h, w = float(self.sprite.height), float(self.sprite.width)
        r = 0.52 * max(h, 0.8 * w)
        return self.centre_x + self.forward * 0.3 * w, 0.52 * h, r

    def _slash(self, layer: _Layer, progress: float) -> None:
        cx, cy, r = self._slash_disc()
        dx, dy = (layer.x - cx) * self.forward, layer.y - cy
        angle = np.degrees(np.arctan2(dy, dx))
        radius = np.hypot(dx, dy)
        start = -100 + 95 * max(0.0, progress - 0.25) / 0.75
        end = -100 + 190 * min(1.0, 0.45 + 1.6 * progress)
        u = np.clip((angle - start) / max(1.0, end - start), 0.0, 1.0)
        inside = (angle > start) & (angle < end)
        # Thin tail, thick head: a crescent.
        width = r * 0.34 * (1 - 0.75 * progress) * np.sin(np.pi * u**1.6) ** 0.8
        band = inside & (radius < r) & (radius > r - width)
        layer.paint(band, self.accent)
        layer.paint(band & (radius > r - 0.62 * width) & (radius < r - 0.12 * width), (255, 255, 255))

    def _puffs(self, layer: _Layer, progress: float, sides: tuple[int, ...], start: float) -> None:
        rng = np.random.default_rng([self.seed, len(sides)])
        h, w = self.sprite.height, self.sprite.width
        size = max(1.3, 0.065 * min(h, 1.4 * w))
        puffs = []
        for side in sides:
            for n in range(4):
                speed, up, scale, delay = rng.uniform((0.5, 0.2, 0.6, 0.0), (1.0, 1.0, 1.15, 0.2))
                age = progress - delay
                if age < 0:
                    continue
                radius = size * scale * min(1.0, 0.6 + 2 * age) * (1 - age) ** 0.7
                x = self.centre_x + side * w * (start + 0.34 * speed * (1 - (1 - age) ** 2) + 0.03 * n)
                y = h - radius * 0.8 - up * age * 0.12 * h
                puffs.append((x, y, radius))
        for offset, shade in ((0.0, (178, 164, 150)), (-0.22, (232, 224, 212))):
            for x, y, radius in puffs:
                if radius > 0.45:
                    r = radius * (1 + offset)
                    near = layer.around(x, y, 1.5 * radius)
                    disc = (near.x - x - offset * radius * 0.6) ** 2 + (near.y - y - offset * radius) ** 2
                    near.paint(disc < r * r, shade)

    def _dust(self, layer: _Layer, progress: float) -> None:
        self._puffs(layer, progress, (-self.forward,), 0.10)

    def _land(self, layer: _Layer, progress: float) -> None:
        self._puffs(layer, progress, (-1, 1), 0.24)

    def _star(self, layer: _Layer, x: float, y: float, size: float, colour: Colour) -> None:
        if self.sprite.pixel:
            x, y = math.floor(x) + 0.5, math.floor(y) + 0.5
        layer = layer.around(x, y, size + 1)
        dx, dy = np.abs(layer.x - x), np.abs(layer.y - y)
        # Astroid: four thin points around a bright centre.
        reach = max(size, 0.4)
        layer.paint(np.sqrt(dx) + np.sqrt(dy) < math.sqrt(reach + 0.1), colour)
        layer.paint(np.hypot(dx, dy) < 0.32 * reach, (255, 255, 255))

    def _sparkles(self, layer: _Layer, progress: float) -> None:
        rng = np.random.default_rng([self.seed, 7])
        h, w = self.sprite.height, self.sprite.width
        size = max(2.0, 0.055 * max(h, w))
        for n in range(8):
            angle, distance, born, scale = rng.uniform((0, 0.42, 0, 0.6), (1, 0.56, 1, 1.15))
            turn = math.tau * (n + 0.7 * angle) / 8
            life = (progress - born) % 1.0 / 0.45
            if life < 1:
                x = w / 2 + math.cos(turn) * distance * w
                y = 0.45 * h + math.sin(turn) * distance * 0.95 * h - 0.05 * h * life
                self._star(layer, x, y, size * scale * math.sin(math.pi * life), self.accent)

    def _glow_disc(self) -> tuple[float, float, float]:
        h, w = float(self.sprite.height), float(self.sprite.width)
        return self.centre_x + self.forward * (0.5 * w + 0.08 * h), 0.42 * h, max(2.0, 0.11 * h)

    def _glow(self, layer: _Layer, progress: float) -> None:
        x, y, size = self._glow_disc()
        rng = np.random.default_rng([self.seed, 11])
        shot = max(0.0, (progress - 0.6) / 0.4)
        radius = size * (min(1.0, 0.25 + 1.4 * progress) if not shot else 1.15 * (1 - shot) ** 0.5)
        x += self.forward * 0.5 * self.sprite.height * shot
        if not shot:
            for n in range(6):
                phase, offset = rng.uniform(0, 1, 2)
                pull = (progress * 2.2 + phase) % 1.0
                turn = math.tau * (n + offset) / 6
                away = 2.0 * size * (1 - pull)
                self._star(
                    layer, x + math.cos(turn) * away, y + math.sin(turn) * away, 0.2 * size, self.accent
                )
        for scale, colour in ((1.0, self.accent), (0.72, _mix(self.accent, 0.55)), (0.42, (255, 255, 255))):
            stretch = 1 + 0.9 * shot
            oval = ((layer.x - x) / stretch) ** 2 + (layer.y - y) ** 2 < (radius * scale) ** 2
            layer.paint(oval, colour)

    # --- Dissolve ------------------------------------------------------------------------------------

    def _field(self, canvas: Canvas) -> F:
        """Value in 0..1 deciding when each pixel disappears: clumpy noise, top first."""
        if self._noise is None or self._noise[0] != canvas:
            rng = np.random.default_rng([self.seed, 3])
            block = 1 if self.sprite.pixel else max(1, round(self.sprite.height / 90))
            shape = (canvas.height // block + 2, canvas.width // block + 2)
            fine, coarse = rng.random(shape), rng.random((shape[0] // 3 + 2, shape[1] // 3 + 2))
            big = coarse.repeat(3, 0).repeat(3, 1)[: shape[0], : shape[1]]
            noise = (0.45 * fine + 0.55 * big).repeat(block, 0).repeat(block, 1)
            rows = (np.arange(canvas.height) + canvas.top) / self.sprite.height
            field = 0.5 * noise[: canvas.height, : canvas.width] + 0.5 * np.clip(rows, 0, 1)[:, None]
            low, high = float(field.min()), float(field.max())
            self._noise = canvas, (field - low) / max(1e-6, high - low)
        return self._noise[1]

    def _dissolve(self, image: F, visible: float, canvas: Canvas) -> tuple[F, B]:
        field = self._field(canvas)
        limit = 1 - visible
        solid = image[..., 3] > 0
        edge = solid & (field >= limit) & (field < limit + 0.09)
        image = image.copy()
        image[edge, :3] = np.array(_mix(self.accent, 0.45)) / 255
        gone = solid & (field < limit) & (field > limit - 0.16)
        image[field < limit] = 0
        return image, gone

    def _embers(self, layer: _Layer, gone: B, visible: float) -> None:
        """A few of the pixels that have just vanished rise as sparks."""
        rng = np.random.default_rng([self.seed, 5])
        ys, xs = np.nonzero(gone)
        count = min(len(xs), 14)
        size = max(1.0, self.sprite.height / 90)
        for n in rng.permutation(len(xs))[:count]:
            rise = rng.uniform(0.02, 0.14) * self.sprite.height
            x = math.floor(xs[n] + layer.canvas.left + rng.uniform(-1, 1) * size)
            y = math.floor(ys[n] + layer.canvas.top - rise)
            near = layer.around(x, y, size + 1)
            box = (np.abs(near.x - x - 0.5) < 0.5 * size) & (np.abs(near.y - y - 0.5) < 0.5 * size)
            near.paint(box, self.accent if n % 2 else _mix(self.accent, 0.6))


def _mix(colour: Colour, white: float) -> Colour:
    r, g, b = (round(c + (255 - c) * white) for c in colour)
    return r, g, b


def _accent(sprite: Sprite) -> Colour:
    """Bright, saturated version of the most characteristic hue of the sprite."""
    pixels = sprite.rgba[sprite.mask][:, :3].astype(np.float64) / 255
    pixels = pixels[:: max(1, len(pixels) // 4000)]
    high, low = pixels.max(axis=1), pixels.min(axis=1)
    weight = (high - low) * high
    if float(weight.max(initial=0)) < 0.12:
        return 120, 205, 255
    votes: dict[int, float] = {}
    hues = [colorsys.rgb_to_hsv(*p)[0] for p in pixels]
    for hue, w in zip(hues, weight, strict=True):
        votes[int(hue * 12) % 12] = votes.get(int(hue * 12) % 12, 0.0) + float(w)
    best = max(votes, key=lambda k: votes[k])
    r, g, b = colorsys.hsv_to_rgb((best + 0.5) / 12, 0.55, 1.0)
    return round(r * 255), round(g * 255), round(b * 255)
