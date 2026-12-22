"""Derived maps: normals, ambient occlusion, colour grading and stylisation (all periodic)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .field import Arr, blur, hexa, mix, smoothstep
from .surface import Surface


def to_linear(srgb: Arr) -> Arr:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(linear: Arr) -> Arr:
    x = np.clip(linear, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


def slopes(height: Arr) -> tuple[Arr, Arr]:
    """Periodic Scharr gradient of a height field in tile units: (dh/du, dh/dv), v pointing down."""
    n = height.shape[0]

    def smooth(a: Arr, axis: int) -> Arr:
        return np.asarray((10 * a + 3 * np.roll(a, 1, axis) + 3 * np.roll(a, -1, axis)) / 16)

    gx = smooth(np.roll(height, -1, 1) - np.roll(height, 1, 1), 0) * n / 2
    gy = smooth(np.roll(height, -1, 0) - np.roll(height, 1, 0), 1) * n / 2
    return gx, gy


def normals(height: Arr) -> Arr:
    """Unit normals with +X right, +Y up (OpenGL / glTF convention)."""
    gx, gy = slopes(height)
    inv = 1 / np.sqrt(1 + gx * gx + gy * gy)
    return np.stack([-gx * inv, gy * inv, inv], -1).astype(np.float32)


def occlusion(height: Arr) -> Arr:
    """Horizon-based ambient occlusion of a periodic height field in tile units."""
    n = height.shape[0]
    if n > 1024:
        small = occlusion(height.reshape(n // 2, 2, n // 2, 2).mean((1, 3)).astype(np.float32))
        return np.asarray(blur(small.repeat(2, 0).repeat(2, 1), 0.7 / n), np.float32)
    total = np.zeros_like(height)
    reach = sorted({max(1, round(n * r)) for r in (0.0015, 0.004, 0.009, 0.02, 0.04)})
    for k in range(8):
        dx, dy = np.cos(k * np.pi / 4), np.sin(k * np.pi / 4)
        horizon = np.zeros_like(height)
        for r in reach:
            ox, oy = round(dx * r), round(dy * r)
            distance = np.hypot(ox, oy) / n
            slope = (np.roll(height, (-oy, -ox), (0, 1)) - height) / distance
            horizon = np.maximum(horizon, slope * (1 - 0.5 * r / reach[-1]))
        total += horizon / np.sqrt(1 + horizon * horizon)
    return np.clip(1 - total / 8, 0, 1).astype(np.float32) ** 1.35


def _hue_matrix(degrees: float) -> Arr:
    a = np.radians(degrees)
    c, s = float(np.cos(a)), float(np.sin(a))
    k = (1 - c) / 3
    w = s / np.sqrt(3)
    return np.array([[c + k, k - w, k + w], [k + w, c + k, k - w], [k - w, k + w, c + k]], np.float32)


def grade(color: Arr, tint: str, strength: int, hue: int, saturation: int, brightness: int) -> Arr:
    """Colour controls; `strength`, `saturation` and `brightness` are percentages."""
    luma = color @ np.array([0.299, 0.587, 0.114], np.float32)
    if hue:
        color = np.clip(color @ _hue_matrix(hue).T, 0, 1)
    if strength:
        target = np.array(hexa(tint)[0], np.float32)
        # Normalise by the mean luminance: the tint defines the average colour, the texture its contrast.
        shade = luma / max(float(luma.mean()), 0.05)
        painted = np.where(
            shade[..., None] <= 1,
            target * shade[..., None],
            1 - (1 - target) / np.maximum(shade[..., None], 1),
        )
        color = mix(color, np.clip(painted, 0, 1), np.asarray(strength / 100))
    if saturation != 100:
        color = mix(
            (color @ np.array([0.299, 0.587, 0.114], np.float32))[..., None],
            color,
            np.asarray(saturation / 100),
        )
    if brightness != 100:
        color = np.clip(color, 1e-4, 1) ** (2 ** ((100 - brightness) / 60))
    return np.clip(color, 0, 1).astype(np.float32)


def painterly(guide: Arr, extra: list[Arr], radius: float, sharpness: float = 6.0) -> tuple[Arr, list[Arr]]:
    """Generalised Kuwahara filter on the torus: flat brush-like areas with crisp borders."""
    n = guide.shape[0]
    luma = guide @ np.array([0.299, 0.587, 0.114], np.float32)
    stack = np.concatenate([guide, *(e[..., None] for e in extra)], -1)
    mean = blur(stack, radius * 0.55)
    variance = np.maximum(blur(luma * luma, radius * 0.55) - blur(luma, radius * 0.55) ** 2, 0)
    out, total = np.zeros_like(mean), np.zeros((n, n, 1), np.float32)
    for k in range(8):
        a = (k + 0.5) * np.pi / 4
        shift = (round(np.sin(a) * radius * n), round(np.cos(a) * radius * n))
        w = 1 / (1 + 40 * np.sqrt(np.roll(variance, shift, (0, 1)))) ** sharpness
        out += np.roll(mean, shift, (0, 1)) * w[..., None]
        total += w[..., None]
    out /= total
    return out[..., :3], [out[..., 3 + i] for i in range(len(extra))]


def stylize(s: Surface, level: float) -> Surface:
    """Moves a realistic surface towards a hand-painted look; `level` in 0..1."""
    if level <= 0:
        return s
    n = s.height.shape[0]
    radius = max(1.2 / n, 0.001 + 0.0065 * level)
    metal = s.metal if s.metal is not None else np.zeros_like(s.height)
    color, (height, rough, metal) = painterly(s.color, [s.height, s.rough, metal], radius)
    amount = min(1.0, 0.35 + level)
    color = mix(s.color, color, np.asarray(amount))
    height = mix(s.height, height, np.asarray(amount))
    # Baked cues a painter would add: cool hollows, warm rims, light coming from the top left.
    crest = blur(height, 0.0015) - blur(height, 0.009)
    crest = crest / (float(crest.std()) + 1e-6)
    rim = smoothstep(0.6, 2.0, crest) * level
    hollow = smoothstep(0.4, 2.0, -crest) * level
    gx, gy = slopes(blur(height, 0.002) * s.depth)
    light = np.clip(gx * 0.6 + gy * 0.8, -1, 1) * level
    color = color * (1 + 0.28 * light)[..., None]
    color = mix(color, color * np.array([0.42, 0.42, 0.60]), 0.85 * hollow)
    color = mix(color, 1 - (1 - np.clip(color, 0, 1)) * np.array([0.62, 0.66, 0.78]), 0.8 * rim)
    gray = color.mean(-1, keepdims=True)
    color = np.clip(gray + (color - gray) * (1 + 0.35 * level), 0, 1).astype(np.float32)
    emissive = s.emissive
    if emissive is not None:
        emissive = mix(emissive, painterly(emissive, [], radius)[0], np.asarray(amount))
        color = mix(color, emissive, smoothstep(0.25, 0.6, emissive.max(-1)))
    return Surface(
        color, height, np.clip(mix(rough, 0.75, np.asarray(0.3 * level)), 0, 1), s.depth, metal, emissive
    )


def block_average(img: Arr, size: int) -> Arr:
    k = img.shape[0] // size
    if img.ndim == 3:
        return np.asarray(img.reshape(size, k, size, k, -1).mean((1, 3)), np.float32)
    return np.asarray(img.reshape(size, k, size, k).mean((1, 3)), np.float32)


def pixel_tile(s: Surface, size: int, colors: int) -> tuple[Surface, Image.Image]:
    """Reduces a surface to a `size`-pixel tile with a small palette and baked top-left light.

    Returns the enlarged surface (hard pixels) and the native-size tile.
    """
    n = s.height.shape[0]
    factor = n // size
    # Keep mostly the mean, plus a touch of the block median so thin joints and highlights stay crisp.
    blocks = (
        s.color.reshape(size, factor, size, factor, 3).transpose(0, 2, 1, 3, 4).reshape(size, size, -1, 3)
    )
    color = 0.45 * blocks.mean(2) + 0.55 * np.median(blocks, 2)
    height = block_average(s.height, size)
    gx, gy = slopes(height * s.depth)
    relief = np.tanh((gx * 0.55 + gy * 0.8) * 1.6)
    hollow = np.clip((blur(height, 1.5 / size) - height) / (float(height.std()) + 1e-6), -1, 1)
    color = color * (1 + 0.42 * relief - 0.28 * hollow)[..., None]
    mean = color.mean((0, 1))
    color = np.clip(mean + (color - mean) * 1.18, 0, 1)
    emissive = None if s.emissive is None else block_average(s.emissive, size)
    if emissive is not None:
        color = np.clip(np.maximum(color, emissive), 0, 1)
    tile = Image.fromarray((color * 255 + 0.5).astype(np.uint8), "RGB")
    tile = tile.quantize(colors, Image.Quantize.MEDIANCUT, kmeans=2, dither=Image.Dither.NONE).convert("RGB")

    def grow(a: Arr) -> Arr:
        return a.repeat(factor, 0).repeat(factor, 1)

    metal = None if s.metal is None else grow(block_average(s.metal, size))
    big = Surface(
        grow(np.asarray(tile, np.float32) / 255),
        grow(np.round(height * 12) / 12).astype(np.float32),
        grow(block_average(s.rough, size)),
        s.depth * 0.5,
        metal,
        None if emissive is None else grow(emissive),
    )
    return big, tile
