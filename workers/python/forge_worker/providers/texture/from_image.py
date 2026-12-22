"""Turns a user photo or drawing into a seamless tile and estimates its PBR maps."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import fft, ndimage

from ..imaging import load_rgba
from .field import Arr, blur, smoothstep, squash
from .surface import Surface, cavity

Check = Callable[[], None]


def load_opaque(path: Path, limit: int) -> Arr:
    """RGB 0..1; transparent pixels take the nearest opaque colour, margins are cropped."""
    img = load_rgba(path)
    img.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    data = np.asarray(img, np.float32) / 255
    solid = data[..., 3] > 0.5
    if not solid.any():
        return np.full((64, 64, 3), 0.5, np.float32)
    if not solid.all():
        ys, xs = np.nonzero(solid)
        window = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        data, solid = data[window], solid[window]
        nearest = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
        data = data[tuple(nearest)]
    return np.asarray(data[..., :3], np.float32)


def flatten_light(rgb: Arr, strength: float) -> Arr:
    """Removes slow lighting gradients (vignette, side light) in log space, keeping the mean."""
    if strength <= 0:
        return rgb
    h, w = rgb.shape[:2]
    luma = np.log(np.maximum(rgb @ np.array([0.299, 0.587, 0.114], np.float32), 0.02))
    sigma = 0.16 * min(h, w)
    k = max(1, round(sigma / 6))
    small = np.asarray(luma[::k, ::k], np.float32)
    slow = ndimage.gaussian_filter(small, sigma / k, mode="nearest")
    zoomed = ndimage.map_coordinates(slow, np.mgrid[0:h, 0:w].astype(np.float32) / k, order=1, mode="nearest")
    gain = np.exp(np.clip((float(luma.mean()) - zoomed) * strength, -1.2, 1.2))
    return np.asarray(np.clip(rgb * gain[..., None], 0, 1), np.float32)


def _path(cost: Arr) -> Arr:
    """Minimum-cost top-to-bottom path (8-connected); returns one column per row."""
    h, w = cost.shape
    acc = cost.astype(np.float64).copy()
    for y in range(1, h):
        prev = acc[y - 1]
        left = np.concatenate([[np.inf], prev[:-1]])
        right = np.concatenate([prev[1:], [np.inf]])
        acc[y] += np.minimum(prev, np.minimum(left, right))
    path = np.empty(h, np.int64)
    path[-1] = int(np.argmin(acc[-1]))
    for y in range(h - 2, -1, -1):
        lo = max(0, path[y + 1] - 1)
        path[y] = lo + int(np.argmin(acc[y, lo : path[y + 1] + 2]))
    return path


def _closed_path(cost: Arr) -> Arr:
    """Same, but the path joins itself when the strip is repeated vertically."""
    h, w = cost.shape
    start = int(_path(np.concatenate([cost] * 3))[h])
    pinned = cost.astype(np.float64).copy()
    for y in range(min(h, w)):  # Cone of positions compatible with starting and ending at `start`.
        off = np.abs(np.arange(w) - start) > y
        pinned[y, off] = 1e9
        pinned[h - 1 - y, off] = 1e9
    return _path(pinned)


def _seam_mask(path: Arr, width: int, feather: float) -> Arr:
    """1 on the left of the path, 0 on its right, over a strip of `width` columns."""
    x = np.arange(width, dtype=np.float32)[None, :]
    return np.clip(0.5 - (x - path[:, None]) / (2 * feather), 0, 1).astype(np.float32)


def _join(sharp: Arr, slow: Arr, strip: int, closed: bool) -> tuple[Arr, Arr]:
    """Makes axis 1 periodic. The last `strip` columns overlap the first ones and disappear.

    High frequencies are cut along a minimum-error boundary, low frequencies are blended smoothly.
    """
    w = sharp.shape[1] - strip
    a, b = sharp[:, w:], sharp[:, :strip]  # `a` continues the right border, `b` is the left border
    la, lb = slow[:, w:], slow[:, :strip]
    ha, hb = a - la, b - lb
    diff = ((ha - hb) ** 2).sum(-1)
    diff = ndimage.gaussian_filter(diff, 0.8) + 1e-5
    margin = max(1, strip // 16)
    diff[:, :margin] += 10
    diff[:, -margin:] += 10
    path = _closed_path(diff) if closed else _path(diff)
    cut = _seam_mask(path, strip, 1.2)[..., None]
    ramp = smoothstep(0.05, 0.95, np.arange(strip, dtype=np.float32) / strip)[None, :, None]
    low = la * (1 - ramp) + lb * ramp
    joined, joined_slow = sharp[:, :w].copy(), slow[:, :w].copy()
    joined[:, :strip] = low + ha * cut + hb * (1 - cut)
    joined_slow[:, :strip] = low
    return joined, joined_slow


def _best_period(rgb: Arr, axis: int, lo: float, hi: float) -> tuple[int, int, int]:
    """Finds (start, period, strip) whose overlap matches best, so regular motifs keep their pitch."""
    img = np.moveaxis(rgb, axis, 1)
    h, w = img.shape[:2]
    k = max(1, max(h, w) // 200)
    small = ndimage.uniform_filter(img, (k, k, 0))[::k, ::k] if k > 1 else img
    small = small - ndimage.gaussian_filter(small, (6, 6, 0))
    sw = small.shape[1]
    strip = max(2, sw // 9)
    best = (np.inf, 0, max(1, sw - strip))
    for period in range(max(2, int(sw * lo)), max(3, min(int(sw * hi), sw - strip) + 1)):
        err = ((small[:, period:] - small[:, : sw - period]) ** 2).sum(-1).mean(0)
        cum = np.concatenate([[0], np.cumsum(err)])
        window = (cum[strip:] - cum[:-strip]) / strip
        if not len(window):
            continue
        start = int(np.argmin(window))
        # Slightly favour long periods: they keep more of the picture.
        score = float(window[start]) * (1 + 0.35 * (1 - period / sw))
        if score < best[0]:
            best = (score, start, period)
    # Refine the period at full resolution around the coarse optimum.
    start, period, strip = best[1] * k, best[2] * k, max(4, strip * k)
    start = min(start, max(0, w - period - strip))
    fine, refined = np.inf, period
    left = img[:, start : start + strip]
    for p in range(max(2, period - k), period + k + 1):
        if start + p + strip <= w:
            e = float(((img[:, start + p : start + p + strip] - left) ** 2).mean())
            if e < fine:
                fine, refined = e, p
    return start, refined, min(strip, max(2, refined // 2))


def tile_crop(rgb: Arr, check: Check) -> Arr:
    """Seamless tile that keeps the layout of the picture (bricks, tiles, planks...)."""
    side = min(rgb.shape[:2])  # A square window keeps the proportions of the motif.
    top, left = (rgb.shape[0] - side) // 2, (rgb.shape[1] - side) // 2
    rgb = rgb[top : top + side, left : left + side]
    slow_sigma = 0.035 * side
    x0, pw, sx = _best_period(rgb, 1, 0.55, 0.89)
    check()
    y0, ph, sy = _best_period(rgb, 0, 0.55, 0.89)
    slow = ndimage.gaussian_filter(rgb, (slow_sigma, slow_sigma, 0), mode="nearest")
    window = slice(y0, y0 + ph + sy), slice(x0, x0 + pw + sx)
    sharp, slow = _join(rgb[window], slow[window], sx, closed=False)
    check()
    flipped, _ = _join(sharp.transpose(1, 0, 2), slow.transpose(1, 0, 2), sy, closed=True)
    return np.clip(flipped.transpose(1, 0, 2), 0, 1)


def _match(source: Arr, energy: Arr, patch: Arr, mask: Arr, rng: np.random.Generator) -> tuple[int, int]:
    """Position in `source` whose masked content is closest to `patch` (FFT normalised SSD)."""
    ph, pw = mask.shape
    h, w = source.shape[:2]
    shape = (fft.next_fast_len(h), fft.next_fast_len(w), 3)
    fm = np.conj(fft.rfft2(mask, shape[:2]))
    cross = np.zeros((shape[0], shape[1] // 2 + 1), np.complex64)
    for i in range(3):
        cross += _spectrum(source, i, shape) * np.conj(fft.rfft2(mask * patch[..., i], shape[:2]))
    ssd = fft.irfft2(energy * fm - 2 * cross, shape[:2])[: h - ph + 1, : w - pw + 1]
    ssd = ssd + float((mask[..., None] * patch**2).sum())
    limit = max(float(ssd.min()), 0) * 1.12 + 1e-4 * float(mask.sum())
    ys, xs = np.nonzero(ssd <= limit)
    pick = int(rng.integers(len(ys)))
    return int(ys[pick]), int(xs[pick])


def _spectrum(source: Arr, channel: int, shape: tuple[int, int, int]) -> Arr:
    return np.asarray(fft.rfft2(source[..., channel], shape[:2]))


def quilt(rgb: Arr, size: int, seed: int, check: Check) -> Arr:
    """Toroidal image quilting: recombines patches so the tile shows no copy of the whole picture.

    Patches are placed on a wrapped grid. Every patch is merged with what already exists around it
    along minimum-error boundaries on each occupied side.
    """
    rng = np.random.default_rng(seed)
    patch = int(np.clip(min(rgb.shape[:2]) * 0.42, 16, size // 2))
    count = max(2, int(np.ceil(size / (patch * 0.74))))
    step = size / count
    patch = min(int(np.ceil(step * 1.36)), size, *rgb.shape[:2])
    band = max(2, patch - int(np.ceil(step)))
    # Search on a reduced copy: at most about 200 pixels wide.
    k = max(1, min(rgb.shape[:2]) // 200)
    crop = rgb[: rgb.shape[0] // k * k, : rgb.shape[1] // k * k]
    small = crop.reshape(crop.shape[0] // k, k, crop.shape[1] // k, k, 3).mean((1, 3))
    shape = (fft.next_fast_len(small.shape[0]), fft.next_fast_len(small.shape[1]))
    energy = np.asarray(fft.rfft2((small**2).sum(-1), shape))
    out = np.zeros((size, size, 3), np.float32)
    filled = np.zeros((size, size), np.float32)
    for row in range(count):
        for col in range(count):
            check()
            ys = (np.arange(patch) + round(row * step)) % size
            xs = (np.arange(patch) + round(col * step)) % size
            grid = np.ix_(ys, xs)
            old, have = out[grid], filled[grid]
            if have.any():
                sub = slice(k // 2, patch // k * k, k)
                y, x = _match(small, energy, old[sub, sub], have[sub, sub], rng)
                y, x = min(y * k, rgb.shape[0] - patch), min(x * k, rgb.shape[1] - patch)
            else:
                y = int(rng.integers(rgb.shape[0] - patch + 1))
                x = int(rng.integers(rgb.shape[1] - patch + 1))
            new = rgb[y : y + patch, x : x + patch]
            alpha = _patch_mask(old, new, have, band)
            out[grid] = old * (1 - alpha) + new * alpha
            filled[grid] = 1
    return out


def _patch_mask(old: Arr, new: Arr, have: Arr, band: int) -> Arr:
    """Opacity of the new patch: minimum-error cut on every side that already has content."""
    size = have.shape[0]
    error = ndimage.gaussian_filter(((old - new) ** 2).sum(-1), 0.7) + 1e-5
    alpha = np.ones((size, size), np.float32)
    for turn in range(4):  # Rotate so that the side being handled is always on the left.
        e, h = np.rot90(error, turn), np.rot90(have, turn)
        rows = h[:, 0] > 0
        if rows[size // 2]:
            strip = e[:, :band] * (h[:, :band] > 0)
            strip = strip + np.where(h[:, :band] > 0, 0, 1e-6)
            keep_old = _seam_mask(_path(strip), band, 1.5) * (h[:, :band] > 0)
            keep_old[:, 0] = h[:, 0]
            side = np.rot90(alpha, turn)
            side[:, :band] = np.minimum(side[:, :band], 1 - keep_old)
    return np.where(have > 0, alpha, 1)[..., None]


def estimate(color: Arr, invert: bool = False) -> Surface:
    """Height, roughness and de-lit base colour guessed from the albedo of a seamless tile.

    Dark is assumed to be deep; `invert` is for pictures with light joints.
    """
    luma = color @ np.array([0.299, 0.587, 0.114], np.float32)
    # Large flat contrasts are paint, small ones are mostly relief: weight the bands accordingly.
    height, previous = np.zeros_like(luma), luma
    for sigma, weight in ((0.0016, 0.35), (0.004, 0.75), (0.010, 1.0), (0.025, 0.75), (0.07, 0.4)):
        current = blur(luma, sigma)
        height += weight * (previous - current)
        previous = current
    spread = float(height.std())
    height = np.tanh(height / (2.4 * spread + 0.004))
    height = (0.5 + (-0.5 if invert else 0.5) * height).astype(np.float32)
    # The relief just found explains part of the shading: divide it out softly.
    shade = np.clip(-cavity(height, 0.012), 0, 1) * min(1.0, spread * 14)
    base = np.clip(color * (1 + 0.38 * shade)[..., None], 0, 1).astype(np.float32)
    top, low = color.max(-1), color.min(-1)
    saturation = (top - low) / (top + 0.05)
    detail = np.sqrt(np.maximum(blur((luma - blur(luma, 0.003)) ** 2, 0.008), 0))
    detail = squash((detail - detail.mean()) / (float(detail.std()) + 1e-4))
    rough = 0.72 - 0.22 * (luma - luma.mean()) + 0.14 * (detail - 0.5) + 0.06 * saturation + 0.08 * shade
    return Surface(
        base, height, np.clip(rough, 0.2, 1).astype(np.float32), 0.028 * min(1.0, 0.15 + spread * 14)
    )


def image_surface(
    path: Path, size: int, density: float, method: str, flatten: int, seed: int, invert: bool, check: Check
) -> Surface:
    """Full pipeline. `density` > 1 shows the picture smaller, hence more of its motif per tile."""
    source = load_opaque(path, 2048)
    check()
    source = flatten_light(source, flatten / 100)
    if min(source.shape[:2]) < 32:
        k = -(-32 // min(source.shape[:2]))
        source = source.repeat(k, 0).repeat(k, 1)[:2048, :2048]
    if method == "layout":
        tile = tile_crop(source, check)
        repeat = max(1, round(density))
        target = size // repeat
        resized = _resize_periodic(tile, target)
        tile = np.tile(resized, (repeat, repeat, 1))
        if tile.shape[0] != size:
            tile = _resize_periodic(tile, size)
    else:
        side = size / density
        scale = side / min(source.shape[:2])
        shape = (max(24, round(source.shape[1] * scale)), max(24, round(source.shape[0] * scale)))
        shape = (min(shape[0], 3 * size), min(shape[1], 3 * size))
        picture = Image.fromarray((source * 255).astype(np.uint8), "RGB").resize(
            shape, Image.Resampling.LANCZOS
        )
        tile = quilt(np.asarray(picture, np.float32) / 255, size, seed, check)
    check()
    return estimate(np.clip(tile, 0, 1).astype(np.float32), invert)


def _resize_periodic(tile: Arr, size: int) -> Arr:
    """Resizes with a wrapped margin so that the resampling kernel never sees a border."""
    h, w = tile.shape[:2]
    my, mx = max(4, h // 8), max(4, w // 8)
    padded = np.pad(tile, ((my, my), (mx, mx), (0, 0)), "wrap")
    img = Image.fromarray((np.clip(padded, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")
    box = (mx, my, mx + w, my + h)
    return np.asarray(img.resize((size, size), Image.Resampling.LANCZOS, box=box), np.float32) / 255
