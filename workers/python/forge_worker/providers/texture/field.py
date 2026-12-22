"""Periodic building blocks (noise, cells, strokes). Everything tiles exactly on the unit square."""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import fft

Arr = NDArray[Any]
_BASE = 256


def smoothstep(lo: float | Arr, hi: float | Arr, x: Arr) -> Arr:
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a: Any, b: Any, t: Arr) -> Arr:
    """Linear blend. A colour (3-tuple or HxWx3) may be blended with a HxW mask."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if t.ndim == 2 and t.shape[1] != 1 and 3 in (a.shape[-1:] + b.shape[-1:]):
        t = t[..., None]
    return np.asarray(a + (b - a) * t, np.float32)


def squash(x: Arr) -> Arr:
    """Maps a zero-mean, unit-deviation field to 0..1 with a flat-ish histogram."""
    return 0.5 + 0.5 * np.tanh(0.85 * x)


def hexa(*codes: str) -> list[tuple[float, float, float]]:
    return [tuple(int(c[i : i + 2], 16) / 255 for i in (0, 2, 4)) for c in codes]  # type: ignore[misc]


def ramp(t: Arr, *codes: str) -> Arr:
    """Evenly spaced colour ramp evaluated on `t` in 0..1."""
    stops = np.array(hexa(*codes), np.float32)
    xs = np.linspace(0, 1, len(stops))
    lut_t = np.linspace(0, 1, 1024)
    lut = np.stack([np.interp(lut_t, xs, stops[:, i]) for i in range(3)], -1).astype(np.float32)
    return np.asarray(lut[(np.clip(t, 0, 1) * 1023).astype(np.int32)])


def sample(img: Arr, u: Arr, v: Arr) -> Arr:
    """Bilinear lookup with wrap-around; `u`, `v` in tile units."""
    h, w = img.shape[:2]
    x, y = u * w - 0.5, v * h - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    xi, yi = x0.astype(np.int32) % w, y0.astype(np.int32) % h
    xj, yj = (xi + 1) % w, (yi + 1) % h
    top = img[yi, xi] * (1 - fx) + img[yi, xj] * fx
    bottom = img[yj, xi] * (1 - fx) + img[yj, xj] * fx
    return np.asarray(top * (1 - fy) + bottom * fy)


def blur(img: Arr, sigma: float) -> Arr:
    """Periodic Gaussian blur; `sigma` in tile units. Exact on the torus, constant cost."""
    n = img.shape[0]
    ky = fft.fftfreq(n, 1 / n).astype(np.float32)
    kx = fft.rfftfreq(img.shape[1], 1 / img.shape[1]).astype(np.float32)
    a = np.float32(-2 * np.pi**2 * sigma**2)
    kernel = np.exp(a * ky**2)[:, None] * np.exp(a * kx**2)[None, :]
    if img.ndim == 3:
        return np.stack([blur(img[..., i], sigma) for i in range(img.shape[2])], -1)
    return np.asarray(fft.irfft2(fft.rfft2(img.astype(np.float32)) * kernel, s=img.shape), np.float32)


@dataclass
class Cells:
    """Voronoi or course cells: `edge` is the distance to the cell border in tile units."""

    ids: Arr
    edge: Arr
    #: position relative to the cell centre, in tile units
    dx: Arr
    dy: Arr
    count: int
    width: Arr = field(default_factory=lambda: np.zeros(0))
    height: Arr = field(default_factory=lambda: np.zeros(0))


@dataclass
class Canvas:
    """Seeded working surface of `n` x `n` pixels representing one tile."""

    n: int
    seed: int
    density: float = 1.0
    wear: float = 0.4
    u: Arr = field(init=False)
    v: Arr = field(init=False)

    def __post_init__(self) -> None:
        axis = (np.arange(self.n, dtype=np.float32) + 0.5) / self.n
        self.v, self.u = np.meshgrid(axis, axis, indexing="ij")

    def rng(self, tag: str) -> np.random.Generator:
        return np.random.default_rng([self.seed, zlib.crc32(tag.encode())])

    def count(self, base: float, *, even: bool = False, least: int = 1) -> int:
        """Integer number of features per tile once the density setting is applied."""
        k = max(least, round(base * self.density))
        return max(2, 2 * round(base * self.density / 2)) if even else k

    def noise(
        self,
        tag: str,
        lo: float,
        hi: float = 1e9,
        rough: float = 0.6,
        stretch: tuple[float, float] = (1, 1),
        fixed: bool = False,
    ) -> Arr:
        """Spectral noise (zero mean, unit deviation) between `lo` and `hi` cycles per tile.

        `rough` is the Hurst exponent: 1 is smooth, 0 is gritty, -1 is white. `stretch` elongates features
        along u or v. The low frequencies do not depend on the resolution, so previews match full renders.
        """
        if not fixed:
            lo, hi = max(1, lo * self.density), hi * self.density
        n = self.n
        ky = fft.fftfreq(n, 1 / n).astype(np.float32)[:, None] * stretch[1]
        kx = fft.rfftfreq(n, 1 / n).astype(np.float32)[None, :] * stretch[0]
        f = np.sqrt(kx * kx + ky * ky)
        f[0, 0] = 1
        amp = f ** (-(rough + 1)) / (1 + (lo / f) ** 8)
        if hi < n:
            amp /= 1 + (f / hi) ** 8
        amp[0, 0] = 0
        spec = np.zeros((n, n // 2 + 1), np.complex64)
        # Higher resolutions first, then overwritten by the shared lower-frequency blocks.
        sizes = [n]
        while sizes[-1] > _BASE:
            sizes.append(sizes[-1] // 2)
        for m in sizes:
            z = self.rng(f"{tag}/{m}").standard_normal((m, m // 2, 2), np.float32)
            block = z[..., 0] + 1j * z[..., 1]
            spec[: m // 2, : m // 2] = block[: m // 2]
            spec[n - m // 2 :, : m // 2] = block[m // 2 :]
        out = np.asarray(fft.irfft2(spec * amp, s=(n, n)), np.float32)
        return np.asarray(out / (out.std() + 1e-9), np.float32)

    def ridged(self, tag: str, lo: float, octaves: int = 4, gain: float = 0.55, sharp: float = 1.5) -> Arr:
        """Ridged multifractal in 0..1: sharp crests at every scale."""
        out, total, amp = np.zeros((self.n, self.n), np.float32), 0.0, 1.0
        weight: Arr = np.ones_like(out)
        for i in range(octaves):
            band = self.noise(f"{tag}#{i}", lo * 2**i, lo * 2 ** (i + 1), 0.8)
            crest = np.clip(1 - np.abs(band) * 0.8, 0, 1) ** sharp
            out += amp * crest * weight
            weight = np.clip(crest * 1.6, 0, 1)
            total += amp
            amp *= gain
        return out / total

    def warp(
        self, tag: str, lo: float, amount: float, hi: float = 1e9, rough: float = 0.9
    ) -> tuple[Arr, Arr]:
        """Domain-warped coordinates; `amount` is the typical displacement in tile units."""
        amount /= self.density
        return (
            self.u + amount * self.noise(tag + "/u", lo, hi, rough),
            self.v + amount * self.noise(tag + "/v", lo, hi, rough),
        )

    def random(self, tag: str, cells: Cells) -> Arr:
        """One uniform value per cell."""
        return np.asarray(self.rng(tag).random(cells.count, np.float32)[cells.ids])

    def voronoi(
        self,
        tag: str,
        nx: int,
        ny: int,
        uv: tuple[Arr, Arr] | None = None,
        jitter: float = 0.85,
        round_corners: float = 0.0,
        borders: bool = True,
        squeeze: float = 1.0,
    ) -> Cells:
        """Periodic Voronoi cells with exact border distance, optionally with rounded corners.

        `round_corners` is the smoothing length in cell units. Without `borders`, `edge` is the
        distance to the cell's point instead. `squeeze` < 1 shrinks the metric along v, which elongates
        the cells vertically; distances are then exact along u only.
        """
        nx, ny = max(1, nx), max(1, ny)
        u, v = uv or (self.u, self.v)
        pts = self.rng(tag).random((ny, nx, 2), np.float32) * jitter + (1 - jitter) / 2
        sx, sy = 1 / nx, squeeze / ny
        x, y = u * nx, v * ny
        cx, cy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
        fx, fy = x - cx, y - cy
        best = np.full(x.shape, 1e9, np.float32)
        bi, bj = np.zeros(x.shape, np.int32), np.zeros(x.shape, np.int32)
        bx, by = np.zeros(x.shape, np.float32), np.zeros(x.shape, np.float32)

        def offset(i: Arr, j: Arr) -> tuple[Arr, Arr]:
            p = pts[(cy + j) % ny, (cx + i) % nx]
            return (i + p[..., 0] - fx) * sx, (j + p[..., 1] - fy) * sy

        for j in (-1, 0, 1):
            for i in (-1, 0, 1):
                rx, ry = offset(np.int32(i), np.int32(j))  # type: ignore[arg-type]
                d = rx * rx + ry * ry
                m = d < best
                best = np.where(m, d, best)
                bi, bj = np.where(m, i, bi), np.where(m, j, bj)
                bx, by = np.where(m, rx, bx), np.where(m, ry, by)
        ids = ((cy + bj) % ny) * nx + (cx + bi) % nx
        if not borders:
            return Cells(ids, np.sqrt(best), -bx, -by, nx * ny)
        unit = min(sx, sy)
        k = 1 / max(round_corners * unit, 1e-6)
        edge: Arr = np.full(x.shape, 1e9, np.float32)
        acc = np.zeros(x.shape, np.float32)
        for j in range(-2, 3):
            for i in range(-2, 3):
                if i == 0 and j == 0 or abs(i) + abs(j) == 4:
                    continue
                rx, ry = offset(bi + i, bj + j)
                ex, ey = rx - bx, ry - by
                d = ((bx + rx) * ex + (by + ry) * ey) / (2 * np.sqrt(ex * ex + ey * ey) + 1e-9)
                edge = np.minimum(edge, d)
                if round_corners > 0:
                    acc += np.exp(-k * np.minimum(d, 60 / k))
        if round_corners > 0:
            edge = -np.log(acc + 1e-30) / k
        return Cells(ids, edge, -bx, -by, nx * ny)

    def courses(
        self,
        tag: str,
        rows: int,
        cols: int,
        uv: tuple[Arr, Arr] | None = None,
        jitter: tuple[float, float] = (0, 0),
        stagger: float = 0.5,
        random_stagger: float = 0.0,
        split: float = 0.0,
        radius: float = 0.0,
        gap: float = 0.0,
    ) -> Cells:
        """Rows of blocks (bricks, planks, tiles). `split` is the share of blocks cut in two."""
        u, v = uv or (self.u, self.v)
        rng = self.rng(tag)
        heights = 1 + jitter[1] * (rng.random(rows) * 2 - 1)
        tops = np.concatenate([[0], np.cumsum(heights)]) / heights.sum()
        widths = 1 + jitter[0] * (rng.random((rows, cols)) * 2 - 1)
        lefts = np.concatenate([np.zeros((rows, 1)), np.cumsum(widths, 1)], 1) / widths.sum(1, keepdims=True)
        lefts, tops = lefts.astype(np.float32), tops.astype(np.float32)
        shift = (np.arange(rows) % 2) * stagger / cols + rng.random(rows) * random_stagger
        vv = v % 1
        r = np.clip(np.searchsorted(tops, vv, side="right") - 1, 0, rows - 1)
        uu = (u - shift.astype(np.float32)[r]) % 1
        col = np.zeros(uu.shape, np.int32)
        for k in range(1, cols):
            col += uu >= lefts[r, k]
        x0, x1, y0, y1 = lefts[r, col], lefts[r, col + 1], tops[r], tops[r + 1]
        ids = (r * cols + col) * 2
        if split:
            cut = rng.random((rows, cols)).astype(np.float32)[r, col]
            mid = y0 + (y1 - y0) * (0.4 + 0.2 * cut / split)
            is_cut, low = cut < split, vv >= mid
            ids = ids + (is_cut & low)
            y0, y1 = np.where(is_cut & low, mid, y0), np.where(is_cut & ~low, mid, y1)
        w, h = x1 - x0, y1 - y0
        dx, dy = uu - (x0 + x1) / 2, vv - (y0 + y1) / 2
        qx, qy = np.abs(dx) - w / 2 + gap / 2 + radius, np.abs(dy) - h / 2 + gap / 2 + radius
        outside = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2)
        edge = radius - outside - np.minimum(np.maximum(qx, qy), 0)
        return Cells(ids, edge, dx, dy, rows * cols * 2, w, h)

    def cracks(self, tag: str, cells: int, width: float, coverage: float) -> Arr:
        """Thin branching cracks (1 on the crack line), present on about `coverage` of the surface."""
        if coverage <= 0:
            return np.zeros((self.n, self.n), np.float32)
        uv = self.warp(tag + "/w", 5, 0.016, 90, 1.0)
        edge = self.voronoi(tag, self.count(cells), self.count(cells), uv).edge
        where = self.noise(tag + "/m", 1.5, 7, 1.2)
        thickness = np.maximum(width * (0.35 + 0.65 * squash(self.noise(tag + "/t", 5, 40))), 0.7 / self.n)
        line = np.exp(-((edge / thickness) ** 2))
        t = float(np.quantile(where, 1 - min(coverage, 0.98)))
        return np.asarray(line * smoothstep(t - 0.1, t + 0.7, where))

    def specks(
        self, tag: str, cells: int, share: float, size: float, uv: tuple[Arr, Arr] | None = None
    ) -> Cells:
        """Sparse round-ish pebbles: `edge` holds 1 at the centre falling to 0 at the rim."""
        c = self.voronoi(tag, self.count(cells), self.count(cells), uv, borders=False, jitter=0.7)
        pick = self.random(tag + "/p", c)
        radius = size / self.count(cells) * (0.45 + 0.55 * self.random(tag + "/r", c))
        c.edge = np.where(pick < share, np.clip(1 - c.edge / radius, 0, 1), 0)
        return c

    def strokes(
        self,
        tag: str,
        number: int,
        length: tuple[float, float],
        width: float,
        bend: float,
        angles: tuple[float, float] = (0, 2 * np.pi),
        lift: float = 1.0,
    ) -> tuple[Arr, Arr, Arr, Arr]:
        """Overlapping tapered curved blades. Returns (height, along 0..1, across -1..1, id; -1 if empty)."""
        ss = 2 if self.n <= 1024 else 1
        n = self.n * ss
        rng = self.rng(tag)
        k = max(8, round(number * self.density**2))
        px = rng.random((k, 2), np.float32)
        ang = rng.uniform(angles[0], angles[1], k).astype(np.float32)
        ln = rng.uniform(length[0], length[1], k).astype(np.float32) / self.density
        curl = rng.normal(0, bend, k).astype(np.float32)
        top = rng.uniform(0.35, 1, k).astype(np.float32)
        w = width / self.density
        along = max(4, int(np.ceil(length[1] / self.density * n * 1.4)))
        across = max(3, int(np.ceil(w * 2 * n * 1.5)))
        order = np.argsort(top, kind="stable")
        height = np.zeros((n, n), np.float32)
        t_map, s_map = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
        id_map = np.full((n, n), -1, np.int32)
        t = np.linspace(0, 1, along, dtype=np.float32)[None, :, None]
        s = np.linspace(-1, 1, across, dtype=np.float32)[None, None, :]
        taper = w * (1 - t**1.6) * (0.55 + 0.45 * np.minimum(1, t * 6))
        batch = max(1, 1_500_000 // (along * across))
        for i in range(0, k, batch):
            sel = order[i : i + batch]
            a = ang[sel, None, None] + curl[sel, None, None] * t
            r = ln[sel, None, None] * t
            ca, sa = np.cos(a), np.sin(a)
            x = px[sel, 0, None, None] + ca * r - sa * s * taper
            y = px[sel, 1, None, None] + sa * r + ca * s * taper
            z = top[sel, None, None] * (0.35 + 0.65 * np.sin(np.pi * (0.12 + 0.75 * t))) * lift
            z = z - 0.05 * s * s
            shape = x.shape
            xi, yi = (x * n).astype(np.int32) % n, (y * n).astype(np.int32) % n
            idx = (yi * n + xi).ravel()
            z = np.broadcast_to(z, shape).ravel()
            keep = z >= height.ravel()[idx] - 0.08
            idx = idx[keep]
            height.ravel()[idx] = z[keep]
            t_map.ravel()[idx] = np.broadcast_to(t, shape).ravel()[keep]
            s_map.ravel()[idx] = np.broadcast_to(s, shape).ravel()[keep]
            id_map.ravel()[idx] = np.broadcast_to(sel[:, None, None], shape).ravel()[keep]
        if ss == 1:
            return height, t_map, s_map, id_map
        half = height.reshape(self.n, 2, self.n, 2).mean((1, 3))
        return half, t_map[::2, ::2], s_map[::2, ::2], id_map[::2, ::2]


def tint_cells(values: Arr, codes: Sequence[str], mottling: Arr | float = 0.0) -> Arr:
    """Ramp lookup for per-cell random values plus a small continuous variation."""
    return ramp(np.clip(values + mottling, 0, 1), *codes)
