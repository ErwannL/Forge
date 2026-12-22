"""Lit preview: a displaced sphere shaded with a Cook-Torrance BRDF under studio lights."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PIL import Image, ImageFilter

from .field import Arr, blur, mix, sample, smoothstep
from .maps import block_average, normals, to_linear

SIZE = 1024
_REPEAT = 3  # tiles around the equator; 1.5 from pole to pole keeps them square
_TILE = 2 * np.pi / _REPEAT


def _unit(v: Arr) -> Arr:
    return np.asarray(v / np.sqrt((v * v).sum(-1, keepdims=True) + 1e-12))


_KEY = _unit(np.array([-0.55, 0.62, 0.62], np.float32))
_RIM = _unit(np.array([0.85, 0.25, -0.42], np.float32))
_FILL = _unit(np.array([0.7, 0.05, 0.75], np.float32))


def _uv(p: Arr) -> tuple[Arr, Arr]:
    r = np.sqrt((p * p).sum(-1))
    u = np.arctan2(p[..., 0], p[..., 2]) / _TILE + 0.25
    v = np.arccos(np.clip(p[..., 1] / r, -1, 1)) / _TILE + 0.25
    return u, v


def _environment(d: Arr, rough: Arr) -> Arr:
    """Analytic studio: sky gradient and two soft boxes whose edges widen with roughness."""
    up = d[..., 1]
    sky = mix(
        np.array([0.10, 0.10, 0.11]), np.array([0.62, 0.68, 0.78]), smoothstep(-0.7, 1.0, up)[..., None]
    )
    soft = 0.05 + 1.1 * rough
    out = sky
    for direction, power, half in (
        (_KEY, np.array([4.2, 4.0, 3.7]), 0.90),
        (_unit(np.array([0.9, 0.35, 0.3])), np.array([1.5, 1.7, 2.1]), 0.86),
    ):
        cosine = d @ direction
        glow = np.clip((cosine - half + soft * 0.5) / soft, 0, 1)
        out = out + (glow * glow * (3 - 2 * glow) / (1 + 5 * rough * rough))[..., None] * power
    return np.asarray(out, np.float32)


def _specular(n: Arr, v: Arr, light: Arr, rough: Arr, f0: Arr) -> tuple[Arr, Arr]:
    """GGX distribution, Smith height-correlated visibility, Schlick Fresnel. Returns (spec, N.L)."""
    h = _unit(v + light)
    nl, nv = np.clip(n @ light, 0, 1), np.clip((n * v).sum(-1), 1e-3, 1)
    nh, vh = np.clip((n * h).sum(-1), 0, 1), np.clip((v * h).sum(-1), 0, 1)
    a2 = np.maximum(rough, 0.06) ** 4
    d = a2 / (np.pi * (nh * nh * (a2 - 1) + 1) ** 2)
    vis = 0.5 / (nl * np.sqrt(nv * nv * (1 - a2) + a2) + nv * np.sqrt(nl * nl * (1 - a2) + a2) + 1e-6)
    fresnel = f0 + (1 - f0) * ((1 - vh) ** 5)[..., None]
    return (d * vis)[..., None] * fresnel, nl


def _tone(x: Arr) -> Arr:
    """Neutral curve: linear up to 0.75, then a soft shoulder, so albedo stays readable."""
    knee = 0.62
    over = np.maximum(x - knee, 0)
    return np.where(x < knee, x, knee + (1 - knee) * (1 - np.exp(-over / (1 - knee))))


def _backdrop() -> Arr:
    axis = (np.arange(SIZE, dtype=np.float32) + 0.5) / SIZE * 2 - 1
    y, x = np.meshgrid(axis, axis, indexing="ij")
    glow = np.exp(-(((x + 0.15) ** 2 + (y + 0.25) ** 2) / 1.1))
    base = mix(np.array([0.030, 0.032, 0.038]), np.array([0.135, 0.143, 0.160]), glow[..., None])
    shadow = np.exp(-(((x - 0.06) / 0.52) ** 2 + ((y - 0.86) / 0.075) ** 2))
    return np.asarray(base * (1 - 0.8 * shadow[..., None]), np.float32)


def render(
    color: Arr,
    height: Arr,
    rough: Arr,
    metal: Arr,
    occlusion: Arr,
    emissive: Arr | None,
    check: Callable[[], None],
) -> Image.Image:
    """`height` is in tile units. Maps are reduced to 512 px, which matches the screen resolution."""
    goal = min(512, color.shape[0])
    color, height, rough, metal, occlusion = (
        block_average(m, goal) for m in (to_linear(color), height, rough, metal, occlusion)
    )
    glow = None if emissive is None else block_average(to_linear(emissive), goal)
    normal_map = normals(height)
    # Vertical walls smear the texture; the normal map keeps carrying the finest relief.
    height = blur(height, 0.0035)
    height = (height - height.mean()) * _TILE
    hi, lo = float(height.max()), float(height.min())
    radius_px = 0.402 * SIZE
    out = _backdrop().reshape(-1, 3)

    axis = (np.arange(SIZE, dtype=np.float32) + 0.5 - SIZE / 2) / radius_px
    py, px = np.meshgrid(-(axis - 0.02), axis, indexing="ij")
    distance = 5.2
    ray = _unit(np.stack([px, py, np.full_like(px, -distance)], -1)).reshape(-1, 3)
    origin = np.array([0, 0, distance], np.float32)
    b = ray @ origin
    shell = b * b - (distance**2 - (1 + hi + 0.002) ** 2)
    index = np.nonzero(shell > 0)[0]
    ray, b, half = ray[index], b[index], np.sqrt(shell[index])

    def gap(p: Arr) -> Arr:
        # The relief fades at the poles, where the parametrisation is singular.
        r = np.sqrt((p * p).sum(-1))
        fade = np.clip(3.5 * np.sqrt(np.maximum(1 - (p[..., 1] / r) ** 2, 0)), 0, 1)
        return np.asarray(r - 1 - fade * sample(height, *_uv(p)))

    # March through the displaced shell: first crossing, then regula falsi.
    inner = np.sqrt(np.maximum(b * b - (distance**2 - (1 + lo) ** 2), 0))
    start = -b - half
    span = np.where(inner > 0, half - inner, 2 * half)
    steps = 26
    t_out, f_out = start.copy(), np.full(start.shape, 1e-3, np.float32)
    t_in, f_in = start + span, np.zeros_like(start)
    closest = np.full(start.shape, 1e3, np.float32)
    hit = np.zeros(start.shape, bool)
    alive = np.arange(len(start))
    for i in range(1, steps + 1):
        t = start[alive] + span[alive] * (i / steps)
        g = gap(origin + ray[alive] * t[:, None])
        closest[alive] = np.minimum(closest[alive], g)
        below = g <= 0
        done, ahead = alive[below], alive[~below]
        hit[done], t_in[done], f_in[done] = True, t[below], g[below]
        t_out[ahead], f_out[ahead] = t[~below], g[~below]
        alive = ahead
        if not len(alive):
            break
    check()
    hit |= closest < 1.0 / radius_px
    coverage = np.where(f_in < 0, 1, np.clip(1 - closest * radius_px, 0, 1))[hit]
    index, ray = index[hit], ray[hit]
    t = np.where(f_in < 0, t_out + (t_in - t_out) * f_out / np.maximum(f_out - f_in, 1e-9), -b)[hit]
    p = origin + ray * t[:, None]
    u, v = _uv(p)

    def pick(m: Arr) -> Arr:
        return sample(m, u, v)

    radial = _unit(p)
    tangent = _unit(np.stack([radial[:, 2], np.zeros(len(p), np.float32), -radial[:, 0]], -1))
    up = np.cross(radial, tangent)
    nm = pick(normal_map)
    n = _unit(tangent * nm[:, :1] + up * nm[:, 1:2] + radial * nm[:, 2:])
    view = -ray
    facing = (n * view).sum(-1, keepdims=True)
    n = _unit(n + view * np.maximum(0.02 - facing, 0))
    albedo, r, m, ao = pick(color), np.clip(pick(rough), 0.05, 1), pick(metal)[:, None], pick(occlusion)
    f0 = 0.04 * (1 - m) + albedo * m
    diffuse = albedo * (1 - m)
    check()

    # Self shadowing of the relief towards the key light.
    shadow = np.ones(len(p), np.float32)
    lit = np.nonzero((radial @ _KEY) > -0.15)[0]
    reach = 3.2 * max(hi - lo, 1e-4)
    for i in range(1, 15):
        s = reach * (i / 14) ** 1.5
        q = p[lit] + radial[lit] * 0.004 + _KEY * s
        blocked = np.clip(-gap(q) / (0.006 + 0.10 * s), 0, 1)
        shadow[lit] = np.minimum(shadow[lit], 1 - blocked)
    check()

    result = np.zeros_like(albedo)
    lights: tuple[tuple[Arr, Arr, Arr | float], ...] = (
        (_KEY, np.array([3.5, 3.36, 3.15], np.float32), shadow),
        (_RIM, np.array([1.5, 1.8, 2.3], np.float32), ao),
        (_FILL, np.array([0.34, 0.37, 0.42], np.float32), ao),
    )
    for direction, power, visible in lights:
        spec, nl = _specular(n, view, direction, r, f0)
        result += (diffuse / np.pi + spec) * power * (nl * visible)[:, None]
    nv = np.clip((n * view).sum(-1), 0, 1)
    mirror = 2 * (n * view).sum(-1, keepdims=True) * n - view
    # Karis' analytic fit of the split-sum environment BRDF.
    c0 = np.stack([-r, -0.0275 * r, -0.572 * r, 0.022 * r], -1) + np.array(
        [1, 0.0425, 1.04, -0.04], np.float32
    )
    a004 = np.minimum(c0[:, 0] ** 2, np.exp2(-9.28 * nv)) * c0[:, 0] + c0[:, 1]
    scale, bias = -1.04 * a004 + c0[:, 2], 1.04 * a004 + c0[:, 3]
    spec_ao = np.clip((nv + ao) ** (np.exp2(-16 * r - 1)) - 1 + ao, 0, 1)
    result += diffuse * _environment(n, np.ones_like(r)) * 0.52 * ao[:, None]
    result += _environment(mirror, r) * (f0 * scale[:, None] + bias[:, None]) * spec_ao[:, None] * 0.75
    if glow is not None:
        result += pick(glow) * 2.0
    out[index] = mix(out[index], result.astype(np.float32), coverage[:, None])
    frame = out.reshape(SIZE, SIZE, 3)
    if glow is not None:
        frame = frame + _bloom(frame)
    encoded = np.clip(_tone(frame), 0, 1) ** (1 / 2.2)
    return Image.fromarray((encoded * 255 + 0.5).astype(np.uint8), "RGB")


def tiled_preview(tile: Image.Image) -> Image.Image:
    """2x2 repetition of a pixel-art tile, enlarged without smoothing."""
    side = SIZE // 2
    big = tile.resize((side, side), Image.Resampling.NEAREST)
    sheet = Image.new("RGB", (SIZE, SIZE))
    for x in (0, side):
        for y in (0, side):
            sheet.paste(big, (x, y))
    return sheet


def _bloom(frame: Arr) -> Arr:
    bright = Image.fromarray((np.clip((frame - 0.7) / 1.5, 0, 1) * 255).astype(np.uint8), "RGB")
    soft = [np.asarray(bright.filter(ImageFilter.GaussianBlur(s)), np.float32) / 255 for s in (6, 28)]
    return np.asarray(0.35 * soft[0] + 0.45 * soft[1], np.float32)
