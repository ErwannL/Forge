"""Metals and science-fiction panels."""

from __future__ import annotations

import numpy as np

from .field import Arr, Canvas, blur, hexa, mix, ramp, smoothstep, squash
from .surface import Surface, cavity, flat


def _scratches(c: Canvas, tag: str, number: int, width: float = 0.0006) -> Arr:
    """Sparse straight-ish hairlines, 0..1."""
    if c.wear <= 0:
        return flat(c, 0)
    _, t, s, ids = c.strokes(tag, max(4, int(number * c.wear)), (0.04, 0.3), width, 0.12)
    return np.asarray(np.where(ids >= 0, (1 - s * s) * np.sin(np.pi * t), 0), np.float32)


def _rust(c: Canvas, tag: str) -> tuple[Arr, Arr]:
    """Rust colour and relief (zero mean)."""
    broad, fine = c.noise(tag + "/b", 4, 90, 0.4), c.noise(tag + "/f", 50, rough=0.1)
    scale = c.voronoi(tag + "/s", c.count(55), c.count(55), c.warp(tag + "/sw", 14, 0.006), borders=False)
    flake = c.random(tag + "/sf", scale) - 0.5
    tone = np.clip(0.45 + 0.16 * broad + 0.10 * fine + 0.18 * flake, 0, 1)
    return ramp(
        tone, "2c130b", "5a2410", "8a3b15", "b0561f", "cc7a35", "d99a5b"
    ), 0.5 * broad + 0.35 * fine + 0.5 * flake


def rusted_metal(c: Canvas) -> Surface:
    """Peeling paint over steel eaten by rust. Wear drives the corroded share."""
    field = c.noise("rust/m", 2, 150, 0.5) + 0.25 * c.noise("rust/m2", 12, 200, 0.3)
    limit = float(np.quantile(field, 1 - (0.12 + 0.72 * c.wear)))
    rust = smoothstep(limit - 0.02, limit + 0.10, field)
    halo = smoothstep(limit - 0.55, limit + 0.05, field) * (1 - rust)
    deep = smoothstep(limit + 0.5, limit + 1.5, field)
    rust_color, relief = _rust(c, "rust")
    drip = smoothstep(0.5, 2, c.noise("rust/drip", 10, 160, 0.6, (1, 14)))
    broad = c.noise("rust/broad", 3, 60, 0.5)
    paint = ramp(np.clip(0.5 + 0.13 * broad, 0, 1), "36555a", "4a6d70", "648684", "86a39c")
    scr = _scratches(c, "rust/scr", 90)
    bare = np.clip(scr * 1.4, 0, 1) * (1 - rust)
    paint = mix(paint, hexa("9a9a98")[0], bare)
    paint = mix(paint, hexa("7d4a28")[0], np.clip(0.6 * halo + 0.35 * drip * c.wear, 0, 1))
    color = mix(paint, mix(rust_color, rust_color * 0.6, deep), rust)
    blister = blur(rust, 0.004)
    height = 0.6 + 0.10 * blister * (1 - rust) - 0.12 * rust + 0.09 * relief * rust - 0.2 * deep
    height += 0.012 * broad + 0.008 * c.noise("rust/orange", 60, 240, 0.4) - 0.05 * scr
    rough = mix(0.42 + 0.05 * broad + 0.2 * halo, 0.88 + 0.05 * relief, rust)
    metal = np.clip(0.9 * bare + 0.0 * rust, 0, 1)
    return Surface(color, height, np.clip(rough, 0, 1), 0.018 / c.density, metal)


def _panel_metal(c: Canvas, tag: str, tone: Arr) -> tuple[Arr, Arr]:
    """Bare steel colour and roughness from a 0..1 tone."""
    smear = c.noise(tag + "/smear", 2, 60, 0.4)
    brushed = c.noise(tag + "/brush", 40, 600, 0.0, (40, 1))
    color = ramp(np.clip(tone + 0.06 * smear + 0.05 * brushed, 0, 1), "6f7377", "8f9396", "b0b3b4", "cdcfce")
    return color, np.clip(0.34 + 0.07 * smear + 0.035 * brushed, 0.05, 1)


def metal_plates(c: Canvas) -> Surface:
    """Riveted steel plates with rust creeping from the seams."""
    rows = c.count(3, least=1)
    cells = c.courses(
        "plate",
        rows,
        c.count(2),
        None,
        (0.2, 0.12),
        0.5,
        0.0,
        radius=0.008 / c.density,
        gap=0.007 / c.density,
    )
    edge = cells.edge * c.density
    inside = smoothstep(-0.0005, 0.001, edge)
    bevel = smoothstep(0, 0.005, edge)
    pitch = 0.055 / c.density
    inset = 0.021 / c.density
    ax, ay = np.abs(cells.dx), np.abs(cells.dy)
    hx, hy = cells.width / 2 - inset, cells.height / 2 - inset

    def nearest(pos: Arr, half: Arr) -> Arr:
        """Distance to evenly spaced rivets running from -half to +half."""
        steps = np.maximum(1, np.round(2 * half / pitch))
        step = 2 * half / steps
        t = np.clip(np.round((pos + half) / step), 0, steps) * step - half
        return np.asarray(pos - t)

    d1 = np.hypot(nearest(cells.dx, hx), ay - hy)
    d2 = np.hypot(ax - hx, nearest(cells.dy, hy))
    d = np.minimum(d1, d2) * c.density
    rivet = np.sqrt(np.clip(1 - (d / 0.0075) ** 2, 0, 1))
    head = smoothstep(0.0078, 0.0068, d)
    dents = c.noise("plate/dent", 3, 20, 0.9)
    pits = smoothstep(1.6, 2.6, c.noise("plate/pit", 40, 260, 0.3))
    scr = _scratches(c, "plate/scr", 170)
    height = mix(0.12, 0.5 + 0.06 * c.random("plate/h", cells) + 0.10 * bevel + 0.028 * dents, inside)
    height = height + 0.27 * rivet - 0.05 * np.exp(-(((d - 0.0092) / 0.0016) ** 2)) * inside
    height = height - 0.03 * pits * c.wear - 0.025 * scr
    color, rough = _panel_metal(c, "plate", 0.25 + 0.4 * c.random("plate/tone", cells) + 0.1 * dents)
    near = np.exp(-np.maximum(edge, 0) / 0.012) + 0.9 * np.exp(-np.maximum(d - 0.0075, 0) / 0.005) * (
        1 - head
    )
    field = c.noise("plate/rust", 4, 200, 0.4)
    rust = smoothstep(1.95 - 1.25 * c.wear, 2.35 - 1.25 * c.wear, 0.75 * field + near + 0.35 * pits) * min(
        1, 3 * c.wear
    )
    rust_color, relief = _rust(c, "plate")
    soot = np.clip(0.55 * near * (0.6 + 0.3 * field), 0, 1) * min(1, 0.4 + c.wear)
    color = mix(color, color * 0.45, soot) + 0.10 * scr[..., None]
    color = mix(color, rust_color, rust)
    color = mix(hexa("1d1a18")[0], color, np.maximum(inside, head))
    height = height + 0.02 * relief * rust
    rough = mix(rough + 0.22 * soot, 0.9, rust)
    metal = np.clip((1 - rust) * np.maximum(inside, head), 0, 1)
    return Surface(np.clip(color, 0, 1), height, np.clip(rough, 0, 1), 0.026 / c.density, metal)


def diamond_plate(c: Canvas) -> Surface:
    """Anti-slip tread plate: alternating raised lozenges."""
    k = c.count(9, even=True)
    x, y = c.u * k, c.v * k
    parity = (np.floor(x) + np.floor(y)) % 2
    fx, fy = x % 1 - 0.5, y % 1 - 0.5
    a, b = np.where(parity == 0, fx + fy, fx - fy) * 0.7071, np.where(parity == 0, fx - fy, fx + fy) * 0.7071
    lens = 1 - np.sqrt((np.abs(a) / 0.56) ** 2.0 + (np.abs(b) / 0.135) ** 1.5 + 1e-9)
    bump = smoothstep(0, 0.42, lens)
    dents = c.noise("tread/dent", 2, 24, 0.9)
    scr = _scratches(c, "tread/scr", 260)
    height = 0.3 + 0.55 * bump + 0.022 * dents - 0.02 * scr + 0.01 * c.noise("tread/f", 80, rough=0.1)
    color, rough = _panel_metal(c, "tread", 0.45 + 0.05 * dents + 0.18 * bump * c.wear)
    grime = np.clip(
        squash(c.noise("tread/gr", 3, 120, 0.35)) + 0.5 * np.exp(-np.abs(lens) / 0.12) - 0.25, 0, 1
    )
    grime *= (1 - 0.85 * bump) * min(1, 1.5 * c.wear)
    rust_color, _ = _rust(c, "tread")
    rust = (
        smoothstep(1.5, 2.1, c.noise("tread/r", 4, 200, 0.4) + 0.6 * np.exp(-np.abs(lens) / 0.1))
        * c.wear
        * (1 - bump)
    )
    color = mix(mix(color, hexa("2f2a25")[0], 0.75 * grime), rust_color, 0.85 * rust)
    color = color + 0.08 * scr[..., None]
    rough = np.clip(rough + 0.4 * grime + 0.4 * rust - 0.10 * bump * c.wear, 0.12, 1)
    return Surface(
        np.clip(color, 0, 1), height, rough, 0.02 / c.density, np.clip(1 - 0.75 * grime - rust, 0, 1)
    )


def scifi_panels(c: Canvas) -> Surface:
    """Hull plating: recursively divided panels, vents, bolts and light strips."""
    grid = 24
    repeat = max(1, round(c.density * 1.0))
    u, v = (c.u * repeat) % 1, (c.v * repeat) % 1
    px = 1 / (c.n / repeat)
    rng = c.rng("scifi")
    rects: list[tuple[int, int, int, int]] = []

    def divide(x0: int, y0: int, x1: int, y1: int, level: int) -> None:
        w, h = x1 - x0, y1 - y0
        if max(w, h) <= 4 or (max(w, h) <= 11 and rng.random() < 0.42):
            rects.append((x0, y0, x1, y1))
        elif w > h or (w == h and rng.random() < 0.5):
            m = x0 + int(rng.integers(2, w - 1))
            divide(x0, y0, m, y1, level + 1)
            divide(m, y0, x1, y1, level + 1)
        else:
            m = y0 + int(rng.integers(2, h - 1))
            divide(x0, y0, x1, m, level + 1)
            divide(x0, m, x1, y1, level + 1)

    divide(0, 0, grid, grid, 0)
    height, tone = flat(c, 0.1), flat(c, 0)
    accent, dark, light, edge = (flat(c, 0) for _ in range(4))

    def box(cx: float, cy: float, hw: float, hh: float, cut: float) -> Arr:
        """Signed inside distance to a chamfered box."""
        qx, qy = hw - np.abs(u - cx), hh - np.abs(v - cy)
        return np.asarray(np.minimum(np.minimum(qx, qy), (qx + qy - cut) * 0.7071))

    for x0, y0, x1, y1 in rects:
        cx, cy = (x0 + x1) / 2 / grid, (y0 + y1) / 2 / grid
        hw, hh = (x1 - x0) / 2 / grid - 0.0024, (y1 - y0) / 2 / grid - 0.0024
        cut = float(rng.choice([0.004, 0.004, 0.016, 0.026])) if min(hw, hh) > 0.04 else 0.004
        kind = rng.random()
        level = float(rng.uniform(0.42, 0.62))
        d = box(cx, cy, hw, hh, cut)
        m = smoothstep(-px * 0.6, px * 0.6, d)
        z = level + 0.13 * smoothstep(0, 0.006, d)
        shade, colored, black, lamp = (
            float(rng.uniform(0.3, 0.75)),
            0.0,
            flat(c, 0),
            flat(c, 0),
        )
        area = min(hw, hh)
        if kind < 0.30 and area > 0.035:  # raised or sunk inner plate
            inner = box(cx, cy, hw - 0.017, hh - 0.017, cut)
            z = z + float(rng.choice([-0.14, 0.12])) * smoothstep(0, 0.004, inner)
            colored = float(rng.random() < 0.6)
        elif kind < 0.55 and 0.03 < area < 0.11:  # vent
            inner = smoothstep(0, 0.003, box(cx, cy, hw - 0.018, hh - 0.018, 0.006))
            wide = hw > hh
            t = ((v - cy) if wide else (u - cx)) * 62
            slat = smoothstep(0.1, 0.35, np.abs(t % 1 - 0.5))
            z, black = z - inner * (0.3 - 0.26 * slat), inner * (1 - 0.75 * slat)
        elif kind < 0.74:  # light strip
            along_u = hw > hh
            lw, lh = (hw * 0.62, min(0.0058, hh * 0.3)) if along_u else (min(0.0058, hw * 0.3), hh * 0.62)
            frame = box(cx, cy, lw + 0.006, lh + 0.006, 0.004)
            z = z - 0.12 * smoothstep(0, 0.003, frame)
            black = smoothstep(-px, px, frame)
            lamp = smoothstep(0, 0.0022, box(cx, cy, lw, lh, 0.002))
        elif kind < 0.86:
            colored = 1.0
        if area > 0.035:  # corner bolts
            q = np.hypot(hw - np.abs(u - cx) - 0.0125 - cut * 0.3, hh - np.abs(v - cy) - 0.0125 - cut * 0.3)
            bolt = smoothstep(0.0044, 0.0036, q)
            z = (
                z
                - 0.08 * smoothstep(0.0062, 0.005, q)
                + 0.12 * bolt * (1 - 0.6 * smoothstep(0.0022, 0.0014, q))
            )
            black = np.maximum(black, 0.45 * smoothstep(0.0062, 0.0045, q))
        height, tone = mix(height, z, m), mix(tone, shade, m)
        accent, dark, light = mix(accent, colored, m), mix(dark, black, m), mix(light, lamp, m)
        edge = np.maximum(edge, m * np.clip(d, 0, 1))
    smear = c.noise("scifi/smear", 2, 80, 0.35)
    base = ramp(np.clip(tone * 0.8 + 0.05 * smear, 0, 1), "3c4148", "565d66", "737b85", "959da5")
    paint = ramp(np.clip(tone + 0.05 * smear, 0, 1), "8f3f12", "b9571a", "d2702a")
    color = mix(base, paint, accent)
    scr = _scratches(c, "scifi/scr", 130)
    curve = cavity(height, 0.004)
    worn = smoothstep(0.62, 1.0, curve + 0.35 * c.noise("scifi/worn", 10, 200, 0.3) - 0.25) * min(
        1, 1.6 * c.wear
    )
    worn = np.clip(worn + 0.7 * scr, 0, 1) * (1 - dark)
    grime = smoothstep(0.1, 0.9, -curve + 0.2 * smear) * min(1, 0.35 + c.wear)
    drip = smoothstep(0.6, 2.2, c.noise("scifi/drip", 9, 160, 0.6, (1, 12))) * c.wear
    color = mix(color, hexa("b4b9bd")[0], worn)
    color = mix(color, color * 0.3, np.clip(0.75 * grime + 0.4 * drip, 0, 1))
    color = mix(color, hexa("14161a")[0], dark * 0.85)
    color = mix(hexa("0c0d10")[0], color, smoothstep(0, 0.002, edge))
    emissive = light[..., None] * np.array(hexa("49d6ff")[0]) * (0.85 + 0.15 * squash(smear))[..., None]
    color = mix(color, hexa("9fe8ff")[0], light)
    rough = np.clip(0.4 + 0.05 * smear + 0.3 * grime - 0.08 * worn + 0.12 * drip, 0.08, 1)
    metal = np.clip(0.35 + 0.65 * worn - 0.3 * accent - 0.3 * grime, 0, 1) * (1 - light)
    height = height - 0.012 * scr + 0.004 * smear
    return Surface(
        np.clip(color, 0, 1),
        height,
        mix(rough, 0.2, light),
        0.024 / repeat,
        metal,
        emissive.astype(np.float32),
    )
