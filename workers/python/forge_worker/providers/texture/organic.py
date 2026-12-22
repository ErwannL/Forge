"""Ground, vegetation, wood, cloth and other natural surfaces."""

from __future__ import annotations

import numpy as np

from .field import Arr, Canvas, blur, hexa, mix, ramp, sample, smoothstep, squash
from .surface import Surface, weather


def _grain(c: Canvas, tag: str, along: Arr, across: Arr, shift: Arr, pitch: float) -> tuple[Arr, Arr, Arr]:
    """Wood figure: (late wood 0..1, fibre noise, slow variation). `shift` decorrelates the boards."""
    u, v = along + shift, across + shift * 7.31
    slow = sample(c.noise(tag + "/slow", 1.2, 10, 1.0, (4, 1)), u, v)
    wobble = sample(c.noise(tag + "/wob", 6, 60, 0.9, (9, 1)), u, v)
    ring = across * pitch * c.density + 1.7 * slow + 0.16 * wobble
    saw = ring % 1
    late = smoothstep(0.25, 0.93, saw) * (1 - smoothstep(0.93, 1.0, saw))
    fibre = sample(c.noise(tag + "/fib", 60, 700, 0.0, (28, 1)), u, v)
    return late, fibre, slow


def wood_planks(c: Canvas) -> Surface:
    rows = c.count(5, least=1)
    cells = c.courses(
        "plank",
        rows,
        1 if c.density < 0.75 else 2,
        c.warp("plank", 3, 0.0006, 20),
        (0.35, 0.1),
        0.5,
        1,
        radius=0.0035 / c.density,
        gap=0.006 / c.density,
    )
    edge = (cells.edge + 0.0008 * c.noise("plank/edge", 10, 120, 0.4, (4, 1)) / c.density) * c.density
    inside = smoothstep(-0.0004, 0.0016, edge)
    dome = 1 - np.exp(-np.maximum(edge, 0) / 0.0045)
    shift = c.random("plank/shift", cells)
    # One knot per board, sometimes; the figure bends around it.
    kx = (c.random("plank/kx", cells) - 0.5) * cells.width * 0.8
    ky = (c.random("plank/ky", cells) - 0.5) * cells.height * 0.55
    size = (0.010 + 0.012 * c.random("plank/ks", cells)) / c.density * (c.random("plank/kp", cells) < 0.6)
    rx, ry = (cells.dx - kx) * 0.45, cells.dy - ky
    r = np.sqrt(rx * rx + ry * ry) / (size + 1e-6)
    bend = np.sign(ry) * size * 1.7 * np.exp(-r / 2.2)
    late, fibre, slow = _grain(c, "plank", c.u, cells.dy - bend, shift, 34)
    core = smoothstep(1.15, 0.75, r) * (size > 0)
    knot_rings = 0.5 + 0.5 * np.sin(r * 16 + fibre * 0.4)
    split = smoothstep(
        2.2 - 0.9 * c.wear,
        2.7 - 0.9 * c.wear,
        sample(c.noise("plank/split", 26, 200, 0.6, (22, 1)), c.u + shift, c.v),
    ) * min(1, 2 * c.wear)
    height = (
        0.62 + 0.2 * dome + 0.12 * c.random("plank/h", cells) - 0.07 * late + 0.028 * fibre - 0.35 * split
    )
    height += (cells.dy * (c.random("plank/tilt", cells) - 0.5) * 1.6) * c.density - 0.04 * core * knot_rings
    height = mix(0.05, height, inside)
    tone = 0.2 + 0.5 * c.random("plank/tone", cells) + 0.10 * slow + 0.045 * fibre - 0.30 * late + 0.12
    color = ramp(np.clip(tone, 0, 1), "4a2d1a", "6e4527", "8f6038", "ad7d4d", "c79c69")
    color = mix(color, ramp(0.55 * knot_rings, "2e1a0f", "5c3820", "7a4c2b"), 0.85 * core)
    gray = smoothstep(0.1, 1.9, c.noise("plank/gray", 2, 70, 0.4, (3, 1)) + 1.2 * c.wear - 0.3) * c.wear
    luma = color.mean(-1, keepdims=True)
    color = mix(color, luma * np.array([1.06, 1.02, 0.95]) * 1.12, 0.75 * gray)
    nail_x = cells.width / 2 - np.abs(cells.dx) - 0.016 / c.density
    nail_y = np.abs(cells.dy) - cells.height * 0.28
    nail = np.sqrt(nail_x**2 + nail_y**2) * c.density
    head = smoothstep(0.0048, 0.0036, nail)
    color = mix(color, color * 0.6, np.exp(-nail / 0.006) * 0.8)
    color = mix(color, hexa("4a4744")[0], head)
    height = height - 0.10 * np.exp(-((nail / 0.0055) ** 4)) + 0.08 * head
    color = mix(hexa("120c08")[0], color * (1 - 0.6 * split[..., None]), inside)
    s = Surface(
        color, height, mix(0.95, 0.62 + 0.12 * gray + 0.06 * late + 0.03 * fibre, inside), 0.017 / c.density
    )
    return weather(c, s, "231710", 0.5, "d0ac7c", 0.3, 0.005)


def bark(c: Canvas) -> Surface:
    """Vertical plates separated by deep fissures."""
    uv = c.warp("bark", 3, 0.010, 40, 0.95)
    a = c.voronoi("bark/a", c.count(10), c.count(3), uv, 0.95, squeeze=0.3)
    b = c.voronoi("bark/b", c.count(15), c.count(7), c.warp("bark/b", 4, 0.012, 50, 1.0), 0.95, squeeze=0.55)
    ea, eb = a.edge * c.density, b.edge * c.density
    fissure = 1 - np.exp(-np.maximum(ea - 0.004, 0) / 0.011)
    minor = 1 - np.exp(-np.maximum(eb - 0.001, 0) / 0.007)
    flakes = np.floor((c.noise("bark/flake", 7, 90, 0.75, (1, 2.4)) + 3) * 2.4) / 2.4 - 3
    fibre = c.noise("bark/fibre", 40, 500, 0.15, (1, 7))
    rough_n = c.noise("bark/rough", 25, 260, 0.35)
    height = 0.62 * fissure * (0.8 + 0.35 * c.random("bark/h", a)) + 0.2 * minor * fissure
    height += fissure * (0.055 * flakes + 0.03 * fibre + 0.035 * rough_n) + 0.02 * fibre
    tone = (
        0.22
        + 0.5 * fissure * minor
        + 0.10 * flakes
        + 0.055 * fibre
        + 0.05 * rough_n
        + 0.16 * (c.random("bark/t", b) - 0.5)
    )
    color = ramp(np.clip(tone, 0, 1), "1e1611", "42332a", "675646", "87745f", "a99a84")
    lichen = smoothstep(1.0, 1.8, c.noise("bark/lichen", 4, 160, 0.4)) * fissure * min(1, 1.6 * c.wear)
    color = mix(color, ramp(squash(rough_n), "6f7a55", "a3aa84"), 0.6 * lichen)
    s = Surface(color, height + 0.02 * lichen, 0.9 + 0.03 * rough_n, 0.045 / c.density)
    return weather(c, s, "1c140e", 0.5, "b39c82", 0.35)


def grass(c: Canvas) -> Surface:
    """Thousands of overlapping blades above soil."""
    soil, soil_color = _soil(c, "grass")
    clump = c.noise("grass/clump", 2, 14, 0.8)
    height = 0.12 + 0.10 * soil
    color = soil_color * 0.55
    rough = np.full_like(height, 0.95)
    dry_share = 0.05 + 0.3 * c.wear
    for layer, (number, length, width, lift) in enumerate(
        (
            (4200, (0.05, 0.10), 0.0050, 0.60),
            (3200, (0.06, 0.12), 0.0046, 0.82),
            (1500, (0.07, 0.14), 0.0042, 1.0),
        )
    ):
        z, t, s, ids = c.strokes(f"grass/{layer}", number, length, width, 0.35, lift=lift)
        z = z * (0.86 + 0.10 * np.tanh(clump))
        m = smoothstep(0.0, 0.05, z - height) * (ids >= 0)
        pick = c.rng(f"grass/c{layer}").random((int(ids.max()) + 2, 2), np.float32)[ids]
        tone = 0.02 + 0.23 * layer + 0.24 * pick[..., 0] + 0.28 * t + 0.05 * clump
        blade = ramp(np.clip(tone, 0, 1), "1c3410", "2f5217", "477322", "659036", "8fae52", "b4c574")
        dry = smoothstep(dry_share + 0.02, dry_share - 0.02, pick[..., 1])
        blade = mix(blade, ramp(np.clip(tone, 0, 1), "57461f", "92793b", "c7af6c"), 0.85 * dry)
        blade *= (1 - 0.22 * np.exp(-((s / 0.18) ** 2)) + 0.10 * s)[..., None]
        color = mix(color, blade, m)
        height = mix(height, z, m)
        rough = mix(rough, 0.55 + 0.1 * pick[..., 0], m)
    return Surface(np.clip(color, 0, 1), height, rough, 0.03 / c.density)


def _soil(c: Canvas, tag: str) -> tuple[Arr, Arr]:
    """Crumbly earth: (height about 0..1, colour)."""
    broad = c.noise(tag + "/soil", 3, 60, 0.55)
    crumbs = c.specks(tag + "/crumb", 42, 0.6, 0.62, c.warp(tag + "/cw", 20, 0.004))
    fine_crumbs = c.specks(tag + "/crumb2", 110, 0.75, 0.6)
    grit = c.noise(tag + "/grit", 70, rough=0.1)
    height = (
        0.42 + 0.13 * broad + 0.24 * np.sqrt(crumbs.edge) + 0.10 * np.sqrt(fine_crumbs.edge) + 0.035 * grit
    )
    tone = (
        0.42 + 0.13 * broad + 0.05 * grit + 0.22 * (c.random(tag + "/ct", crumbs) - 0.4) * (crumbs.edge > 0)
    )
    color = ramp(
        np.clip(tone + 0.1 * fine_crumbs.edge, 0, 1), "33241a", "4c3727", "674c36", "836549", "9c7f60"
    )
    return np.asarray(height), color


def dirt(c: Canvas) -> Surface:
    height, color = _soil(c, "dirt")
    grit = c.noise("dirt/g", 60, rough=0.2)
    rough = 0.92 + 0.03 * grit
    for i, (cells, share, size, rise) in enumerate(((30, 0.3, 0.42, 0.3), (12, 0.2, 0.34, 0.5))):
        stones = c.specks(f"dirt/p{i}", cells, share, size, c.warp(f"dirt/pw{i}", 12, 0.0045, 40, 1.2))
        bump = np.sqrt(np.clip(1 - (1 - stones.edge) ** 2.6, 0, 1))
        m = smoothstep(0.02, 0.16, stones.edge)
        height = mix(
            height, 0.40 + rise * (0.35 + 0.5 * c.random(f"dirt/h{i}", stones)) * bump + 0.012 * grit, m
        )
        stone = ramp(
            np.clip(c.random(f"dirt/c{i}", stones) + 0.06 * grit, 0, 1),
            "5b544c",
            "7d7468",
            "9b9080",
            "b5a997",
        )
        color, rough = mix(color, stone, m), mix(rough, 0.72, m)
    crack = c.cracks("dirt/crack", 6, 0.003, 0.7 * c.wear)
    height = height - 0.2 * crack
    color = color * (1 - 0.45 * crack[..., None])
    return weather(c, Surface(color, height, rough, 0.045 / c.density), "261a12", 0.7)


def gravel(c: Canvas) -> Surface:
    height, color = _soil(c, "gravel")
    height, rough = height * 0.4, np.full((c.n, c.n), 0.95, np.float32)
    grit = c.noise("gravel/g", 70, rough=0.1)
    for i in range(7):
        k = (30, 26, 23, 20, 18, 16, 13)[i]
        stones = c.specks(f"gravel/p{i}", k, 0.8, 0.62, c.warp(f"gravel/w{i}", 8, 0.0045, 24, 1.3))
        bump = np.sqrt(np.clip(1 - (1 - stones.edge) ** 2.2, 0, 1))
        z = 0.16 + 0.075 * i + (0.22 + 0.16 * c.random(f"gravel/h{i}", stones)) * bump
        z += _tilted(c, f"gravel/t{i}", stones.dx, stones.dy, stones, 5)
        m = smoothstep(0.0, 0.03, z - height) * smoothstep(0.01, 0.08, stones.edge)
        tone = c.random(f"gravel/c{i}", stones) + 0.05 * grit + 0.12 * (bump - 0.6)
        stone = ramp(np.clip(tone, 0, 1), "57534f", "77716a", "918779", "a89c8d", "c2b8a9")
        warm = c.random(f"gravel/warm{i}", stones) > 0.78
        stone = mix(stone, stone * np.array([1.08, 0.9, 0.74]), warm.astype(np.float32))
        height, color, rough = mix(height, z, m), mix(color, stone, m), mix(rough, 0.74, m)
    return weather(c, Surface(color, height + 0.008 * grit, rough, 0.06 / c.density), "2b2520", 0.7)


def _tilted(c: Canvas, tag: str, dx: Arr, dy: Arr, cells: object, amount: float) -> Arr:
    a, b = c.random(tag + "x", cells), c.random(tag + "y", cells)  # type: ignore[arg-type]
    return np.asarray(((a - 0.5) * dx + (b - 0.5) * dy) * amount * c.density)


def sand(c: Canvas) -> Surface:
    """Wind ripples with forks, plus individual grains."""
    phase = c.noise("sand/phase", 1, 7, 1.3, (0.8, 1.1))
    fork = c.noise("sand/fork", 4, 30, 0.9)
    k = c.count(16)
    t = (c.v * k + 0.55 * phase + 0.06 * fork) % 1
    ripple = np.where(t < 0.68, smoothstep(0, 0.68, t), 1 - smoothstep(0.68, 1, t))
    ripple = blur(ripple, 0.0025 / c.density)
    dunes = c.noise("sand/dune", 1, 5, 1.0)
    strength = 0.55 + 0.45 * squash(c.noise("sand/str", 1.5, 7))
    grain = c.noise("sand/grain", 170, rough=-0.8)
    height = 0.3 + 0.42 * ripple * strength + 0.08 * dunes + 0.022 * grain
    tone = 0.45 + 0.17 * (ripple - 0.5) * strength + 0.05 * dunes + 0.085 * grain
    color = ramp(np.clip(tone, 0, 1), "a57f50", "c39e6b", "d6b583", "e4ca9d", "f1dfbb")
    dark = smoothstep(2.0, 2.8, c.noise("sand/dark", 190, rough=-0.8))
    color = mix(color, hexa("6e573c")[0], 0.55 * dark)
    pebble = c.specks("sand/pebble", 24, 0.06 * min(1, 2.5 * c.wear), 0.2)
    m = smoothstep(0.05, 0.3, pebble.edge)
    color = mix(color, ramp(c.random("sand/pc", pebble), "7e6c57", "bba78d"), m)
    height = height + 0.2 * np.sqrt(pebble.edge)
    return Surface(color, height, 0.88 + 0.03 * grain, 0.028 / c.density)


def snow(c: Canvas) -> Surface:
    drift = c.noise("snow/drift", 1.5, 16, 1.1)
    lumps = c.noise("snow/lump", 7, 50, 1.2)
    crust = c.noise("snow/crust", 60, rough=0.25)
    clods = c.specks("snow/clod", 20, 0.16 + 0.25 * c.wear, 0.34, c.warp("snow/cw", 14, 0.008))
    height = 0.5 + 0.15 * drift + 0.035 * lumps + 0.006 * crust + 0.09 * np.sqrt(clods.edge)
    shade = np.clip(0.62 + 0.16 * drift + 0.07 * lumps + 0.035 * crust, 0, 1)
    color = ramp(shade, "bccde3", "d6e2f0", "e9f0f7", "f6f9fc", "fdfefe")
    sparkle = smoothstep(2.4, 3.0, c.noise("snow/spark", 220, rough=-0.9))
    rough = np.clip(0.68 + 0.05 * lumps - 0.5 * sparkle, 0.12, 1)
    dust = smoothstep(1.2, 2.6, c.noise("snow/dust", 3, 200, 0.2)) * c.wear
    color = mix(color, hexa("a99f92")[0], 0.35 * dust)
    return Surface(np.clip(color + 0.05 * sparkle[..., None], 0, 1), height, rough, 0.05 / c.density)


def ice(c: Canvas) -> Surface:
    """Frozen lake: deep blue volume, white fracture planes, trapped bubbles."""
    deep = c.noise("ice/deep", 1.2, 40, 0.8)
    big = c.voronoi("ice/a", c.count(3), c.count(3), c.warp("ice/a", 3, 0.022, 90, 1.15), 0.95)
    mid = c.voronoi("ice/b", c.count(8), c.count(8), c.warp("ice/b", 4, 0.013, 90, 1.15), 0.95)
    small = c.voronoi("ice/c", c.count(19), c.count(19), c.warp("ice/c", 5, 0.008, 90, 1.15), 0.95)
    show_mid = smoothstep(-0.2, 0.7, c.noise("ice/mm", 2, 12))
    show_small = smoothstep(0.3, 1.1, c.noise("ice/sm", 2, 14))
    ea, eb, ec = (x.edge * c.density for x in (big, mid, small))
    line = (
        np.exp(-ea / 0.0022) + 0.75 * show_mid * np.exp(-eb / 0.0014) + 0.5 * show_small * np.exp(-ec / 0.001)
    )
    # One-sided haze: fracture planes dive obliquely below the surface.
    side = squash(1.5 * c.noise("ice/side", 2, 20))
    haze = 0.5 * np.exp(-ea / 0.028) * side + 0.35 * show_mid * np.exp(-eb / 0.016) * (1 - side)
    haze *= 0.65 + 0.35 * squash(c.noise("ice/streak", 20, 260, 0.3))
    color = ramp(squash(0.9 * deep), "0f3f5c", "1d6486", "3c8dab", "74b7cb", "a9d6df")
    bubbles = c.specks("ice/bub", 48, 0.35, 0.36)
    ring = (
        smoothstep(0.02, 0.25, bubbles.edge) * (1 - 0.55 * smoothstep(0.35, 0.8, bubbles.edge)) * show_small
    )
    frost = smoothstep(0.5, 1.9, c.noise("ice/frost", 3, 240, 0.35)) * (0.35 + 0.65 * c.wear)
    white = np.clip(0.8 * np.minimum(line, 1) + haze + 0.45 * ring + 0.55 * frost, 0, 1)
    color = mix(color, hexa("e8f5f8")[0], white)
    height = 0.6 + 0.045 * deep - 0.10 * np.minimum(line, 1) + 0.03 * frost
    height += 0.025 * c.noise("ice/surf", 8, 80, 0.8) + 0.035 * c.random("ice/h", big)
    rough = np.clip(0.07 + 0.4 * frost + 0.35 * np.minimum(line, 1), 0, 1)
    return Surface(color, height, rough, 0.012 / c.density)


def lava(c: Canvas) -> Surface:
    """Cooling basalt crust over molten rock."""
    uv = c.warp("lava", 2, 0.026, 50, 1.1)
    big = c.voronoi("lava/a", c.count(4), c.count(4), uv, 0.9, 0.03)
    mid = c.voronoi("lava/b", c.count(10), c.count(10), c.warp("lava/b", 4, 0.014, 60, 1.05), 0.95, 0.02)
    heat_map = c.noise("lava/heat", 1.5, 14, 0.9)
    ea, eb = big.edge * c.density, mid.edge * c.density
    width = 0.017 * (0.45 + 0.9 * squash(1.2 * heat_map))
    thin = 0.0004 + 0.0055 * smoothstep(-0.5, 1.5, heat_map)
    open_a, open_b = smoothstep(width * 1.25, width * 0.55, ea), smoothstep(thin * 1.4, thin * 0.4, eb)
    molten = np.maximum(open_a, 0.85 * open_b)
    ropes = c.ridged("lava/rope", 9, 4, 0.6)
    fine = c.noise("lava/fine", 45, rough=0.25)
    plate = 1 - np.exp(-np.maximum(np.minimum(ea - width, 1.6 * (eb - thin)), 0) / 0.012)
    crust = (
        0.4
        + 0.27 * plate
        + 0.14 * c.random("lava/h", big)
        + 0.12 * c.random("lava/h2", mid)
        + 0.2 * ropes
        + 0.03 * fine
    )
    flow = c.noise("lava/flow", 8, 90, 0.8)
    height = mix(crust, 0.2 + 0.02 * flow, molten)
    color = ramp(
        np.clip(0.3 + 0.35 * (ropes - 0.4) + 0.08 * fine + 0.2 * c.random("lava/t", mid), 0, 1),
        "14100f",
        "272120",
        "3e3734",
        "5b524d",
    )
    glow_near = np.exp(-np.maximum(np.minimum(ea - width, 2.5 * np.maximum(eb - thin, 0) + 0.01), 0) / 0.009)
    temp = np.clip(molten * (0.62 + 0.13 * flow + 0.22 * open_a) + 0.10 * squash(heat_map) * molten, 0, 1)
    hot = ramp(temp, "1a0100", "7a0f02", "d63a04", "fd7a0d", "ffc23a", "fff0a8")
    embers = 0.32 * glow_near * (1 - molten) * squash(heat_map + fine)
    emissive = hot * smoothstep(0.02, 0.4, molten)[..., None] + embers[..., None] * np.array(
        [0.9, 0.16, 0.02]
    )
    color = mix(color, hot * 0.8, molten)
    return Surface(
        color,
        height,
        mix(0.86, 0.45, molten),
        0.06 / c.density,
        emissive=np.clip(emissive, 0, 1).astype(np.float32),
    )


def fabric(c: Canvas) -> Surface:
    """Plain weave with twisted yarns and slubs."""
    k = c.count(34, even=True)
    wu, wv = c.warp("cloth", 3, 0.0022, 30, 0.7)
    x, y = wu * k, wv * k
    thick_u = 0.42 + 0.05 * c.noise("cloth/su", 6, 90, 0.4, (9, 1))
    thick_v = 0.42 + 0.05 * c.noise("cloth/sv", 6, 90, 0.4, (1, 9))
    parity = np.where((np.floor(x) + np.floor(y)) % 2 == 0, 1.0, -1.0)
    fx, fy = x % 1 - 0.5, y % 1 - 0.5
    over = parity * np.cos(np.pi * fx) * 0.5  # weft (along u) goes over on even cells
    weft_r, warp_r = np.clip(1 - (fy / thick_u) ** 2, 0, 1), np.clip(1 - (fx / thick_v) ** 2, 0, 1)
    weft_h = np.where(weft_r > 0, np.sqrt(weft_r) * 0.55 + over, -1)
    warp_h = np.where(warp_r > 0, np.sqrt(warp_r) * 0.55 - parity * np.cos(np.pi * fy) * 0.5, -1)
    is_weft = weft_h > warp_h
    twist_u = 0.5 + 0.5 * np.sin(2 * np.pi * (x * 1.0 + fy * 1.6) * 2)
    twist_v = 0.5 + 0.5 * np.sin(2 * np.pi * (y * 1.0 + fx * 1.6) * 2)
    twist = np.where(is_weft, twist_u, twist_v)
    fuzz = c.noise("cloth/fuzz", 120, rough=0.0)
    height = 0.45 + 0.4 * np.maximum(np.maximum(weft_h, warp_h), -0.7) + 0.05 * twist + 0.025 * fuzz
    rng = c.rng("cloth/yarn")
    row, col = np.floor(y).astype(np.int32) % k, np.floor(x).astype(np.int32) % k
    yarn = np.where(is_weft, rng.random(k).astype(np.float32)[row], rng.random(k).astype(np.float32)[col])
    fold = c.noise("cloth/fold", 1.5, 8, 1.0)
    tone = 0.42 + 0.26 * (yarn - 0.5) + 0.12 * twist + 0.05 * fuzz + 0.04 * fold + 0.16 * (height - 0.6)
    color = ramp(np.clip(tone, 0, 1), "2b3a4f", "3f5470", "5b7391", "7f95ad", "a9b8c6")
    faded = smoothstep(0.2, 1.8, c.noise("cloth/fade", 2, 40, 0.6)) * c.wear
    color = mix(color, color * 0.6 + 0.36, 0.5 * faded)
    s = Surface(color, height + 0.05 * fold, 0.9 + 0.03 * fuzz, 0.014 / c.density)
    return weather(c, s, "22262c", 0.4, radius=0.004)


def leather(c: Canvas) -> Surface:
    uv = c.warp("hide", 7, 0.004, 60, 1.1)
    grain = c.voronoi("hide/a", c.count(64), c.count(64), uv, 0.95, 0.12)
    fine = c.voronoi("hide/b", c.count(130), c.count(130), uv, 0.95, 0.1)
    k = c.count(64)
    ga = 1 - np.exp(-np.maximum(grain.edge * k, 0) / 0.13)
    gb = 1 - np.exp(-np.maximum(fine.edge * 2.05 * k, 0) / 0.12)
    crease = np.minimum(np.abs(c.noise("hide/cr", 3, 30, 0.75)), np.abs(c.noise("hide/cr2", 4, 40, 0.75)))
    folds = np.exp(-crease / 0.045) * smoothstep(-0.6, 0.9, c.noise("hide/cm", 2, 10))
    broad = c.noise("hide/broad", 2, 30, 0.7)
    pores = smoothstep(1.9, 2.8, c.noise("hide/pore", 90, 260, 0.0))
    height = (
        0.4
        + 0.20 * ga * (0.75 + 0.5 * c.random("hide/h", grain))
        + 0.09 * gb
        - 0.2 * folds
        + 0.05 * broad
        - 0.1 * pores
    )
    tone = 0.45 + 0.07 * broad + 0.10 * (ga - 0.6) - 0.16 * folds + 0.08 * (c.random("hide/t", grain) - 0.5)
    color = ramp(np.clip(tone, 0, 1), "2f170d", "522b17", "774223", "965a33", "b57a4c")
    rubbed = smoothstep(0.4, 2.0, c.noise("hide/rub", 2, 50, 0.45) + 0.6 * (ga - 0.6)) * c.wear
    color = mix(color, hexa("c69a6d")[0], 0.5 * rubbed)
    rough = np.clip(0.42 + 0.14 * (1 - ga) + 0.22 * rubbed + 0.05 * broad, 0, 1)
    return weather(c, Surface(color, height, rough, 0.009 / c.density), "1c0e08", 0.5, radius=0.004)
