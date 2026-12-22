"""Stone, brick and other mineral surfaces."""

from __future__ import annotations

import numpy as np

from .field import Arr, Canvas, blur, hexa, mix, ramp, sample, smoothstep, squash
from .surface import Surface, flat, weather


def _rock_relief(c: Canvas, tag: str) -> Arr:
    """Chiselled stone micro relief, roughly zero mean."""
    facets = c.voronoi(tag + "/facet", c.count(26), c.count(26), c.warp(tag + "/fw", 8, 0.012), borders=False)
    tilt = c.random(tag + "/tx", facets) - 0.5, c.random(tag + "/ty", facets) - 0.5
    plane = (facets.dx * tilt[0] + facets.dy * tilt[1]) * 26 * c.density
    return np.asarray(
        0.5 * plane + 0.22 * c.noise(tag + "/m", 10, 200, 0.45) + 0.05 * c.noise(tag + "/f", 90, rough=0)
    )


def _mortar(c: Canvas) -> tuple[Arr, Arr]:
    grit = c.noise("mortar/grit", 90, 500, 0.0)
    lumps = c.noise("mortar/lump", 12, 80, 0.5)
    return 0.5 * lumps + 0.5 * grit, ramp(squash(0.6 * lumps + 0.6 * grit), "6f675c", "978d7e", "b8ae9d")


def _cell_tilt(c: Canvas, tag: str, dx: Arr, dy: Arr, cells: object, amount: float) -> Arr:
    a = c.random(tag + "/ax", cells) - 0.5  # type: ignore[arg-type]
    b = c.random(tag + "/ay", cells) - 0.5  # type: ignore[arg-type]
    return np.asarray((a * dx + b * dy) * amount * c.density)


def stone_wall(c: Canvas) -> Surface:
    uv = c.warp("wall", 3, 0.007, 14, 1.2)
    rows, cols = c.count(5, least=2), c.count(3, least=2)
    stones = c.courses(
        "wall",
        rows,
        cols,
        uv,
        (0.38, 0.28),
        random_stagger=1,
        split=0.3,
        radius=0.018 / c.density,
        gap=0.012 / c.density,
    )
    edge = (stones.edge + 0.0014 * c.noise("wall/chip", 14, 160, 0.5) / c.density) * c.density
    inside = smoothstep(-0.001, 0.0035, edge)
    dome = 1 - np.exp(-np.maximum(edge, 0) / 0.013)
    relief = _rock_relief(c, "wall/rock")
    grit, mortar = _mortar(c)
    tone = c.random("wall/tone", stones)
    body = 0.35 + 0.38 * dome + 0.16 * c.random("wall/h", stones) + 0.13 * relief
    body += _cell_tilt(c, "wall", stones.dx, stones.dy, stones, 1.4)
    crack = c.cracks("wall/crack", 5, 0.0016, 0.45 * c.wear)
    body -= 0.25 * crack
    height = mix(0.2 + 0.05 * grit, body, inside)
    mottle = 0.13 * c.noise("wall/mottle", 5, 90, 0.4) + 0.06 * relief
    color = ramp(np.clip(0.15 + 0.7 * tone + mottle, 0, 1), "4e4d4c", "6f6c67", "8a857c", "a0988a", "b5ab9a")
    warm = smoothstep(0.62, 0.95, c.random("wall/warm", stones))
    color = mix(color, color * np.array([1.1, 0.95, 0.78]), warm)
    specks = smoothstep(1.3, 2.4, c.noise("wall/speck", 120, 420, -0.4))
    color = mix(color, color * 0.62, specks)
    lichen = smoothstep(1.1, 1.9, c.noise("wall/lichen", 4, 140, 0.35)) * inside * min(1, c.wear * 1.3)
    color = mix(color, ramp(squash(grit), "7d8057", "a3a478"), 0.6 * lichen)
    color = mix(mortar, color * (1 - 0.55 * crack[..., None]), inside)
    s = Surface(color, height, mix(0.95, 0.78 + 0.05 * relief, inside), 0.042 / c.density)
    return weather(c, s, "33302a", 0.7, "cfc6b4", 0.35)


def bricks(c: Canvas) -> Surface:
    uv = c.warp("brick", 6, 0.0012, 60)
    rows = c.count(10, even=True)
    cells = c.courses(
        "brick",
        rows,
        max(1, round(rows * 0.4)),
        uv,
        (0.03, 0.0),
        radius=0.004 / c.density,
        gap=0.0125 / c.density,
    )
    edge = (cells.edge + 0.0011 * c.noise("brick/edge", 25, 200, 0.3) / c.density) * c.density
    chip_noise = c.noise("brick/chip", 14, 120, 0.5)
    chipped = smoothstep(
        2.35 - 1.1 * c.wear, 2.6 - 1.0 * c.wear, chip_noise + 1.2 * np.exp(-np.maximum(edge, 0) / 0.007)
    )
    inside = smoothstep(-0.0006, 0.0022, edge) * (1 - 0.85 * chipped)
    dome = 1 - np.exp(-np.maximum(edge, 0) / 0.0035)
    fine = c.noise("brick/fine", 60, 500, 0.15)
    broad = c.noise("brick/broad", 8, 70, 0.6)
    holes = smoothstep(1.7, 2.6, c.noise("brick/hole", 45, 160, 0.2))
    body = 0.55 + 0.22 * dome + 0.13 * c.random("brick/h", cells) + 0.035 * broad + 0.03 * fine - 0.2 * holes
    body += _cell_tilt(c, "brick", cells.dx, cells.dy, cells, 1.6)
    grit, mortar = _mortar(c)
    height = mix(0.3 + 0.045 * grit, body, inside)
    tone = c.random("brick/tone", cells)
    color = ramp(
        np.clip(tone + 0.09 * broad + 0.05 * fine, 0, 1),
        "5c2f27",
        "7d3b2c",
        "96472f",
        "a75437",
        "b96b48",
        "a4634a",
    )
    burnt = smoothstep(0.8, 0.95, c.random("brick/burnt", cells)) * smoothstep(-1, 0.8, broad)
    color = mix(color, hexa("40302d")[0], 0.65 * burnt)
    color = color * (1 - 0.45 * holes[..., None]) * (1 + 0.06 * fine[..., None])
    salt = smoothstep(0.9, 2.2, c.noise("brick/salt", 3, 120, 0.3)) * c.wear
    color = mix(color, hexa("cbb8a6")[0], 0.5 * salt)
    color = mix(mortar, np.clip(color, 0, 1), inside)
    s = Surface(color, height, mix(0.95, 0.82 + 0.04 * fine, inside), 0.022 / c.density)
    return weather(c, s, "2c2622", 0.5, "c98f70", 0.3)


def cobblestone(c: Canvas) -> Surface:
    k = c.count(7, least=2)
    cells = c.voronoi("cobble", k, k, c.warp("cobble", 3, 0.006, 12, 1.2), 0.62, 0.095)
    edge = cells.edge * k
    r = np.clip((edge - 0.055) / 0.34, 0, 1)
    dome = np.sqrt(np.clip(1 - (1 - r) ** 2.4, 0, 1))
    inside = smoothstep(0.03, 0.10, edge)
    relief = c.noise("cobble/relief", 9, 120, 0.55)
    fine = c.noise("cobble/fine", 100, rough=0.1)
    pits = smoothstep(1.5, 2.6, c.noise("cobble/pit", 40, 200, 0.2))
    top = (
        0.25 + 0.55 * dome + 0.15 * c.random("cobble/h", cells) + 0.035 * relief + 0.012 * fine - 0.06 * pits
    )
    top += _cell_tilt(c, "cobble", cells.dx, cells.dy, cells, 1.6)
    grit, _ = _mortar(c)
    gravel = c.specks("cobble/gravel", 75, 0.75, 0.5)
    soil_h = 0.16 + 0.03 * grit + 0.12 * np.sqrt(gravel.edge)
    height = mix(soil_h, top, inside)
    tone = c.random("cobble/tone", cells)
    color = ramp(
        np.clip(tone + 0.10 * relief + 0.04 * fine, 0, 1), "4c4b4b", "656362", "7d7973", "90887c", "a89d8e"
    )
    color = mix(
        color, color * np.array([0.94, 0.98, 1.05]), smoothstep(0.7, 1, c.random("cobble/blue", cells))
    )
    vein = np.exp(-((c.noise("cobble/vein", 4, 60, 0.7) / 0.05) ** 2)) * (
        c.random("cobble/hasvein", cells) > 0.75
    )
    color = mix(color, hexa("c5bfb4")[0], 0.5 * vein) * (1 - 0.25 * pits[..., None])
    soil = ramp(squash(grit), "332b22", "4a3e31", "5f5240")
    soil = mix(
        soil, ramp(c.random("cobble/gc", gravel), "5d564c", "8a8175"), smoothstep(0.05, 0.3, gravel.edge)
    )
    moss = smoothstep(0.5, 1.4, c.noise("cobble/moss", 3, 200, 0.35) + 0.7 * (1 - r)) * min(1, c.wear * 1.5)
    moss *= 1 - 0.75 * dome
    height = height + 0.05 * moss * (1 + 0.6 * fine)
    color = mix(color, color * 1.12, dome * 0.5)
    color = mix(mix(soil, color, inside), ramp(squash(fine), "36451c", "566a2a", "7c8c3e"), moss)
    rough = mix(0.95, 0.62 + 0.05 * relief - 0.08 * dome, inside * (1 - moss))
    return weather(c, Surface(color, height, rough, 0.055 / c.density), "2e2a22", 0.6)


def paving(c: Canvas) -> Surface:
    """Large sawn slabs."""
    rows = c.count(4, even=True)
    cells = c.courses(
        "pave",
        rows,
        max(1, rows // 2),
        c.warp("pave", 6, 0.0012, 60),
        (0.3, 0),
        0,
        1,
        radius=0.006 / c.density,
        gap=0.010 / c.density,
    )
    edge = (cells.edge + 0.0010 * c.noise("pave/edge", 16, 160, 0.5) / c.density) * c.density
    inside = smoothstep(-0.0005, 0.003, edge)
    dome = 1 - np.exp(-np.maximum(edge, 0) / 0.005)
    relief = c.noise("pave/relief", 5, 200, 0.4)
    layers = np.floor((c.noise("pave/slate", 2, 40, 0.8) + 3) * 2.2) / 2.2 - 3
    crack = c.cracks("pave/crack", 4, 0.0013, 0.5 * c.wear)
    top = 0.6 + 0.16 * dome + 0.12 * c.random("pave/h", cells) + 0.04 * relief + 0.05 * layers - 0.3 * crack
    top += _cell_tilt(c, "pave", cells.dx, cells.dy, cells, 0.7)
    grit, mortar = _mortar(c)
    fine = c.noise("pave/fine", 110, rough=0)
    color = ramp(
        np.clip(0.2 + 0.6 * c.random("pave/tone", cells) + 0.09 * relief + 0.05 * layers, 0, 1),
        "6a6560",
        "867f76",
        "a0978a",
        "b9ae9d",
        "a99c8b",
    )
    color *= (1 + 0.05 * fine[..., None]) * (1 - 0.6 * crack[..., None])
    stain = smoothstep(0.4, 1.8, c.noise("pave/stain", 2, 40, 0.6)) * c.wear
    color = mix(color, color * np.array([0.68, 0.64, 0.58]), 0.7 * stain)
    s = Surface(
        mix(mortar * 0.8, color, inside),
        mix(0.3 + 0.05 * grit, top, inside),
        mix(0.95, 0.72 + 0.05 * relief, inside),
        0.02 / c.density,
    )
    return weather(c, s, "332d26", 0.6, "d6ccba", 0.35)


def ceramic(c: Canvas) -> Surface:
    k = c.count(6, even=True)
    cells = c.courses("tile", k, k, None, stagger=0, radius=0.006 / c.density, gap=0.011 / c.density)
    edge = cells.edge * c.density
    inside = smoothstep(-0.0004, 0.0012, edge)
    pillow = 1 - np.exp(-np.maximum(edge, 0) / 0.006)
    wave = c.noise("tile/wave", 6, 30, 0.9)
    craze = c.cracks("tile/craze", 26, 0.0006, 0.55 * c.wear)
    top = 0.55 + 0.38 * pillow + 0.05 * c.random("tile/h", cells) + 0.022 * wave
    top += _cell_tilt(c, "tile", cells.dx, cells.dy, cells, 1.0)
    grit, mortar = _mortar(c)
    tone = np.clip(c.random("tile/tone", cells) * 0.75 + 0.12 + 0.05 * wave - 0.35 * (1 - pillow), 0, 1)
    color = ramp(tone, "0d3f4a", "14606a", "1f7f86", "3a9c9c", "6db9b2")
    color = mix(color, hexa("2f3f3e")[0], 0.45 * craze)
    color = mix(mortar * 1.08, color, inside)
    s = Surface(
        np.clip(color, 0, 1),
        mix(0.42 + 0.04 * grit, top, inside),
        mix(0.92, 0.1 + 0.1 * craze + 0.02 * wave, inside),
        0.012 / c.density,
    )
    return weather(c, s, "4a4234", 0.45, radius=0.004)


def roof_tiles(c: Canvas) -> Surface:
    """Overlapping rounded clay tiles; each course covers the one below."""
    rows = c.count(7, even=True)
    cols = rows
    u, v = c.warp("roof", 8, 0.0012, 40)
    ids = np.zeros((c.n, c.n), np.int32)
    height = flat(c, -1)
    local_x, local_y, rim = (np.zeros((c.n, c.n), np.float32) for _ in range(3))
    rng = c.rng("roof")
    drop = rng.uniform(-0.07, 0.07, (rows, cols)).astype(np.float32)
    lift = rng.uniform(0, 0.16, (rows, cols)).astype(np.float32)
    skew = rng.uniform(-0.1, 0.1, (rows, cols)).astype(np.float32)
    base_row = np.floor(v * rows).astype(np.int32)
    for back in (0, 1, 2):
        r = base_row - back
        x = u * cols - (r % 2) * 0.5
        col = np.floor(x).astype(np.int32)
        fx = x - col - 0.5
        rr, cc = r % rows, col % cols
        y = v * rows - r - drop[rr, cc] - skew[rr, cc] * fx  # 0 at the top of the course, ~1.45 at the tip
        tip = 1.0 + 0.45 * np.sqrt(np.clip(1 - (fx / 0.5) ** 2, 0, 1))
        d = np.minimum((tip - y) * 0.75, (0.485 - np.abs(fx)) * 1.0)
        z = 0.12 + 0.36 * y + lift[rr, cc] + 0.16 * np.sqrt(np.clip(1 - (fx / 0.52) ** 2, 0, 1))
        z = z - 0.14 * np.exp(-np.maximum(d, 0) / 0.035)
        z = np.where((d > 0) & (y > -0.2), z, -1)
        m = z > height
        height = np.where(m, z, height)
        ids = np.where(m, rr * cols + cc, ids)
        local_x, local_y, rim = np.where(m, fx, local_x), np.where(m, y, local_y), np.where(m, d, rim)
    height = np.maximum(height, 0.05)
    tone = rng.random(rows * cols).astype(np.float32)[ids]
    broad, fine = c.noise("roof/broad", 6, 90, 0.5), c.noise("roof/fine", 80, rough=0.05)
    color = ramp(
        np.clip(tone * 0.85 + 0.09 * broad + 0.05 * fine + 0.05, 0, 1),
        "6a3024",
        "8c4028",
        "a65133",
        "bb6640",
        "c98255",
    )
    color *= (0.72 + 0.3 * smoothstep(0.25, 1.3, local_y))[..., None]
    lichen = smoothstep(1.15, 1.8, c.noise("roof/lichen", 7, 160, 0.4)) * min(1, 1.3 * c.wear)
    color = mix(color, ramp(squash(fine), "8b8a66", "b9b591"), 0.65 * lichen)
    moss = (
        smoothstep(0.75, 1.5, c.noise("roof/moss", 3, 220, 0.35) + 0.9 * np.exp(-np.maximum(rim, 0) / 0.08))
        * c.wear
    )
    color = mix(color, ramp(squash(fine), "37431f", "667438"), 0.55 * moss)
    height = height + 0.018 * broad + 0.012 * fine + 0.02 * lichen + 0.03 * moss
    s = Surface(color, height, 0.78 + 0.04 * broad, 0.075 / c.density)
    return weather(c, s, "2b211c", 0.5, "d9a27c", 0.35)


def concrete(c: Canvas) -> Surface:
    broad = c.noise("conc/broad", 2, 60, 0.35)
    fine = c.noise("conc/fine", 70, rough=-0.1)
    holes = c.specks("conc/holes", 24, 0.13, 0.17)
    tiny = c.specks("conc/tiny", 80, 0.14, 0.26)
    pore = np.maximum(smoothstep(0.0, 0.5, holes.edge), 0.7 * smoothstep(0, 0.6, tiny.edge))
    crack = c.cracks("conc/crack", 3, 0.0014, 0.45 * c.wear)
    spall = smoothstep(1.6 - 0.8 * c.wear, 1.75 - 0.8 * c.wear, c.noise("conc/spall", 3, 90, 0.7)) * c.wear
    height = 0.7 + 0.035 * broad + 0.02 * fine - 0.35 * pore - 0.3 * crack
    height -= spall * (0.16 - 0.06 * c.noise("conc/agg", 40, 160, 0.4))
    color = ramp(squash(0.75 * broad + 0.25 * fine), "77756f", "8f8d86", "a19f97", "b3b0a7")
    color *= (1 - 0.45 * pore - 0.5 * crack)[..., None]
    streak = smoothstep(0.3, 2, c.noise("conc/streak", 8, 200, 0.5, (1, 9))) * c.wear
    color = mix(color, color * np.array([0.72, 0.68, 0.62]), 0.6 * streak)
    color = mix(color, ramp(squash(c.noise("conc/agg", 40, 160, 0.4)), "6d685f", "a59d8e"), 0.7 * spall)
    s = Surface(color, height, 0.84 + 0.04 * broad + 0.08 * spall, 0.012 / c.density)
    return weather(c, s, "3b362e", 0.35)


def rock(c: Canvas) -> Surface:
    """Raw cliff face: tilted fractured blocks with strata."""
    u, v = c.warp("rock", 2, 0.035, 18, 1.2)
    big = c.voronoi("rock/a", c.count(4), c.count(5), (u, v), 0.95)
    mid = c.voronoi("rock/b", c.count(9), c.count(13), c.warp("rock/b", 3, 0.014, 40, 1.1), 0.95)
    small = c.voronoi("rock/c", c.count(28), c.count(36), c.warp("rock/c", 6, 0.007, 60, 1.0), borders=False)

    def slabs(tag: str, cells: object, dx: Arr, dy: Arr, k: float) -> Arr:
        return c.random(tag, cells) * 0.55 + _cell_tilt(c, tag, dx, dy, cells, k)  # type: ignore[arg-type]

    ridges = c.ridged("rock/r", 4, 5)
    height = 0.55 * slabs("rock/a", big, big.dx, big.dy, 6) + 0.34 * slabs("rock/b", mid, mid.dx, mid.dy, 16)
    height += 0.12 * slabs("rock/c", small, small.dx, small.dy, 40) + 0.10 * ridges
    fissure = np.exp(-big.edge * c.density / 0.004) + 0.5 * np.exp(-mid.edge * c.density / 0.002)
    fine = c.noise("rock/fine", 50, rough=0.2)
    height = blur(height, 0.0011) - 0.13 * np.minimum(fissure, 1) + 0.018 * fine
    broad = c.noise("rock/broad", 2, 60, 0.45)
    tone = (
        0.45 + 0.13 * broad + 0.05 * fine + 0.25 * (c.random("rock/tone", mid) - 0.5) + 0.2 * (ridges - 0.45)
    )
    color = ramp(np.clip(tone, 0, 1), "3f3c3a", "5e5a55", "7c756c", "988f82", "b7ad9d")
    iron = smoothstep(0.7, 2, c.noise("rock/iron", 2, 80, 0.4, (1, 2.5)))
    color = mix(color, color * np.array([1.12, 0.86, 0.62]), 0.7 * iron)
    s = Surface(color, height, 0.82 + 0.05 * fine, 0.06 / c.density)
    return weather(c, s, "2a2621", 0.7, "c9bfae", 0.45, 0.012)


def marble(c: Canvas) -> Surface:
    """Polished slab with branching veins, obtained by iterated domain warping."""
    q = c.noise("marble/q", 1.2, 9, 1.4), c.noise("marble/q2", 1.2, 9, 1.4)
    crinkle = c.noise("marble/q3", 7, 120, 0.9), c.noise("marble/q4", 7, 120, 0.9)
    u = c.u + (0.085 * q[0] + 0.007 * crinkle[0]) / c.density
    v = c.v + (0.085 * q[1] + 0.007 * crinkle[1]) / c.density
    a = sample(c.noise("marble/a", 1.2, 5, 1.5, (0.8, 1.6)), u, v)
    b = sample(c.noise("marble/b", 2.5, 9, 1.4, (0.8, 1.5)), u, v)
    thick = squash(1.3 * c.noise("marble/t", 1.5, 9, 1.2)) ** 2
    main = np.exp(-np.abs(a) / (0.012 + 0.075 * thick)) * (0.3 + 0.7 * thick)
    thin = np.exp(-np.abs(b) / 0.022) * smoothstep(-0.2, 1.4, c.noise("marble/tm", 1.5, 10, 1.2)) * 0.55
    halo = np.exp(-np.abs(a) / 0.42) * squash(1.2 * b + 0.4 * crinkle[0])
    cloud = squash(0.8 * sample(c.noise("marble/c", 2, 90, 0.75), u, v) + 0.5 * q[0])
    color = mix(ramp(cloud, "d6d4d2", "e9e7e4", "f5f4f1"), hexa("9b9ca3")[0], 0.62 * halo)
    vein = np.clip(main + thin, 0, 1)
    color = mix(color, ramp(squash(q[0]), "4a4c55", "66635f", "7d6e58"), 0.85 * vein)
    fine = c.noise("marble/f", 100, rough=0)
    color = np.clip(color * (1 + 0.012 * fine[..., None]), 0, 1)
    etch = c.cracks("marble/s", 7, 0.0007, 0.35 * c.wear)
    dull = smoothstep(0.2, 2, c.noise("marble/d", 3, 60, 0.4)) * c.wear
    color = color * (1 - 0.35 * etch[..., None])
    height = 0.9 - 0.10 * vein - 0.35 * etch + 0.01 * q[0]
    return Surface(
        color,
        height,
        np.clip(0.09 + 0.07 * vein + 0.28 * dull + 0.3 * etch, 0, 1),
        0.0022 / c.density,
        flat(c, 0),
    )
