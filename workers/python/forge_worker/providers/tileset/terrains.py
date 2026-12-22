"""Hand-tuned pixel-art grounds: a calm base with sparse motifs, readable at 16 pixels."""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

U8 = NDArray[np.uint8]
F = NDArray[np.float64]
I = NDArray[np.int64]  # noqa: E741

#: Motifs as rows of digits: palette index + 1, "." leaves the ground as it is.
_MOTIFS: dict[str, tuple[str, ...]] = {
    "blade": ("4.4", "343", ".2."),
    "tuft": ("..4..", "4.3.4", "33433", ".222."),
    "flower": (".5.", "565", ".5.", ".2."),
    "clover": ("4.4", ".3.", "4.4"),
    "pebble": (".44.", "4335", "2322", ".11."),
    "stone": ("..555.", ".54443", "544433", "343322", ".2222."),
    "crumb": ("4.", "22"),
    "ripple": (".444.", "4...4"),
    "sparkle": (".5.", "565", ".5."),
    "wave": (".55...", "5..55.", "......", "...44."),
    "glint": ("55.", ".55"),
    "crack": ("1....", "11...", ".11..", "..1.1", "..11."),
    "ember": ("5.", "65"),
    "bubble": (".5.", "5.5", ".5."),
    "drift": ("..555.", "5554..", ".22..."),
    "star": ("5",),
}


@dataclass(frozen=True)
class Terrain:
    #: Six colours from the darkest to the lightest; the third one is the ground itself.
    colours: tuple[str, str, str, str, str, str]
    #: (motif, how often), per 16 x 16 pixels.
    motifs: tuple[tuple[str, float], ...]
    #: Share of the ground covered by slightly darker, and slightly lighter patches.
    dark: float = 0.13
    light: float = 0.1
    #: Joints of masonry: number of stones across a 16-pixel tile, 0 for natural grounds.
    stones: int = 0
    #: Liquids get a shoreline instead of a grassy edge.
    liquid: bool = False

    @property
    def palette(self) -> F:
        return np.array([[int(c[i : i + 2], 16) for i in (0, 2, 4)] for c in self.colours], dtype=np.float64)


TERRAINS: dict[str, Terrain] = {
    "grass": Terrain(
        ("2c5a2e", "3f7d3a", "5a9e47", "74b856", "98d06a", "f6f0d0"),
        (("blade", 1.5), ("tuft", 0.5), ("flower", 0.12)),
    ),
    "forest": Terrain(
        ("16332b", "214a36", "2f6343", "417b4d", "5c9659", "c8d88a"),
        (("tuft", 1.0), ("clover", 0.6), ("blade", 0.6)),
    ),
    "autumn": Terrain(
        ("6b3420", "95502a", "c07a35", "d99a48", "efc169", "fbe7a8"),
        (("blade", 1.2), ("tuft", 0.4), ("clover", 0.6)),
    ),
    "dirt": Terrain(
        ("4a3024", "664431", "85603f", "9d774f", "b99468", "dcc096"), (("pebble", 0.35), ("crumb", 1.3))
    ),
    "sand": Terrain(
        ("a9824f", "c9a363", "e3c37f", "eed496", "f8e6b4", "fff6d8"),
        (("ripple", 0.9), ("crumb", 0.5)),
    ),
    "snow": Terrain(
        ("8fa9c9", "b7cbe2", "dfe9f4", "eef4fa", "ffffff", "ffffff"),
        (("drift", 0.6), ("glint", 0.3)),
    ),
    "ice": Terrain(
        ("4d86b5", "72acd2", "9bcde6", "b5deef", "d6f0f8", "ffffff"),
        (("glint", 1.0), ("crack", 0.3)),
    ),
    "rock": Terrain(
        ("343845", "4b5162", "666d80", "7f879a", "9ea6b6", "c4cad4"),
        (("crack", 0.35), ("pebble", 0.35), ("crumb", 0.6)),
    ),
    "cobblestone": Terrain(("33363f", "4e525e", "737885", "8a8f9b", "a5aab4", "c8ccd2"), (), stones=3),
    "dungeon": Terrain(
        ("1d1b2a", "2c2a3e", "424058", "54526c", "6b6985", "8f8da6"), (("crack", 0.2),), stones=2
    ),
    "water": Terrain(
        ("1f4f8f", "2b69ad", "3d8ac9", "56a5da", "8fd0ee", "e8fbff"),
        (("wave", 0.7), ("glint", 0.25)),
        liquid=True,
    ),
    "deep-water": Terrain(
        ("0f2350", "17326a", "224884", "2f5d9b", "4b83bd", "b8dcf0"),
        (("wave", 0.5),),
        liquid=True,
    ),
    "swamp": Terrain(
        ("22301f", "33452a", "4a6038", "5f7844", "86a05a", "cfd98c"),
        (("bubble", 0.5), ("ripple", 0.5)),
        liquid=True,
    ),
    "lava": Terrain(
        ("7a1a12", "b5301a", "e2571e", "f28a2a", "fbc54a", "fff3a8"),
        (("ember", 0.8), ("wave", 0.5)),
        dark=0.3,
        light=0.24,
        liquid=True,
    ),
    "void": Terrain(("08070f", "0d0b18", "131022", "1a162d", "393257", "8d84b8"), (("star", 0.5),), dark=0.3),
}


def rng_for(seed: int, tag: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(tag.encode())])


def noise(rng: np.random.Generator, size: int, features: float) -> F:
    """Smooth noise that wraps around, zero mean and unit deviation."""
    field = ndimage.gaussian_filter(rng.standard_normal((size, size)), size / (features * 5), mode="wrap")
    return np.asarray((field - field.mean()) / (field.std() + 1e-12))


def base(name: str, size: int, seed: int, variant: str) -> I:
    """Palette indices of the bare ground. All variants share their borders, so they fit side by side."""
    terrain = TERRAINS[name]
    rng = rng_for(seed, name)
    out = np.full((size, size), 2, dtype=np.int64)
    if terrain.stones:
        return _masonry(rng, size, max(1, round(terrain.stones * size / 32)) * 2)
    features = 2.5 * max(1.0, size / 32)
    common, own = noise(rng, size, features), noise(rng_for(seed, f"{name}/{variant}"), size, features)
    axis = np.abs((np.arange(size) + 0.5) / size * 2 - 1)
    weight = np.clip((1 - np.maximum(axis[:, None], axis[None, :])) * 3 - 0.1, 0, 1)
    # Weighted so that the blend keeps the same contrast everywhere.
    field = (common * (1 - weight) + own * weight) / np.sqrt((1 - weight) ** 2 + weight**2)
    out[field < np.quantile(common, terrain.dark)] = 1
    out[field > np.quantile(common, 1 - terrain.light)] = 3
    return out


def _masonry(rng: np.random.Generator, size: int, rows: int) -> I:
    """Rounded stones laid in staggered rows, lit from the top left."""
    out = np.zeros((size, size), dtype=np.int64)
    edges = np.round(np.linspace(0, size, rows + 1)).astype(int)
    for row in range(rows):
        top, bottom = int(edges[row]), int(edges[row + 1])
        shift = int(size / rows / 2) * (row % 2)
        for column in range(rows):
            left, right = int(edges[column]) + shift, int(edges[column + 1]) + shift
            tone = int(rng.choice([2, 2, 3, 3, 1]))
            for y in range(top, bottom - 1):
                for x in range(left, right - 1):
                    corner = (y in (top, bottom - 2)) and (x in (left, right - 2))
                    if corner and bottom - top > 4:
                        continue
                    lit = y == top or x == left
                    shaded = y == bottom - 2 or x == right - 2
                    out[y, x % size] = min(tone + 1, 4) if lit else max(tone - 1, 1) if shaded else tone
    return out


def decorate(name: str, ground: I, rng: np.random.Generator, amount: float) -> I:
    """Scatters motifs away from the border: every variant of a tile fits next to every other one."""
    size = len(ground)
    out = ground.copy()
    taken = np.zeros((size, size), dtype=bool)
    grain = max(1, size // 40)
    for motif, often in TERRAINS[name].motifs:
        stamp = np.array([[0 if c == "." else int(c) for c in row] for row in _MOTIFS[motif]])
        stamp = stamp.repeat(grain, axis=0).repeat(grain, axis=1)
        height, width = stamp.shape
        if height + 2 > size or width + 2 > size:
            continue
        for _ in range(int(rng.poisson(often * amount * (size / 16 / grain) ** 2))):
            y, x = int(rng.integers(1, size - height)), int(rng.integers(1, size - width))
            if rng.random() < 0.5 and motif not in ("pebble", "stone"):
                stamp = stamp[:, ::-1]
            place = (slice(y, y + height), slice(x, x + width))
            around = (slice(max(0, y - 1), y + height + 1), slice(max(0, x - 1), x + width + 1))
            if taken[around].any():
                continue
            taken[place] = True
            out[place] = np.where(stamp > 0, stamp - 1, out[place])
    return out
