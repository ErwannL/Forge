"""Fixed palettes: well-known hardware palettes, and original ones generated from hue-shifted ramps."""

from __future__ import annotations

import math

import numpy as np

from ..cutout import Floats, oklab_to_srgb, srgb_to_oklab

_HARDWARE: dict[str, str] = {
    "gameboy": "0f380f 306230 8bac0f 9bbc0f",
    "gameboy-pocket": "181818 555555 aaaaaa f4f4f0",
    "nes": (
        "000000 fcfcfc f8f8f8 bcbcbc 7c7c7c a4e4fc 3cbcfc 0078f8 0000fc b8b8f8 6888fc 0058f8 0000bc "
        "d8b8f8 9878f8 6844fc 4428bc f8b8f8 f878f8 d800cc 940084 f8a4c0 f85898 e40058 a80020 f0d0b0 "
        "f87858 f83800 a81000 fce0a8 fca044 e45c10 881400 f8d878 f8b800 ac7c00 503000 d8f878 b8f818 "
        "00b800 007800 b8f8b8 58d854 00a800 006800 b8f8d8 58f898 00a844 005800 00fcfc 00e8d8 008888 004058"
    ),
    "c64": (
        "000000 ffffff 68372b 70a4b2 6f3d86 588d43 352879 b8c76f 6f4f25 433900 9a6759 444444 6c6c6c "
        "9ad284 6c5eb5 959595"
    ),
    "ega": (
        "000000 0000aa 00aa00 00aaaa aa0000 aa00aa aa5500 aaaaaa 555555 5555ff 55ff55 55ffff ff5555 "
        "ff55ff ffff55 ffffff"
    ),
    "cga": "000000 55ffff ff55ff ffffff",
    "zx-spectrum": (
        "000000 0000d8 d80000 d800d8 00d800 00d8d8 d8d800 d8d8d8 0000ff ff0000 ff00ff 00ff00 00ffff "
        "ffff00 ffffff"
    ),
    "one-bit": "12101a f4efe4",
}

#: (hue in degrees, peak chroma, shades) of each ramp of the original palettes.
_RAMPS: dict[str, tuple[tuple[float, float, int], ...]] = {
    "forge-adventure": (
        (28.0, 0.185, 4),
        (62.0, 0.12, 5),
        (92.0, 0.155, 3),
        (140.0, 0.145, 4),
        (200.0, 0.09, 3),
        (258.0, 0.15, 4),
        (318.0, 0.13, 3),
        (270.0, 0.02, 6),
    ),
    "forge-ember": ((22.0, 0.19, 5), (52.0, 0.15, 5), (300.0, 0.06, 4)),
    "forge-forest": ((138.0, 0.12, 5), (75.0, 0.09, 5), (205.0, 0.06, 4)),
    "forge-frost": ((235.0, 0.10, 6), (290.0, 0.08, 4), (195.0, 0.07, 4)),
    "forge-candy": ((350.0, 0.17, 4), (300.0, 0.15, 4), (195.0, 0.11, 4), (85.0, 0.13, 3)),
    "forge-dusk": ((285.0, 0.12, 5), (350.0, 0.14, 4), (55.0, 0.14, 4)),
}

FIXED_PALETTES: tuple[str, ...] = (*_RAMPS, *_HARDWARE)


def fixed_palette(name: str) -> Floats:
    """OKLab colours of a named palette."""
    if name in _RAMPS:
        shades = [shade for ramp in _RAMPS[name] for shade in _ramp(*ramp)]
        # Round-trip through sRGB so the distances use the colours that will really be written.
        return srgb_to_oklab(oklab_to_srgb(np.array(shades, dtype=np.float32)))
    codes = _HARDWARE[name].split()
    rgb = np.array([[int(code[i : i + 2], 16) for i in (0, 2, 4)] for code in codes], dtype=np.uint8)
    return srgb_to_oklab(rgb)


def _ramp(hue: float, chroma: float, shades: int) -> list[tuple[float, float, float]]:
    """Dark to light ramp: shadows lean to violet, lights to yellow, extremes are less saturated."""
    colours = []
    for index in range(shades):
        t = index / (shades - 1)
        light = 0.24 + 0.70 * t**0.92
        shifted = shift_hue(math.radians(hue), 0.5 - t, 0.55)
        strength = chroma * (1.0 - 1.5 * abs(t - 0.52) ** 1.8)
        colours.append((light, strength * math.cos(shifted), strength * math.sin(shifted)))
    return colours


def shift_hue(hue: float, darkness: float, amount: float) -> float:
    """Rotates a hue towards violet-blue when `darkness` > 0 and towards yellow when it is < 0."""
    target = math.radians(285.0 if darkness > 0 else 95.0)
    gap = (target - hue + math.pi) % (2.0 * math.pi) - math.pi
    # A complementary hue has no natural direction: leave it alone rather than cross the grey axis.
    fade = math.cos(gap / 2.0)
    return hue + max(-0.6, min(0.6, gap)) * fade * min(1.0, 2.0 * abs(darkness)) * amount


def ramp_shift(palette: Floats, amount: float) -> Floats:
    """Hue-shifted shading for an extracted palette (cool shadows, warm lights)."""
    out = palette.copy()
    for index, (lightness, a, b) in enumerate(palette.tolist()):
        chroma, hue = math.hypot(a, b), math.atan2(b, a)
        darkness = 0.58 - lightness
        hue = shift_hue(hue, darkness, amount * 0.7)
        cool = max(0.0, darkness) * 0.05 * amount  # Neutral shadows get a slight violet tint.
        out[index, 1] = chroma * math.cos(hue) + cool * math.cos(math.radians(285.0))
        out[index, 2] = chroma * math.sin(hue) + cool * math.sin(math.radians(285.0))
    return out


def into_gamut(palette: Floats) -> Floats:
    """Lowers the saturation of colours that sRGB cannot show, instead of letting channels clip."""
    out = palette.copy()
    for _ in range(12):
        shown = srgb_to_oklab(oklab_to_srgb(out))
        wrong = np.linalg.norm(shown - out, axis=1) > 0.012
        if not wrong.any():
            break
        out[wrong, 1:] *= 0.94
    return out
