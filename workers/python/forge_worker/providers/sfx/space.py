"""Acoustic spaces: synthesised stereo impulse responses applied by convolution.

Early reflections come from the image-source model of a shoebox; the diffuse tail is noise whose
decay time depends on frequency (air and wall absorption), which avoids metallic colouration.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import fft, signal

from .dsp import LN_1000, SR, Arr, band, highpass, lowpass, samples

SPEED_OF_SOUND = 343.0


@dataclass(frozen=True)
class Space:
    dims: tuple[float, float, float]
    #: T60 in seconds at 125 Hz, 1 kHz and 8 kHz.
    t60: tuple[float, float, float]
    absorption: float
    early: float
    late: float
    predelay: float
    #: Distinct echoes (delay in s, gain) for large irregular places.
    echoes: tuple[tuple[float, float], ...] = ()


SPACES: dict[str, Space] = {
    "room": Space((5.2, 3.9, 2.7), (0.55, 0.42, 0.25), 0.35, 0.55, 0.30, 0.008),
    "hall": Space((26.0, 17.0, 11.0), (2.6, 2.1, 0.9), 0.22, 0.40, 0.42, 0.028),
    "cave": Space(
        (14.0, 9.0, 6.0),
        (4.2, 2.9, 0.8),
        0.10,
        0.55,
        0.60,
        0.018,
        ((0.137, 0.42), (0.243, 0.3), (0.391, 0.2)),
    ),
    "outdoor": Space(
        (60.0, 45.0, 30.0),
        (1.2, 0.9, 0.35),
        0.80,
        0.25,
        0.12,
        0.060,
        ((0.083, 0.16), (0.187, 0.13), (0.329, 0.10), (0.512, 0.06)),
    ),
}


def _early(space: Space, n: int) -> Arr:
    out = np.zeros((2, n))
    dims = np.array(space.dims)
    source = dims * np.array([0.42, 0.63, 0.45])
    ears = (dims * np.array([0.55, 0.30, 0.5]), dims * np.array([0.55, 0.30, 0.5]) + np.array([0.21, 0, 0]))
    direct = float(np.linalg.norm(source - ears[0]))
    order = range(-2, 3)
    for ch, ear in enumerate(ears):
        for i in order:
            for j in order:
                for k in order:
                    bounces = abs(i) + abs(j) + abs(k)
                    if bounces == 0 or bounces > 3:
                        continue
                    cell = np.array([i, j, k])
                    image = cell * dims + np.where(cell % 2 == 0, source, dims - source)
                    delta = image - ear
                    dist = float(np.linalg.norm(delta))
                    at = int((dist - direct) / SPEED_OF_SOUND * SR)
                    if not 0 < at < n:
                        continue
                    # Interaural level difference from the lateral direction of arrival.
                    side = float(delta[0]) / dist * (1 if ch else -1)
                    out[ch, at] += (1 - space.absorption) ** bounces * direct / dist * (1 + 0.45 * side)
    return lowpass(out, 9000.0 if space.absorption < 0.6 else 5000.0, 1)


def _late(space: Space, n: int, rng: np.random.Generator) -> Arr:
    out = np.zeros((2, n))
    t = np.arange(n) / SR
    edges = (40.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0)
    log_known = np.log2([125.0, 1000.0, 8000.0])
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        t60 = float(np.interp(np.log2((low * high) ** 0.5), log_known, space.t60))
        noise = band(rng.standard_normal((2, n)), low, high, 2)
        # Pink-ish balance: high bands carry less energy, as in measured rooms.
        level = min(1.0, (1000.0 / high) ** 0.25)
        out += noise / np.std(noise) * level * np.exp(-LN_1000 * t / t60)
    build_up = 1 - np.exp(-t / (space.predelay * 0.6))
    return np.asarray(out * build_up, dtype=np.float64)


@lru_cache(maxsize=8)
def impulse_response(name: str) -> Arr:
    space = SPACES[name]
    rng = np.random.default_rng(0x5F0 + len(name))
    n = samples(max(space.t60) * 0.85 + 0.15)
    late = _late(space, n, rng)
    late *= space.late / np.sqrt(np.sum(late**2) / 2)
    shift = int(space.predelay * SR)
    late = np.concatenate([np.zeros((2, shift)), late[:, : n - shift]], axis=1)
    early = _early(space, n)
    early *= space.early / np.sqrt(np.sum(early**2) / 2 + 1e-12)
    # Bass is kept out of the reflections, as on any mixing desk: it only adds mud.
    ir = highpass(early + late, 190.0, 2)
    for i, (delay, gain) in enumerate(space.echoes):
        # Each echo is a smeared cluster, alternating sides, not a clean repeat.
        at, m = int(delay * SR), samples(0.12)
        cluster = rng.standard_normal((2, m)) * np.sin(np.pi * np.arange(m) / m) ** 2
        cluster = lowpass(cluster, 5000.0 / (1 + i), 1)
        cluster *= gain / np.sqrt(np.sum(cluster**2) / 2)
        cluster[i % 2] *= 0.45
        ir[:, at : at + m] += cluster
    ir[:, -samples(0.05) :] *= np.linspace(1, 0, samples(0.05))
    ir.setflags(write=False)
    return ir


def apply_space(x: Arr, name: str, send: float, loop: bool) -> Arr:
    """Adds the space to a stereo signal. One-shots grow by the length of the tail."""
    if name == "dry" or send <= 0:
        return x
    ir = impulse_response(name)
    if loop:
        n = x.shape[1]
        folded = np.zeros((2, n))
        for start in range(0, ir.shape[1], n):
            part = ir[:, start : start + n]
            folded[:, : part.shape[1]] += part
        wet: Arr = fft.irfft(fft.rfft(x) * fft.rfft(folded), n)
        return x + send * wet
    wet = np.asarray(signal.fftconvolve(x, ir, axes=1), dtype=np.float64)
    wet *= send
    wet[:, : x.shape[1]] += x
    return wet
