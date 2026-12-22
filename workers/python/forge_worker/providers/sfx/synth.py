"""Per-variation synthesis context given to the sound recipes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from .dsp import LN_1000, SR, Arr, band, samples, time_axis, white

T = TypeVar("T")


@dataclass
class Synth:
    """Randomness, buffer and user controls for one variation."""

    rng: np.random.Generator
    #: Buffer length in samples (the exact loop length for loops).
    n: int
    loop: bool
    #: 0..1
    intensity: float
    #: Multiplies every frequency (pitch, size and per-variation detuning).
    freq: float
    #: Multiplies every duration (requested length and size).
    time: float
    #: How far random choices stray from the reference; 1 is the default.
    variety: float
    index: int

    def canvas(self) -> Arr:
        return np.zeros((2, self.n))

    def f(self, hz: float) -> float:
        return hz * self.freq

    def d(self, seconds: float) -> float:
        return seconds * self.time

    def lerp(self, low: float, high: float) -> float:
        """Value for the current intensity."""
        return low + (high - low) * self.intensity

    def jit(self, value: float, spread: float = 0.12) -> float:
        """Random multiplicative deviation; `spread` is in octaves (one standard deviation)."""
        z = float(np.clip(self.rng.standard_normal(), -2.0, 2.0))
        return value * float(2.0 ** (z * spread * self.variety))

    def uni(self, low: float, high: float) -> float:
        return float(self.rng.uniform(low, high))

    def pick(self, items: Sequence[T], offset: int = 0) -> T:
        """Walks through the alternatives so that consecutive variations never repeat."""
        return items[(self.index + offset) % len(items)]

    def add(self, buf: Arr, x: Arr, at: float = 0.0, gain: float = 1.0, pan: float = 0.0) -> None:
        """Mixes a layer at `at` seconds; constant-power pan in -1..1. Wraps around on loops."""
        left, right = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
        scale = np.array([left, right])[:, None] * gain * np.sqrt(2.0)
        layer = scale * (x if x.ndim == 2 else x[None, :])
        start, size = int(at * SR), layer.shape[1]
        if self.loop:
            start %= self.n
            while size > 0:
                m = min(size, self.n - start)
                buf[:, start : start + m] += layer[:, :m]
                layer, size, start = layer[:, m:], size - m, 0
            return
        m = min(size, self.n - start)
        if m > 0:
            buf[:, start : start + m] += layer[:, :m]

    def burst(
        self,
        seconds: float,
        low: float,
        high: float,
        env: Arr,
        width: float = 0.6,
        order: int = 2,
    ) -> Arr:
        """Band-limited stereo noise shaped by an envelope, with unit peak."""
        n = samples(seconds)
        pre = 512
        noise = band(white(self.rng, n + pre, width), low, high, order)[:, pre:]
        shaped = noise * env[:n]
        return shaped / (float(np.max(np.abs(shaped))) + 1e-9)

    def grains(
        self,
        buf: Arr,
        times: Arr,
        freqs: Arr,
        t60s: Arr,
        gains: Arr,
        spread: float = 0.7,
        noise: float = 0.3,
        chirp: float = 0.0,
    ) -> None:
        """Granular layer: many small damped resonances (debris, stones, drops, bubbles, sparkles).

        `noise` blends the resonance with a noise tick; `chirp` raises the pitch while it decays.
        """
        pans = self.rng.uniform(-spread, spread, len(times))
        phases = self.rng.uniform(0, 2 * np.pi, len(times))
        bank = self.rng.standard_normal(SR // 2)
        for at, f, d, g, pan, ph in zip(times, freqs, t60s, gains, pans, phases, strict=True):
            t = time_axis(min(d * 1.1, 0.49))
            env = np.exp(-LN_1000 * t / d)
            rise = min(len(t), max(4, int(0.12 * SR / f)))
            env[:rise] *= np.arange(rise) / rise
            tone = np.sin(2 * np.pi * f * t * (1 + chirp * t / d) + ph)
            if noise > 0:
                k = int(self.rng.integers(0, len(bank) - len(t)))
                tone = (1 - noise) * tone + noise * bank[k : k + len(t)]
            self.add(buf, tone * env, float(at), float(g), float(pan))

    def cloud_times(self, count: int, start: float, seconds: float, skew: float = 1.0) -> Arr:
        """Random onsets thinning out towards the end; a larger `skew` settles sooner."""
        return np.asarray(start + seconds * self.rng.beta(1.0, 0.5 + 1.5 * skew, count), dtype=np.float64)

    def spread_freqs(self, count: int, low: float, high: float) -> Arr:
        """Log-uniform frequencies between `low` and `high`, following pitch and size."""
        u = self.rng.random(count)
        return np.asarray(low * (high / low) ** u * self.freq, dtype=np.float64)

    def levels(self, count: int, sigma: float = 0.7) -> Arr:
        """Log-normal levels with unit maximum: a few loud events over many quiet ones."""
        x = np.exp(self.rng.standard_normal(count) * sigma)
        return np.asarray(x / x.max(), dtype=np.float64)
