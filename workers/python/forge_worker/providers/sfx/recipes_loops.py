"""Seamless ambiences. Every layer lives in a circular buffer, so the end flows into the start."""

from __future__ import annotations

import numpy as np

from .dsp import (
    SR,
    Arr,
    Control,
    band,
    resonator,
    saturate,
    slow_random,
    spectral,
    sweep_band,
    sweep_low,
    tilt,
    unit,
    white,
)
from .synth import Synth


def _poisson(s: Synth, per_second: float) -> Arr:
    count = max(1, int(s.rng.poisson(per_second * s.n / SR)))
    return np.asarray(s.rng.random(count) * s.n / SR, dtype=np.float64)


def fire_loop(s: Synth) -> Arr:
    n = s.n
    lap = slow_random(s.rng, n, 7, 0.7)
    roar = tilt(white(s.rng, n, 0.8), -5, True)
    roar = sweep_low(roar, s.f(170) + s.f(s.lerp(260, 620)) * lap**1.5, 1.2, True)
    out = 0.34 * unit(band(roar, 65, 4000, 1, True)) * (0.45 + 0.55 * lap)
    flutter = slow_random(s.rng, n, 24, 5)
    flames = sweep_band(white(s.rng, n, 0.9), s.f(480) + s.f(700) * flutter, 1.8, True)
    out += 0.24 * unit(flames) * lap * (0.4 + 0.6 * flutter)
    hiss = band(white(s.rng, n, 1.0), 3500, 12500, 1, True)
    out += 0.035 * unit(hiss) * (0.3 + 0.7 * slow_random(s.rng, n, 2.5))
    # Crackles come in clusters: a parent event triggers a short avalanche.
    parents = _poisson(s, s.lerp(3.0, 8.0))
    size = s.rng.geometric(0.26, len(parents))
    times = np.repeat(parents, size) + s.rng.exponential(0.045, int(size.sum()))
    singles = _poisson(s, s.lerp(9, 26))
    times = np.concatenate([times, singles])
    count = len(times)
    s.grains(
        out,
        times,
        s.spread_freqs(count, 1100, 9500),
        s.rng.uniform(0.0015, 0.010, count),
        s.levels(count, 1.05) * 1.1,
        0.85,
        0.65,
    )
    pops = _poisson(s, s.lerp(0.7, 2.2))
    s.grains(
        out,
        pops,
        s.spread_freqs(len(pops), 260, 900),
        s.rng.uniform(0.012, 0.045, len(pops)),
        s.levels(len(pops), 0.4) * 0.5,
        0.6,
        0.35,
    )
    return out


def wind_loop(s: Synth) -> Arr:
    n = s.n
    gust = slow_random(s.rng, n, 1.1)
    strength = 0.25 + 0.75 * gust
    base = tilt(white(s.rng, n, 0.9), -3, True)
    low = sweep_low(tilt(base, -3, True), s.f(120) + s.f(420) * gust, 1.0, True)
    out = 0.5 * unit(low) * strength**1.4
    for centre, width, level, pan in (
        (290.0, 0.8, 0.34, -0.3),
        (560.0, 0.55, 0.30, 0.45),
        (930.0, 0.42, 0.20, -0.65),
        (1650.0, 0.6, 0.12, 0.7),
    ):
        own = slow_random(s.rng, n, 1.7)
        push = np.clip(0.55 * gust + 0.45 * own, 0, 1)
        voice = sweep_band(base, s.f(s.jit(centre, 0.1)) * 2 ** (1.1 * (push - 0.4)), width, True)
        side = np.array([[1 - pan], [1 + pan]])
        out += level * unit(voice) * push**2 * side
    # Whistle of an edge in the wind, only when it blows hard.
    own = slow_random(s.rng, n, 1.3)
    whistle = sweep_band(white(s.rng, n, 0.5), s.f(s.jit(760, 0.12)) * 2 ** (0.9 * (gust - 0.5)), 0.10, True)
    out += s.lerp(0.015, 0.16) * unit(whistle) * (gust * own) ** 1.5 * 2
    leaves = band(white(s.rng, n, 1.0), 2600, 9000, 1, True)
    out += s.lerp(0.02, 0.06) * unit(leaves) * strength**2 * (0.5 + 0.5 * slow_random(s.rng, n, 12, 2))
    return out


def rain_loop(s: Synth) -> Arr:
    n = s.n

    def shape(f: Arr) -> Arr:
        return np.asarray(
            (f / 1500) ** 0.6 / (1 + (f / s.f(s.lerp(4200, 6200))) ** 2) ** 0.8, dtype=np.float64
        )

    bed = spectral(white(s.rng, n, 1.0), shape, True)
    out = s.lerp(0.15, 0.32) * unit(bed) * (0.82 + 0.18 * slow_random(s.rng, n, 0.8))
    drops = _poisson(s, s.lerp(130, 480))
    count = len(drops)
    s.grains(
        out,
        drops,
        s.spread_freqs(count, 1700, 8800),
        s.rng.uniform(0.0015, 0.007, count),
        s.levels(count, 0.9) * 0.62,
        0.95,
        0.45,
        0.15,
    )
    puddles = _poisson(s, s.lerp(9, 30))
    count = len(puddles)
    freqs = s.spread_freqs(count, 620, 2700)
    s.grains(
        out, puddles, freqs, np.clip(45 / freqs, 0.012, 0.07), s.levels(count, 0.6) * 0.24, 0.85, 0.0, 0.45
    )
    roof = band(tilt(white(s.rng, n, 0.8), -3, True), 90, s.f(420), 1, True)
    return out + s.lerp(0.03, 0.09) * unit(roof)


def stream_loop(s: Synth) -> Arr:
    n = s.n
    flow = slow_random(s.rng, n, 2.2)
    wash = tilt(white(s.rng, n, 0.95), -2, True)
    wash = sweep_band(wash, s.f(620) + s.f(s.lerp(400, 1300)) * flow, 2.6, True)
    out = s.lerp(0.12, 0.34) * unit(wash) * (0.65 + 0.35 * slow_random(s.rng, n, 9, 1.5))
    # Two populations of bubbles: gurgling pockets and fine splashing.
    for rate, low, high, level, clumps in (
        (s.lerp(26, 60), 260, 1100, 0.36, True),
        (190, 1000, 4600, 0.17, False),
    ):
        times = _poisson(s, rate)
        if clumps:
            accept = np.interp(times * SR, np.arange(n), slow_random(s.rng, n, 5, 0.6))
            times = times[s.rng.random(len(times)) < 0.15 + accept]
        count = len(times)
        freqs = s.spread_freqs(count, low, high)
        t60s = np.clip(70 / freqs, 0.012, 0.16)
        s.grains(out, times, freqs, t60s, s.levels(count, 0.65) * level, 0.85, 0.02, 0.4)
    low_end = band(tilt(white(s.rng, n, 0.6), -4, True), 60, s.f(280), 1, True)
    spray = band(white(s.rng, n, 1.0), 3200, 12000, 1, True) * (0.5 + 0.5 * flow)
    return out + s.lerp(0.02, 0.09) * unit(low_end) + s.lerp(0.04, 0.12) * unit(spray)


def engine_loop(s: Synth) -> Arr:
    """Four-stroke engine: individual firings exciting an exhaust pipe, plus intake and valve noise."""
    n, seconds = s.n, s.n / SR
    cylinders = s.pick((4, 6, 4, 8))
    rpm = s.f(s.jit(s.lerp(850, 3600), 0.08))
    cycles = max(2, round(rpm / 120 * seconds))
    t = np.arange(n) / n
    wobble = 0.010 * (slow_random(s.rng, n, 3.0) - 0.5)
    phase = cycles * t + (wobble - wobble[0]) * seconds
    # No two cylinders fire alike: fixed offsets give the lumpy signature of the engine.
    timing = (np.arange(cylinders) + s.rng.normal(0, 0.055, cylinders)) / cylinders
    strength = s.rng.uniform(0.72, 1.0, cylinders)
    pulses = np.zeros(n)
    for c in range(cylinders):
        when = np.interp(np.arange(cycles) + timing[c] % 1.0, phase, np.arange(n))
        level = strength[c] * s.rng.normal(1, 0.07, cycles)
        k = np.floor(when).astype(np.int64)
        frac = when - k
        np.add.at(pulses, k % n, level * (1 - frac))
        np.add.at(pulses, (k + 1) % n, level * frac)
    firing = cycles * cylinders / seconds
    sharp = s.lerp(650, 1900)
    combustion = spectral(pulses, lambda f: 1 / (1 + (f / sharp) ** 2) * (f / (f + 18)), True)
    # Twin exhaust: two pipes of slightly different lengths, one per side.
    pipe = s.f(s.jit(92, 0.1))
    pipes = [resonator(unit(combustion), 1 / (pipe * k), -0.62, 1400, True) for k in (1.0, 1.13)]
    out = 0.8 * saturate(unit(np.stack(pipes)), s.lerp(1.4, 3.4), 0.25, True)
    gate = spectral(pulses, lambda f: 1 / (1 + (f / (firing * 3)) ** 2), True)
    gate = np.clip(gate / (np.max(gate) + 1e-9), 0, 1)
    breath = band(white(s.rng, n, 0.8), s.f(320), s.f(3600), 1, True)
    out += s.lerp(0.10, 0.24) * unit(breath * (0.12 + gate))
    ticks = np.roll(pulses, int(SR / firing * 0.4))
    valve = spectral(ticks, lambda f: np.exp(-0.5 * (np.log2(f / s.f(3900)) / 0.35) ** 2), True)
    out += np.array([[0.7], [1.0]]) * unit(valve) * s.lerp(0.10, 0.06)
    sub = np.sin(2 * np.pi * phase * cylinders) + 0.6 * np.sin(2 * np.pi * phase * cylinders / 2 + 1)
    return out + 0.12 * unit(sub)


def portal_loop(s: Synth) -> Arr:
    """Magic portal: slowly turning harmonic drone, vowel-like motion and drifting sparkles."""
    n, seconds = s.n, s.n / SR
    root = s.f(s.pick((65.41, 73.42, 58.27, 82.41)))
    out = np.zeros((2, n))
    t = np.arange(n) / n

    def locked(hz: float) -> float:
        """Nearest frequency that completes a whole number of cycles."""
        return max(1.0, float(round(hz * seconds)))

    for ratio, level in (
        (1, 0.7),
        (1.4983, 0.5),
        (2, 0.65),
        (3, 0.55),
        (4.01, 0.45),
        (5.99, 0.34),
        (8.02, 0.24),
    ):
        for ch in range(2):
            detune = 1 + s.uni(-0.004, 0.004)
            swell = 0.35 + 0.65 * slow_random(s.rng, n, 0.9)
            tone = 2 * np.pi * (locked(root * ratio * detune) * t + s.uni(0, 1))
            out[ch] += level * swell * np.sin(tone + 0.8 * np.sin(2 * tone))
    out = 0.5 * unit(out)
    moving: Control = s.f(420) * 2 ** (2.4 * slow_random(s.rng, n, 0.8))
    swirl = sweep_band(white(s.rng, n, 1.0), moving, 0.5, True)
    out += s.lerp(0.10, 0.24) * unit(swirl)
    # A breath of air on top, drifting on its own, keeps the drone from sounding muffled.
    glimmer: Control = s.f(4200) * 2 ** (1.4 * (slow_random(s.rng, n, 0.6) - 0.5))
    shimmer = unit(sweep_band(white(s.rng, n, 1.0), glimmer, 1.1, True))
    out += s.lerp(0.05, 0.1) * shimmer * (0.4 + 0.6 * slow_random(s.rng, n, 2.5))
    turn = 2 * np.pi * locked(s.lerp(0.35, 0.9)) * t
    out *= 1 + 0.32 * np.stack([np.sin(turn), -np.sin(turn)])
    bells = _poisson(s, s.lerp(2.5, 7))
    count = len(bells)
    degrees = s.rng.choice(np.array([0, 3, 7, 10, 12, 15, 19]), count)
    s.grains(
        out,
        bells,
        root * 16 * 2 ** (degrees / 12),
        s.rng.uniform(0.15, 0.44, count),
        s.levels(count, 0.5) * 0.10,
        0.95,
        0.0,
    )
    return out
