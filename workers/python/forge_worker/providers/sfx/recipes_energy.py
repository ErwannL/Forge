"""Weapons, explosions, thunder and magic."""

from __future__ import annotations

import numpy as np

from .dsp import (
    SR,
    Arr,
    attack_decay,
    band,
    blast,
    curve,
    fade_end,
    lowpass,
    modal,
    phase_of,
    resonator,
    samples,
    saturate,
    saw,
    slow_random,
    sweep_band,
    sweep_low,
    thump,
    tilt,
    unit,
    white,
    widen,
)
from .synth import Synth

PENTATONIC = np.array([0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24, 26, 28])


def _turbulence(s: Synth, n: int, depth: float) -> Arr:
    """Boiling amplitude of burning gas."""
    return 1 - depth + depth * slow_random(s.rng, n, 34, 5)


def explosion(s: Synth) -> Arr:
    out = s.canvas()
    at = 0.004
    shock = blast(s.jit(3.2, 0.2), 0.06)
    s.add(out, unit(shock), at, 0.9)
    crack = s.burst(0.09, 900, 15000, attack_decay(0.09, 0.0002, s.jit(0.05, 0.2)), 0.7)
    s.add(out, crack, at, s.lerp(0.7, 1.2))
    s.add(
        out,
        thump(s.f(s.jit(120, 0.1)), s.f(s.jit(31, 0.1)), 0.09, s.d(0.95), s.d(1.2)),
        at,
        s.lerp(0.7, 0.95),
    )
    length = s.d(2.1)
    n = samples(length)
    cutoff = curve(
        length,
        [(0, s.f(s.lerp(6500, 12000))), (0.10, s.f(s.jit(2300, 0.2))), (0.4, s.f(620)), (1, s.f(140))],
        log=True,
    )
    fire = sweep_low(tilt(white(s.rng, n, 0.85), -3), cutoff, 1.6)
    env = curve(length, [(0, 1), (0.03, 0.8), (0.12, 0.42), (0.35, 0.16), (1, 0)])
    env *= _turbulence(s, n, 0.45)
    body = saturate(unit(unit(fire) * env), s.lerp(2.0, 4.5))
    s.add(out, body, at, 0.62)
    # Late secondary bursts distinguish the variations as much as the spectrum does.
    for _ in range(s.pick((1, 2, 0, 3))):
        when = s.d(s.uni(0.09, 0.42))
        second = s.burst(s.d(0.4), 70, 2400, attack_decay(s.d(0.4), 0.004, s.d(0.35)), 0.9, 1)
        s.add(out, second, when, s.uni(0.2, 0.45), s.uni(-0.6, 0.6))
    rumble = tilt(white(s.rng, n, 0.7), -6)
    rumble = unit(band(rumble, 24, s.f(150))) * curve(length, [(0, 0.2), (0.15, 1), (0.5, 0.45), (1, 0)])
    s.add(out, rumble * _turbulence(s, n, 0.6), at, 0.4)
    debris = int(s.lerp(30, 150))
    s.grains(
        out,
        s.cloud_times(debris, s.d(0.18), s.d(1.9), 1.7),
        s.spread_freqs(debris, 450, 5600),
        s.rng.uniform(0.004, 0.028, debris),
        s.levels(debris, 0.9) * s.lerp(0.10, 0.24),
        0.95,
        0.5,
    )
    return fade_end(saturate(unit(out), s.lerp(1.2, 2.2), 0.05), 0.05)


def gunshot(s: Synth) -> Arr:
    out = s.canvas()
    at = 0.002
    s.add(out, unit(blast(s.jit(0.45, 0.25), 0.012)), at, 1.0)
    s.add(out, s.burst(0.03, 700, 18000, attack_decay(0.03, 0.0001, s.jit(0.016, 0.2)), 0.5), at, 0.95)
    ring = s.d(0.3)
    body = s.burst(ring, s.f(320), s.f(5200), attack_decay(ring, 0.0004, s.jit(s.d(0.2), 0.15)), 0.5)
    barrel = resonator(body, 1 / s.f(s.jit(410 * s.pick((1.0, 0.7, 1.4, 1.15)), 0.08)), 0.6, 2600)
    s.add(out, unit(barrel), at, 1.1)
    s.add(
        out,
        thump(s.f(s.jit(165, 0.1)), s.f(48), 0.025, s.d(0.13), s.d(0.18)),
        at,
        s.pick((1.0, 1.3, 0.7)) * s.lerp(0.4, 0.65),
    )
    direct = saturate(unit(out), s.lerp(2.2, 5.0), 0.05)
    # Diffuse tail returned by the surroundings, darker and darker.
    length = s.d(0.85)
    cutoff = curve(length, [(0, 9000), (0.2, 4200), (1, 700)], log=True)
    tail = sweep_low(tilt(white(s.rng, samples(length), 1.0), -2), cutoff, 1.4)
    tail = unit(tail) * curve(length, [(0, 0), (0.03, 1), (0.2, 0.38), (0.55, 0.1), (1, 0)])
    s.add(direct, tail, 0.012, s.lerp(0.25, 0.45))
    for gap, level in ((s.jit(0.075, 0.15), 0.08), (s.jit(0.125, 0.15), 0.06)):
        freqs = s.f(s.jit(2300, 0.15)) * np.array([1, 1.47, 2.2, 3.1])
        bolt = modal(freqs, np.full(4, 0.035), np.array([1, 0.8, 0.6, 0.5]), 0.05, 0.15)
        s.add(direct, unit(bolt), s.d(gap), level, 0.3)
    return direct


def laser(s: Synth) -> Arr:
    length = s.d(s.jit(s.lerp(0.26, 0.42), 0.12))
    n = samples(length)
    top, bottom = s.f(s.jit(s.lerp(2300, 3600), 0.15)), s.f(s.jit(170, 0.18))
    bend = s.pick((0.28, 0.42, 0.2, 0.34))
    freq = curve(length, [(0, top), (bend, (top * bottom) ** 0.5), (1, bottom)], log=True)
    ratio = s.pick((1.5, 2.0, 1.41, 0.5))
    index = curve(length, [(0, 3.2), (0.3, 1.5), (1, 0.3)]) * s.lerp(0.6, 1.3)
    env = curve(length, [(0, 1), (0.25, 0.7), (1, 0)])
    env[: samples(0.001)] *= np.linspace(0, 1, samples(0.001))
    out = s.canvas()
    for cents, pan in ((-9.0, -0.7), (0.0, 0.0), (9.0, 0.7)):
        carrier = phase_of(freq * 2 ** (cents / 1200), n)
        beam = np.sin(carrier + index * np.sin(ratio * carrier))
        s.add(out, beam * env, 0.001, 0.42, pan)
    core = sweep_low(saw(freq * 0.5), freq * 3.5 + 300, 2) * env
    s.add(out, unit(core), 0.001, 0.32)
    plasma = sweep_band(white(s.rng, n, 0.9), freq * 1.8 + 500, 0.9)
    s.add(out, unit(plasma) * env**2, 0.001, s.lerp(0.15, 0.35))
    s.add(out, s.burst(0.02, 1500, 16000, attack_decay(0.02, 0.0002, 0.010)), 0.0, 0.4)
    s.add(out, thump(s.f(260), s.f(62), 0.02, 0.11, 0.16), 0.001, s.lerp(0.35, 0.7))
    sweep = resonator(out, s.jit(0.0031, 0.2), 0.42, 5000)
    return saturate(unit(unit(out) + 0.35 * unit(sweep)), s.lerp(1.0, 2.2))


def electric_zap(s: Synth) -> Arr:
    length = s.d(s.jit(0.6, 0.15))
    n = samples(length)
    out = s.canvas()
    # The arc breaks and strikes again at irregular intervals; each strike is a tiny explosion.
    strikes = int(length * s.lerp(70, 170))
    times = np.sort(s.cloud_times(strikes, 0.0, length * 0.92, 1.25))
    levels = s.levels(strikes, 0.7)
    train = np.zeros(n)
    train[np.minimum((times * SR).astype(np.int64), n - 1)] = levels * s.rng.choice([-1.0, 1.0], strikes)
    t = np.arange(samples(0.012)) / SR
    snap = np.exp(-t / 0.0012)
    env = np.convolve(np.abs(train), snap)[:n]
    arc = band(white(s.rng, n, 0.8), s.f(1300), 16000, 1) * env
    s.add(out, unit(arc), 0.001, 0.85)
    hum = s.f(s.jit(110, 0.05))
    buzz = saw(np.full(n, hum)) * saw(np.full(n, hum * 1.007), 0.3)
    buzz = band(buzz, s.f(900), s.f(6500), 3) * (0.25 + 0.75 * slow_random(s.rng, n, 40, 8))
    shape = curve(length, [(0, 1), (0.6, 0.6), (1, 0)])
    s.add(out, widen(unit(buzz) * shape), 0.001, s.lerp(0.25, 0.45))
    s.add(out, s.burst(0.06, 600, 17000, attack_decay(0.06, 0.0001, 0.04)), 0.0, 0.9)
    s.add(out, thump(s.f(310), s.f(75), 0.018, 0.08, 0.12), 0.001, 0.25)
    return saturate(unit(out), s.lerp(1.2, 2.6))


def _sparkles(
    s: Synth, out: Arr, count: int, start: float, seconds: float, root: float, gain: float, rising: bool
) -> None:
    """Cloud of small glass bells tuned to a pentatonic scale, going up or freely scattered."""
    times = np.sort(s.rng.random(count))
    if rising:
        steps = np.clip(times * (len(PENTATONIC) - 1) + s.rng.normal(0, 1.2, count), 0, len(PENTATONIC) - 1)
        degrees = PENTATONIC[np.round(steps).astype(np.int64)]
    else:
        degrees = s.rng.choice(PENTATONIC, count)
    for when, degree, level in zip(times, degrees, s.levels(count, 0.5), strict=True):
        f = root * 2 ** (float(degree) / 12)
        bell = modal(
            f * np.array([1, 2.003, 3.01, 5.4]),
            s.d(1.0) * np.array([0.42, 0.26, 0.16, 0.07]),
            np.array([1, 0.35, 0.22, 0.14]),
            s.d(0.42),
            0.12,
        )
        s.add(out, unit(bell), start + float(when) * seconds, gain * float(level), s.uni(-0.9, 0.9))


def magic_cast(s: Synth) -> Arr:
    out = s.canvas()
    charge, release = s.d(s.jit(0.42, 0.12)), s.d(0.9)
    root = s.f(s.pick((523.25, 587.33, 466.16, 659.26)))
    n = samples(charge)
    rise = curve(charge, [(0, root * 0.5), (1, root * 2.2)], log=True)
    swell = curve(charge, [(0, 0), (0.6, 0.3), (0.97, 1), (1, 0)])
    pull = sweep_band(white(s.rng, n, 0.9), rise * 2, 1.0)
    s.add(out, unit(pull) * swell, 0.0, 0.42)
    glow = phase_of(rise, n)
    s.add(out, widen(np.sin(glow + 1.3 * np.sin(1.5 * glow)) * swell**1.4), 0.0, 0.24)
    m = samples(release)
    env = attack_decay(release, 0.003, s.d(0.75))
    for i, step in enumerate(s.pick(((0, 7, 12, 16), (0, 5, 12, 17), (0, 7, 14, 19)))):
        f = root * 2 ** (step / 12)
        shimmer = np.sin(phase_of(f * 2.01, m) + 0.4 * np.sin(phase_of(5.5, m)))
        tone = np.sin(phase_of(f, m) + 1.9 * env * shimmer) * env
        s.add(out, tone, charge, 0.20, (-0.6, 0.6, -0.25, 0.3)[i])
    burst = sweep_band(white(s.rng, m, 1.0), curve(release, [(0, s.f(5200)), (1, s.f(900))], log=True), 1.8)
    s.add(out, unit(burst) * attack_decay(release, 0.002, s.d(0.45)), charge, s.lerp(0.25, 0.5))
    s.add(out, thump(s.f(170), s.f(48), 0.05, s.d(0.35), s.d(0.5)), charge, s.lerp(0.35, 0.8))
    _sparkles(s, out, int(s.lerp(16, 34)), charge, s.d(0.75), root * 2, 0.22, False)
    return out


def magic_fire(s: Synth) -> Arr:
    out = s.canvas()
    length = s.d(s.jit(1.15, 0.1))
    n = samples(length)
    peak = s.jit(0.2, 0.2)
    centre = curve(length, [(0, s.f(260)), (peak, s.f(s.jit(1250, 0.15))), (1, s.f(230))], log=True)
    env = curve(length, [(0, 0), (peak * 0.8, 1), (0.5, 0.4), (1, 0)])
    roar = sweep_band(tilt(white(s.rng, n, 0.9), -3), centre, 2.4) * env * _turbulence(s, n, 0.7)
    s.add(out, saturate(unit(roar), s.lerp(1.8, 3.6)), 0.0, 0.8)
    hiss = band(white(s.rng, n, 1.0), 3500, 13000, 1) * env**1.5 * _turbulence(s, n, 0.5)
    s.add(out, unit(hiss), 0.0, 0.16)
    s.add(out, thump(s.f(135), s.f(42), 0.09, s.d(0.5), s.d(0.7)), s.d(0.05), s.lerp(0.5, 0.95))
    pops = int(s.lerp(24, 70))
    s.grains(
        out,
        s.cloud_times(pops, s.d(0.12), length * 0.95, 1.2),
        s.spread_freqs(pops, 900, 7500),
        s.rng.uniform(0.001, 0.009, pops),
        s.levels(pops, 0.9) * 0.5,
        0.9,
        0.6,
    )
    return saturate(unit(out), 1.3)


def magic_ice(s: Synth) -> Arr:
    out = s.canvas()
    s.add(out, s.burst(0.05, 2200, 16000, attack_decay(0.05, 0.0002, 0.03)), 0.002, 0.45)
    cracks = int(s.lerp(60, 160))
    # Freezing front: crackles accelerate, then the crystals ring.
    times = 0.004 + s.d(0.5) * s.rng.random(cracks) ** 1.4
    s.grains(
        out,
        times,
        s.spread_freqs(cracks, 2600, 11000),
        s.rng.uniform(0.004, 0.05, cracks),
        s.levels(cracks, 0.8) * 0.42,
        0.9,
        0.2,
    )
    root = s.f(s.pick((1318.5, 1174.7, 1480.0, 1568.0)))
    _sparkles(s, out, int(s.lerp(12, 24)), s.d(0.05), s.d(0.7), root, 0.34, s.index % 2 == 0)
    length = s.d(1.0)
    n = samples(length)
    breath = sweep_band(white(s.rng, n, 1.0), curve(length, [(0, s.f(3000)), (1, s.f(7500))], log=True), 0.9)
    s.add(out, unit(breath) * curve(length, [(0, 0), (0.12, 1), (0.5, 0.35), (1, 0)]), 0.0, 0.20)
    for f, pan in ((root * 0.5, -0.5), (root * 0.5 * 1.5, 0.5)):
        glass = np.sin(phase_of(f, n)) + 0.4 * np.sin(phase_of(f * 2.76, n))
        s.add(out, glass * curve(length, [(0, 0), (0.15, 1), (1, 0)]), 0.0, 0.10, pan)
    return out


def heal(s: Synth) -> Arr:
    out = s.canvas()
    length = s.d(1.7)
    n = samples(length)
    root = s.f(s.pick((349.23, 392.0, 440.0, 329.63)))
    vibrato = 1 + 0.004 * np.sin(phase_of(5.2, n))
    chord = s.pick(((0, 4, 7, 14), (0, 7, 11, 16), (0, 4, 9, 14)))
    for i, step in enumerate(chord):
        start = i * s.d(0.07)
        base = phase_of(root * 2 ** (step / 12) * vibrato, n)
        pad = np.sin(base) + 0.32 * np.sin(2 * base) + 0.12 * np.sin(3 * base) + 0.05 * np.sin(4 * base)
        swell = curve(length, [(0, 0), (0.28, 1), (0.55, 0.6), (1, 0)])
        s.add(out, widen(pad * swell, 1.5), start, 0.17, (-0.5, 0.5, -0.2, 0.25)[i])
    _sparkles(s, out, int(s.lerp(16, 32)), s.d(0.08), s.d(1.05), root * 2, 0.26, True)
    air = sweep_band(
        white(s.rng, n, 1.0), curve(length, [(0, s.f(1500)), (0.7, s.f(6500)), (1, s.f(7500))], log=True), 1.1
    )
    s.add(out, unit(air) * curve(length, [(0, 0), (0.4, 1), (1, 0)]), 0.0, s.lerp(0.05, 0.12))
    return out


def teleport(s: Synth) -> Arr:
    out = s.canvas()
    length = s.d(s.jit(0.75, 0.1))
    n = samples(length)
    low, high = s.f(s.jit(130, 0.1)), s.f(s.jit(2100, 0.1))
    up = s.pick((True, False))
    ends = (low, high) if up else (high, low)
    sweep = curve(length, [(0, ends[0]), (1, ends[1])], log=True)
    swell = curve(length, [(0, 0), (0.75, 0.8), (0.97, 1), (1, 0)])
    rate = curve(length, [(0, 9), (1, 46)], log=True)
    pulse = 0.55 + 0.45 * np.sin(phase_of(rate, n))
    for k, pan in ((1.0, 0.0), (1.503, -0.7), (2.007, 0.7)):
        base = phase_of(sweep * k, n)
        s.add(out, np.sin(base + 1.6 * np.sin(base * 0.5)) * swell * pulse, 0.0, 0.26 / k**0.4, pan)
    air = sweep_band(white(s.rng, n, 1.0), sweep * 2.4 + 300, 1.2)
    s.add(out, unit(air) * swell, 0.0, 0.35)
    s.add(out, s.burst(0.05, 900, 14000, attack_decay(0.05, 0.0002, 0.03)), length, 0.5)
    s.add(out, thump(s.f(240), s.f(46), 0.035, s.d(0.35), s.d(0.5)), length, s.lerp(0.5, 0.9))
    _sparkles(s, out, 14, length, s.d(0.4), s.f(1046.5), 0.2, False)
    return saturate(unit(out), s.lerp(0.8, 1.6))


def thunder(s: Synth) -> Arr:
    """Acoustic model of a tortuous lightning channel (after Few, and Ribner and Roy).

    The channel is a random chain of short segments. Each one radiates an N-shaped pressure wave,
    delayed, attenuated and dulled by its distance: cracks and rumble emerge from the geometry.
    """
    rng = s.rng
    distance = s.lerp(2600, 260) * float(2 ** rng.normal(0, 0.15 * s.variety))
    layers = [np.zeros((2, s.n)) for _ in range(4)]
    edges = distance + np.array([0.0, 180.0, 700.0, 1700.0, 1e9])
    first = None
    for branch in range(1 + s.pick((2, 3, 4, 2))):
        steps = 900 if branch == 0 else int(rng.integers(180, 420))
        turns = np.cumsum(rng.normal(0, 0.42, (steps, 2)), axis=0) * 0.45
        turns -= np.linspace(0, 1, steps)[:, None] * turns[-1] * 0.7
        links = np.stack([np.sin(turns[:, 0]), np.sin(turns[:, 1]), np.ones(steps)], axis=1)
        # Uneven segments: equal ones would arrive periodically and ring like a comb.
        path = np.cumsum(links * rng.gamma(1.5, 1 / 1.5, (steps, 1)), axis=0)
        path = path * 4.5 + (0 if branch == 0 else rng.uniform([-500, -500, 200], [900, 700, 2200]))
        path[:, 0] += distance
        dist = np.linalg.norm(path, axis=1)
        if first is None:
            first = float(dist.min())
        tangent = np.gradient(path, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        facing = 1 - np.abs(np.sum(tangent * path / dist[:, None], axis=1))
        gain = (0.12 + facing) * (first / dist) ** 1.5 * rng.uniform(0.3, 1.0, steps)
        gain *= 1.0 if branch == 0 else 0.55
        at = ((dist - first) / 343.0 * s.time + 0.01) * SR
        pan = np.clip(path[:, 1] / dist * 1.6, -0.85, 0.85)
        ok = (at >= 0) & (at < s.n - 1)
        which = np.searchsorted(edges, dist, side="right") - 1
        for k in range(4):
            sel = ok & (which == k)
            idx = at[sel].astype(np.int64)
            np.add.at(layers[k][0], idx, gain[sel] * np.cos((pan[sel] + 1) * np.pi / 4))
            np.add.at(layers[k][1], idx, gain[sel] * np.sin((pan[sel] + 1) * np.pi / 4))
    out = s.canvas()
    near = s.intensity
    for k, layer in enumerate(layers):
        width = samples(0.0035 * 1.7**k / max(s.freq, 0.25))
        wave = np.linspace(1, -1, width) * np.minimum(1, np.arange(width) / 2 + 0.2)
        wet = np.stack([np.convolve(ch, wave)[: s.n] for ch in layer])
        out += lowpass(wet, s.f((16000 * (0.25 + near) / (1 + 2.2 * k**1.5)) + 160), 1)
    out = unit(out)
    # Scattering by the turbulent atmosphere fills the gaps between arrivals.
    level = np.sqrt(np.convolve(np.mean(out**2, axis=0), np.ones(4800) / 4800)[: s.n])
    haze = band(tilt(white(rng, s.n, 1.0), -5), 28, s.f(s.lerp(260, 900)), 1)
    out += unit(unit(haze) * level) * 0.7
    if near > 0.5:
        tear = s.burst(s.d(0.18), 1500, 15000, attack_decay(s.d(0.18), 0.03, s.d(0.12)), 0.9, 1)
        s.add(out, tear * _turbulence(s, tear.shape[1], 0.8), 0.0, (near - 0.5) * 0.8)
    x = np.linspace(0, 1, s.n)
    out *= np.where(x > 0.6, 0.5 + 0.5 * np.cos(np.pi * (x - 0.6) / 0.4), 1.0)
    return saturate(unit(out), s.lerp(1.2, 2.8))
