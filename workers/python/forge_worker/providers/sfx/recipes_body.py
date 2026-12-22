"""Bodies and materials: footsteps, melee, doors, glass, water, creatures."""

from __future__ import annotations

import numpy as np

from .dsp import (
    SR,
    Arr,
    Control,
    attack_decay,
    band,
    curve,
    fade_end,
    formants,
    highpass,
    lowpass,
    modal,
    phase_of,
    resonator,
    samples,
    saturate,
    slow_random,
    sweep_band,
    sweep_low,
    thump,
    tilt,
    time_axis,
    unit,
    white,
)
from .synth import Synth


def _step_times(s: Synth) -> tuple[tuple[float, float], tuple[float, float]]:
    """(time, level) of the heel strike and of the softer toe roll."""
    gap = s.d(s.jit(s.lerp(0.135, 0.085), 0.18))
    return (0.004, 1.0), (0.004 + gap, s.jit(s.lerp(0.32, 0.46), 0.2))


def _panel(s: Synth, base: float, count: int, t60: float, seconds: float, contact: float) -> Arr:
    """Wooden panel: closely spaced plate modes, high ones dying first."""
    k = np.arange(count)
    ratios = 1 + 0.62 * k + 0.055 * k**2
    freqs = s.f(base) * ratios * 2 ** (s.rng.normal(0, 0.07, count))
    t60s = s.d(t60) / (1 + 0.35 * k) * 2 ** s.rng.normal(0, 0.2, count)
    amps = s.rng.uniform(0.5, 1.0, count) / (1 + 0.10 * k)
    return unit(modal(freqs, t60s, amps, seconds, contact))


def footstep_concrete(s: Synth) -> Arr:
    out = s.canvas()
    for at, level in _step_times(s):
        heel = at < 0.01
        sole = modal(
            s.f(s.jit(210, 0.15)) * np.array([1, 1.9, 3.3, 5.2, 8.1, 12.4]),
            np.array([0.05, 0.04, 0.03, 0.022, 0.015, 0.010]),
            np.array([1, 0.8, 0.7, 0.6, 0.45, 0.3]),
            0.09,
            0.14 if heel else 0.5,
        )
        s.add(out, unit(sole), at, 0.7 * level)
        snap = s.burst(0.05, s.f(1500), s.f(8500), attack_decay(0.05, 0.0004, s.jit(0.022)), 0.5)
        s.add(out, snap, at, s.lerp(0.4, 0.7) * level)
        s.add(out, thump(s.f(150), s.f(70), 0.02, 0.07, 0.12), at, 0.28 * level)
        count = int(s.lerp(18, 40))
        s.grains(
            out,
            s.cloud_times(count, at + 0.004, 0.09, 1.5),
            s.spread_freqs(count, 2500, 9000),
            s.rng.uniform(0.002, 0.007, count),
            s.levels(count) * 0.3 * level,
            0.4,
            0.7,
        )
    scuff = s.burst(0.16, s.f(900), s.f(5200), attack_decay(0.16, 0.06, 0.12), 0.7)
    s.add(out, scuff, _step_times(s)[1][0] - 0.03, 0.09)
    return out


def footstep_wood(s: Synth) -> Arr:
    out = s.canvas()
    base = s.jit(98, 0.14)
    for at, level in _step_times(s):
        heel = at < 0.01
        board = _panel(s, base, 16, 0.24, s.d(0.3), 0.35 if heel else 0.9)
        s.add(out, board, at, level)
        s.add(out, resonator(board, 1 / s.f(base * 2.1), 0.45, 900), at, 0.25 * level)
        s.add(out, thump(s.f(125), s.f(72), 0.02, 0.1, 0.16), at, 0.2 * level)
        knock = s.burst(0.03, s.f(900), s.f(5000), attack_decay(0.03, 0.0004, 0.016), 0.3)
        s.add(out, knock, at, s.lerp(0.35, 0.65) * level)
    if s.uni(0, 1) < 0.4:
        s.add(out, _creak(s, 0.13, 330, 420, 0.8), s.uni(0.07, 0.12), 0.07)
    return out


def _footstep_granular(
    s: Synth,
    counts: tuple[int, int],
    freqs: tuple[float, float],
    t60s: tuple[float, float],
    noise: float,
    sigma: float,
    lengths: tuple[float, float],
) -> Arr:
    """Loose ground: each foot contact sets many particles in motion."""
    out = s.canvas()
    count = int(s.lerp(*counts))
    for i, (at, level) in enumerate(_step_times(s)):
        n = int(count * (1.0 if i == 0 else 0.85))
        length = s.d(lengths[i])
        times = at + length * s.rng.beta(1.3, 3.2, n)
        gains = s.levels(n, sigma) * level
        s.grains(out, times, s.spread_freqs(n, *freqs), s.rng.uniform(*t60s, n), gains, 0.6, noise)
    return unit(out)


def footstep_gravel(s: Synth) -> Arr:
    out = _footstep_granular(s, (150, 300), (1300, 7800), (0.003, 0.014), 0.45, 0.85, (0.15, 0.2))
    big = _footstep_granular(s, (14, 30), (420, 1500), (0.008, 0.026), 0.25, 0.5, (0.11, 0.16))
    out += 0.5 * big
    for at, level in _step_times(s):
        crush = s.burst(0.13, s.f(350), s.f(3800), attack_decay(0.13, 0.006, 0.12), 0.7)
        s.add(out, crush, at, 0.20 * level)
        s.add(out, thump(s.f(120), s.f(60), 0.02, 0.08, 0.13), at, 0.22 * level)
    return out


def footstep_grass(s: Synth) -> Arr:
    out = 0.55 * _footstep_granular(s, (160, 300), (2200, 9500), (0.002, 0.008), 0.95, 0.6, (0.2, 0.24))
    for at, level in _step_times(s):
        length = s.d(0.2)
        flutter = 0.35 + 0.65 * slow_random(s.rng, samples(length), 70, 14)
        env = attack_decay(length, 0.035, s.d(0.18)) * flutter
        s.add(out, s.burst(length, s.f(1100), s.f(6500), env, 0.9, 1), at, 0.42 * level)
        s.add(out, thump(s.f(105), s.f(55), 0.025, 0.09, 0.15), at, 0.2 * level)
        s.add(out, s.burst(0.08, s.f(140), s.f(600), attack_decay(0.08, 0.004, 0.07)), at, 0.25 * level)
    return out


def footstep_snow(s: Synth) -> Arr:
    out = s.canvas()
    for i, (at, level) in enumerate(_step_times(s)):
        length = s.d(s.jit(0.2 if i == 0 else 0.26, 0.1))
        n = samples(length)
        # Compressed snow sinters and breaks at a falling rate: the typical squeaky crunch.
        rate = curve(length, [(0, s.jit(240)), (0.5, s.jit(170)), (1, 95)], log=True)
        ticks = np.diff(np.floor(np.cumsum(rate * s.rng.uniform(0.4, 1.6, n)) / SR), prepend=0.0)
        crunch = ticks * s.rng.uniform(0.35, 1.0, n)
        grain = band(white(s.rng, samples(0.012), 0.5), s.f(380), s.f(3600)) * attack_decay(
            0.012, 0.0006, 0.010
        )
        body = np.stack([np.convolve(crunch, g)[:n] for g in grain])
        env = curve(length, [(0, 0.15), (0.16, 1), (0.5, 0.7), (1, 0)])
        s.add(out, unit(body * env), at, 0.85 * level)
        s.add(out, s.burst(length, s.f(1800), s.f(8000), env, 0.9, 1), at, 0.16 * level)
        s.add(out, thump(s.f(95), s.f(50), 0.03, 0.1, 0.16), at, 0.2 * level)
    return out


def footstep_metal(s: Synth) -> Arr:
    out = s.canvas()
    count = 34
    base = s.jit(165, 0.1)
    freqs = s.f(base) * (1 + 0.55 * np.arange(count) + s.rng.uniform(0, 0.35, count)) ** 1.12
    t60s = s.d(0.85) / (1 + freqs / 1500) * s.rng.uniform(0.6, 1.4, count)
    for i, (at, level) in enumerate(_step_times(s)):
        for ch_pan in (-0.55, 0.55):
            amps = s.rng.uniform(0.2, 1, count) * np.minimum(1, freqs / 700)
            ring = modal(freqs, t60s, amps, s.d(0.8), 0.12 if i == 0 else 0.4)
            s.add(out, unit(ring), at, 0.42 * level, ch_pan)
        s.add(out, thump(s.f(140), s.f(75), 0.02, 0.08, 0.14), at, 0.22 * level)
        clank = s.burst(0.03, s.f(1800), s.f(9000), attack_decay(0.03, 0.0003, 0.015), 0.4)
        s.add(out, clank, at, 0.3 * level)
    return out


def _bubbles(s: Synth, out: Arr, count: int, start: float, seconds: float, gain: float, skew: float) -> None:
    """Minnaert bubbles: small ones are high and short, and their pitch rises as they surface."""
    freqs = s.spread_freqs(count, 380, 3200)
    t60s = np.clip(60.0 / freqs, 0.012, 0.13)
    gains = s.levels(count, 0.6) * gain * (700 / np.maximum(freqs, 300)) ** 0.35
    s.grains(out, s.cloud_times(count, start, seconds, skew), freqs, t60s, gains, 0.75, 0.0, 0.35)


def footstep_water(s: Synth) -> Arr:
    out = s.canvas()
    for i, (at, level) in enumerate(_step_times(s)):
        length = s.d(0.26)
        env = attack_decay(length, 0.004 if i == 0 else 0.02, s.d(0.2))
        env *= 0.5 + 0.5 * slow_random(s.rng, len(env), 60, 12)
        s.add(out, s.burst(length, s.f(700), s.f(9000), env, 0.9, 1), at, 0.6 * level)
        s.add(out, thump(s.f(130), s.f(65), 0.03, 0.1, 0.16), at, 0.28 * level)
        _bubbles(s, out, int(s.lerp(10, 24)), at + 0.02, s.d(0.26), 0.45 * level, 1.4)
        drops = int(s.lerp(24, 60))
        s.grains(
            out,
            s.cloud_times(drops, at + 0.03, s.d(0.34), 1.6),
            s.spread_freqs(drops, 2500, 8500),
            s.rng.uniform(0.002, 0.008, drops),
            s.levels(drops) * 0.22 * level,
            0.9,
            0.4,
            0.2,
        )
    return out


def whoosh(s: Synth) -> Arr:
    length = s.d(s.lerp(0.55, 0.34))
    peak = s.pick((0.5, 0.36, 0.62, 0.44)) * s.jit(1.0, 0.08)
    top = s.f(s.jit(s.lerp(950, 1900), 0.18))
    centre = curve(length, [(0, top * 0.28), (peak, top), (1, top * 0.22)], log=True)
    env = curve(length, [(0, 0), (peak * 0.55, 0.22), (peak, 1), (1, 0)]) ** 1.4
    air = sweep_band(white(s.rng, samples(length), 0.8), centre, 1.7)
    low = sweep_band(white(s.rng, samples(length), 0.5), centre * 0.36, 1.3)
    x = unit(unit(air) + 0.55 * unit(low)) * env
    out = s.canvas()
    s.add(out, _fly_by(x, s.pick((1.0, -1.0)) * 0.75), 0.0)
    return out


def _fly_by(x: Arr, amount: float) -> Arr:
    """Pans a stereo layer from one side to the other during its length."""
    pan = np.linspace(-amount, amount, x.shape[-1])
    y = np.array(x if x.ndim == 2 else np.stack([x, x]))
    y[0] *= np.cos((pan + 1) * np.pi / 4) * np.sqrt(2)
    y[1] *= np.sin((pan + 1) * np.pi / 4) * np.sqrt(2)
    return y


def sword_swing(s: Synth) -> Arr:
    length = s.d(s.jit(s.lerp(0.36, 0.23), 0.12))
    n = samples(length)
    peak = s.pick((0.5, 0.36, 0.64, 0.44)) * s.uni(0.94, 1.06)
    speed = curve(length, [(0, 0.12), (peak, 1), (1, 0.1)])
    top = s.f(s.jit(s.lerp(2100, 3400) * s.pick((1.0, 1.35, 0.72, 1.15)), 0.08))
    # Vortex shedding behind the blade: pitch follows speed, level follows a high power of it.
    edge = sweep_band(white(s.rng, n, 0.7), top * speed**0.9 + 120, 0.55)
    tone = sweep_band(white(s.rng, n, 0.3), top * 0.52 * speed**0.9 + 90, 0.12)
    air = sweep_band(white(s.rng, n, 0.9), top * 0.42 * speed**0.8 + 150, 1.9)
    x = unit(unit(edge) + 0.4 * unit(tone) + 0.75 * unit(air)) * speed**2.6
    out = s.canvas()
    s.add(out, _fly_by(x, 0.8 * s.pick((1.0, -1.0))))
    ring_f = s.f(s.jit(3100, 0.1)) * np.array([1, 1.63, 2.41])
    ring = modal(ring_f, np.array([0.5, 0.35, 0.25]), np.array([1, 0.7, 0.5]), s.d(0.4), 0.2)
    s.add(out, unit(ring), peak * length * 0.8, s.lerp(0.012, 0.04), 0.2)
    return out


def _blade(s: Synth, base: float, bright: float) -> Arr:
    """Steel bar: free-free bending modes, split pairs (beating) and a dense field of high modes."""
    bend = np.array([1.0, 2.756, 5.404, 8.933, 13.34, 18.64])
    f = s.f(base) * bend * 2 ** s.rng.normal(0, 0.02, 6)
    split = f * (1 + s.rng.uniform(0.002, 0.007, 6))
    dense = s.spread_freqs(46, 1900, 15000) * (base / 520)
    freqs = np.concatenate([f, split, dense])
    t60s = s.d(2.4) / (1 + (freqs / 3600) ** 1.1) * s.rng.uniform(0.6, 1.3, len(freqs))
    amps = np.concatenate([np.array([0.35, 0.7, 1, 0.9, 0.7, 0.5]), np.full(6, 0.5), np.full(46, 0.26)])
    amps *= s.rng.uniform(0.5, 1.0, len(freqs))
    amps *= np.where(freqs > 5000, bright, 1.0)
    phases = s.rng.uniform(0, 2 * np.pi, len(freqs))
    return unit(modal(freqs, t60s, amps, min(s.d(1.5), 3.0), 0.06, phases))


def sword_clash(s: Synth) -> Arr:
    out = s.canvas()
    first, second = s.jit(540, 0.16), s.jit(735, 0.16)
    bright = s.lerp(0.7, 1.3)
    hits = [(0.002, 1.0)] + [
        (s.uni(0.014, 0.05) * (i + 1), 0.5 / (i + 1)) for i in range(s.pick((1, 2, 1, 3)))
    ]
    for i, (at, level) in enumerate(hits):
        s.add(out, _blade(s, first, bright), at, 0.6 * level, -0.45)
        s.add(out, _blade(s, second, bright), at + 0.0007, 0.55 * level, 0.45)
        tick = s.burst(0.03, 2500, 16000, attack_decay(0.03, 0.0002, 0.014), 0.5)
        s.add(out, tick, at, (0.8 if i == 0 else 0.4) * level)
    s.add(out, thump(s.f(420), s.f(170), 0.012, 0.07, 0.1), 0.002, s.lerp(0.25, 0.5))
    # Blades sliding along each other after the impact.
    length = s.d(s.jit(0.3, 0.2))
    slide = sweep_band(
        white(s.rng, samples(length), 0.8),
        curve(length, [(0, s.f(s.jit(4200))), (1, s.f(s.jit(7800)))], log=True),
        0.5,
    )
    grit = 0.4 + 0.6 * slow_random(s.rng, samples(length), 260, 60)
    slide = unit(slide * grit) * curve(length, [(0, 0.1), (0.25, 1), (1, 0)])
    s.add(out, slide, 0.02, s.lerp(0.10, 0.22))
    return out


def shield_block(s: Synth) -> Arr:
    out = s.canvas()
    s.add(out, _panel(s, s.jit(135, 0.12), 14, 0.2, s.d(0.35), 0.35), 0.002, 0.7)
    count = 30
    freqs = s.f(s.jit(310, 0.1)) * (1 + 0.72 * np.arange(count) + s.rng.uniform(0, 0.4, count))
    rim = modal(freqs, s.d(1.1) / (1 + freqs / 2600), s.rng.uniform(0.3, 1, count), s.d(0.8), 0.06)
    s.add(out, unit(rim), 0.002, 0.75, 0.25)
    s.add(out, thump(s.f(190), s.f(80), 0.025, 0.16, 0.24), 0.002, s.lerp(0.3, 0.5))
    s.add(out, s.burst(0.05, 900, 12000, attack_decay(0.05, 0.0003, 0.03)), 0.002, 0.65)
    if s.index % 2:
        s.add(out, unit(rim), s.uni(0.05, 0.09), 0.12, -0.3)
    return saturate(unit(out), s.lerp(0.8, 1.8))


def punch(s: Synth) -> Arr:
    out = s.canvas()
    # Alternating characters: balanced, slapping, heavy, crunchy.
    thud, smack, crack = s.pick(((1.0, 1.0, 1.0), (0.6, 1.7, 0.7), (1.25, 0.45, 0.5), (0.8, 0.9, 2.4)))
    at = 0.03
    wind = s.d(0.06)
    lead = sweep_band(white(s.rng, samples(wind)), curve(wind, [(0, 400), (1, 1300)], log=True), 1.4)
    s.add(out, unit(lead) * curve(wind, [(0, 0), (0.8, 1), (1, 0)]), 0.0, 0.07)
    s.add(
        out,
        thump(s.f(s.jit(210, 0.12)), s.f(s.jit(58, 0.1)), 0.022, s.d(0.2), s.d(0.26)),
        at,
        thud * s.lerp(0.8, 1.1),
    )
    flesh = s.burst(s.d(0.12), s.f(180), s.f(1100), attack_decay(s.d(0.12), 0.0012, s.d(0.09)), 0.4)
    s.add(out, flesh, at, 0.95)
    slap = s.burst(0.05, s.f(s.jit(1100, 0.2)), s.f(5200), attack_decay(0.05, 0.0004, s.jit(0.028)), 0.5)
    s.add(out, slap, at, smack * s.lerp(0.6, 1.1))
    if s.pick((True, False)):
        s.add(out, slap[:, : samples(0.03)], at + s.uni(0.007, 0.013), 0.3, 0.3)
    count = int(s.lerp(6, 34))
    s.grains(
        out,
        s.cloud_times(count, at + 0.003, s.d(0.06), 1.3),
        s.spread_freqs(count, 700, 3200),
        s.rng.uniform(0.003, 0.012, count),
        s.levels(count) * crack * s.lerp(0.15, 0.45),
        0.4,
        0.5,
    )
    cloth = s.burst(s.d(0.16), 1500, 7000, attack_decay(s.d(0.16), 0.02, s.d(0.12)), 0.9, 1)
    s.add(out, cloth, at + 0.01, 0.07)
    return saturate(unit(out), s.lerp(1.3, 3.0), 0.12)


def arrow_shot(s: Synth) -> Arr:
    out = s.canvas()
    f0 = s.f(s.jit(118, 0.12))
    k = np.arange(1, 17)
    # Loose string: slightly stiff harmonics, excited near one end.
    freqs = f0 * k * np.sqrt(1 + 0.0009 * k**2)
    string = modal(freqs, s.d(0.35) / (1 + 0.28 * k), np.abs(np.sin(k * 0.47)) / k**0.6, s.d(0.35), 0.4)
    s.add(out, unit(string), 0.004, 0.55)
    s.add(out, _panel(s, s.jit(240, 0.1), 10, 0.09, 0.14, 0.5), 0.004, 0.5, -0.2)
    s.add(out, s.burst(0.03, 1500, 9000, attack_decay(0.03, 0.0004, 0.014)), 0.004, 0.35)
    length = s.d(s.lerp(0.5, 0.34))
    top = s.f(s.jit(s.lerp(2600, 4200), 0.12))
    centre = curve(length, [(0, top), (1, top * 0.42)], log=True)
    flutter = 0.65 + 0.35 * np.sin(phase_of(s.jit(58), samples(length)))
    air = sweep_band(white(s.rng, samples(length), 0.6), centre, 0.8) * flutter
    air = unit(air) * curve(length, [(0, 0), (0.1, 1), (0.45, 0.45), (1, 0)])
    s.add(out, _fly_by(air, 0.6), 0.012, 0.6)
    return out


def jump(s: Synth) -> Arr:
    out = s.canvas()
    push = s.burst(0.08, s.f(300), s.f(2600), attack_decay(0.08, 0.008, 0.06), 0.5)
    s.add(out, push, 0.0, 0.35)
    s.add(out, thump(s.f(130), s.f(75), 0.02, 0.07, 0.12), 0.0, 0.4)
    length = s.d(s.jit(0.26, 0.1))
    n = samples(length)
    start, top, bend = s.pick(((230, 620, 0.7), (270, 560, 0.4), (200, 700, 0.8), (250, 760, 0.55)))
    low, high = s.f(s.jit(start, 0.05)), s.f(s.jit(top, 0.05))
    rise = curve(length, [(0, low), (bend, high), (1, high * s.pick((1.15, 0.85, 1.25)))], log=True)
    tone = np.sin(phase_of(rise, n) + 0.5 * np.sin(2 * phase_of(rise, n)))
    tone += 0.25 * np.sin(3 * phase_of(rise, n))
    s.add(out, unit(tone) * curve(length, [(0, 0), (0.12, 1), (0.5, 0.55), (1, 0)]), 0.01, 0.42)
    air = sweep_band(white(s.rng, n, 0.9), rise * 3.6, 1.4)
    s.add(out, unit(air) * curve(length, [(0, 0), (0.45, 1), (1, 0)]), 0.01, s.lerp(0.25, 0.5))
    return out


def land(s: Synth) -> Arr:
    out = s.canvas()
    gap = s.d(s.jit(0.028, 0.35))
    for at, level, pan in ((0.003, 1.0, -0.25), (0.003 + gap, 0.75, 0.25)):
        s.add(
            out,
            thump(s.f(s.jit(140, 0.1)), s.f(s.jit(50, 0.08)), 0.03, s.d(0.2), s.d(0.28)),
            at,
            0.5 * level,
            pan / 2,
        )
        s.add(
            out, s.burst(0.09, s.f(160), s.f(1300), attack_decay(0.09, 0.0015, 0.07)), at, 0.65 * level, pan
        )
        s.add(
            out, s.burst(0.04, s.f(1500), s.f(7500), attack_decay(0.04, 0.0006, 0.02)), at, 0.42 * level, pan
        )
    count = int(s.lerp(25, 80))
    s.grains(
        out,
        s.cloud_times(count, 0.01, s.d(0.2), 1.7),
        s.spread_freqs(count, 1400, 7000),
        s.rng.uniform(0.002, 0.009, count),
        s.levels(count) * 0.36,
        0.7,
        0.6,
    )
    s.add(out, s.burst(s.d(0.2), 1200, 6000, attack_decay(s.d(0.2), 0.03, s.d(0.15)), 0.9, 1), 0.015, 0.09)
    return saturate(unit(out), s.lerp(0.9, 2.0))


def _creak(s: Synth, seconds: float, low: float, high: float, roughness: float = 1.0) -> Arr:
    """Stick-slip friction: irregular slips exciting the resonances of the wood and the hinge."""
    n = samples(seconds)
    rate = low * (high / low) ** slow_random(s.rng, n, 5.0 / max(seconds, 0.4), 0.6)
    jitter = np.repeat(s.rng.uniform(1 - 0.3 * roughness, 1 + 0.3 * roughness, n // 64 + 1), 64)[:n]
    slips = np.diff(np.floor(np.cumsum(rate * jitter) / SR), prepend=0.0)
    slips *= np.repeat(s.rng.uniform(0.4, 1.0, n // 256 + 1), 256)[:n]
    f0 = s.f(s.jit(410, 0.12))
    ratios = np.array([1, 1.71, 2.66, 3.9, 5.7, 8.2, 11.5])
    body = modal(
        f0 * ratios,
        np.array([0.05, 0.045, 0.04, 0.03, 0.02, 0.015, 0.01]),
        np.array([0.7, 1, 0.9, 0.8, 0.5, 0.35, 0.2]),
        0.06,
        0.12,
    )
    return unit(np.convolve(slips, body)[:n])


def _latch(s: Synth, bright: float) -> Arr:
    freqs = s.f(s.jit(1250, 0.12)) * np.array([1, 1.58, 2.37, 3.3, 4.6, 6.2])
    amps = np.array([0.6, 1, 0.9, 0.7, 0.5, 0.35]) * np.array([1, 1, 1, bright, bright, bright])
    return unit(modal(freqs, np.array([0.06, 0.05, 0.04, 0.03, 0.025, 0.02]), amps, 0.08, 0.2))


def door_open(s: Synth) -> Arr:
    out = s.canvas()
    for at, level in ((0.004, 0.55), (s.d(s.jit(0.085, 0.2)), 0.85)):
        s.add(out, _latch(s, 1.0), at, level * 0.7, -0.2)
        s.add(out, _panel(s, s.jit(170), 8, 0.08, 0.12, 0.8), at, level * 0.35, -0.2)
    length = s.d(s.jit(1.05, 0.12))
    start = s.d(0.22)
    rate = s.jit(1.0, 0.25)
    creak = _creak(s, length, 38 * rate, s.lerp(120, 210) * rate)
    swell = 0.25 + 0.75 * slow_random(s.rng, samples(length), 5, 0.8)
    creak = creak * swell * curve(length, [(0, 0), (0.12, 1), (0.8, 0.7), (1, 0)])
    s.add(out, creak, start, s.lerp(0.35, 0.7), 0.15)
    air = s.burst(length, 90, 420, curve(length, [(0, 0), (0.4, 1), (1, 0)]), 0.8, 1)
    s.add(out, air, start, 0.10)
    return out


def door_close(s: Synth) -> Arr:
    out = s.canvas()
    lead = s.d(0.16)
    s.add(out, s.burst(lead, 120, 700, curve(lead, [(0, 0), (0.85, 1), (1, 0.2)]), 0.8, 1), 0.0, 0.08)
    s.add(
        out, _panel(s, s.jit(78 * s.pick((1.0, 1.25, 0.88, 1.12)), 0.06), 18, 0.3, s.d(0.45), 0.5), lead, 0.9
    )
    s.add(out, thump(s.f(115), s.f(48), 0.03, s.d(0.24), s.d(0.34)), lead, s.lerp(0.4, 0.7))
    s.add(out, s.burst(0.07, 300, 5200, attack_decay(0.07, 0.0006, 0.05)), lead, s.lerp(0.5, 0.85))
    s.add(out, _latch(s, 0.8), lead + s.d(s.jit(0.03, 0.3)), 0.4, 0.2)
    for i in range(s.pick((2, 3, 1))):
        s.add(out, _latch(s, 0.6), lead + s.d(0.075 + 0.05 * i * s.jit(1, 0.2)), 0.13 / (i + 1), 0.25)
    return saturate(unit(out), s.lerp(0.8, 1.8))


def glass_break(s: Synth) -> Arr:
    out = s.canvas()
    s.add(out, s.burst(0.05, 1800, 17000, attack_decay(0.05, 0.0002, 0.03), 0.6), 0.002, 0.8)
    s.add(out, thump(s.f(380), s.f(150), 0.012, 0.06, 0.09), 0.002, 0.35)
    count = 26
    pane = s.spread_freqs(count, 700, 6500)
    plate = modal(pane, s.d(0.22) * s.rng.uniform(0.4, 1.3, count), s.rng.uniform(0.3, 1, count), 0.4, 0.08)
    s.add(out, unit(plate), 0.002, 0.55)
    shards = int(s.lerp(70, 190))
    # Falling shards: a dense first burst, then sparser bounces on the floor.
    for start, length, share, level in ((0.01, 0.22, 0.45, 0.5), (0.2, 0.75, 0.55, 0.34)):
        m = int(shards * share)
        s.grains(
            out,
            s.cloud_times(m, s.d(start), s.d(length), 1.5),
            s.spread_freqs(m, 2100, 13500),
            s.d(1.0) * s.rng.uniform(0.02, 0.16, m),
            s.levels(m, 0.8) * level,
            0.95,
            0.06,
        )
    for _ in range(s.pick((3, 5, 4))):
        # A few larger pieces ring at two or three related pitches.
        f = s.f(s.uni(1700, 4300)) * np.array([1, 2.32, 4.25])
        piece = modal(f, np.array([0.3, 0.2, 0.1]), np.array([1, 0.7, 0.5]), 0.3, 0.05)
        s.add(out, unit(piece), s.d(s.uni(0.08, 0.7)), s.uni(0.08, 0.2), s.uni(-0.8, 0.8))
    crush = s.burst(s.d(0.4), 3500, 15000, attack_decay(s.d(0.4), 0.004, s.d(0.3)), 0.9, 1)
    s.add(out, crush, 0.004, 0.16)
    return out


def wood_break(s: Synth) -> Arr:
    out = s.canvas()
    snaps = [(0.004, 1.0)] + [(s.d(s.uni(0.03, 0.24)), s.uni(0.25, 0.7)) for _ in range(int(s.lerp(3, 7)))]
    for at, level in snaps:
        pan = s.uni(-0.5, 0.5)
        s.add(out, _panel(s, s.uni(130, 330), 14, 0.13, 0.22, s.uni(0.15, 0.5)), at, 0.7 * level, pan)
        crack = s.burst(0.04, s.f(1100), s.f(9500), attack_decay(0.04, 0.0002, 0.018), 0.4)
        s.add(out, crack, at, 0.6 * level, pan)
    count = int(s.lerp(60, 150))
    s.grains(
        out,
        s.cloud_times(count, 0.006, s.d(0.4), 1.6),
        s.spread_freqs(count, 600, 5200),
        s.rng.uniform(0.003, 0.02, count),
        s.levels(count, 0.8) * 0.45,
        0.8,
        0.4,
    )
    s.add(out, thump(s.f(150), s.f(62), 0.03, 0.16, 0.24), 0.004, s.lerp(0.3, 0.55))
    for _ in range(s.pick((3, 2, 4))):
        s.add(
            out, _panel(s, s.uni(260, 620), 7, 0.1, 0.15, 0.7), s.d(s.uni(0.25, 0.6)), 0.16, s.uni(-0.9, 0.9)
        )
    return saturate(unit(out), s.lerp(0.9, 2.0))


def water_splash(s: Synth) -> Arr:
    out = s.canvas()
    s.add(out, thump(s.f(170), s.f(55), 0.04, s.d(0.2), s.d(0.28)), 0.004, s.lerp(0.35, 0.7))
    length = s.d(0.95)
    n = samples(length)
    cutoff = curve(length, [(0, s.f(9000)), (0.25, s.f(5200)), (1, s.f(1500))], log=True)
    sheet = highpass(sweep_low(white(s.rng, n, 0.95), cutoff, 1.2), s.f(320))
    env = curve(length, [(0, 0), (0.015, 1), (0.10, 0.45), (0.24, 0.62), (0.5, 0.2), (1, 0)])
    env = env * (0.45 + 0.55 * slow_random(s.rng, n, 45, 6))
    s.add(out, unit(sheet) * env, 0.004, 0.75)
    cavity = sweep_band(
        white(s.rng, samples(s.d(0.3)), 0.4),
        curve(s.d(0.3), [(0, s.f(260)), (1, s.f(720))], log=True),
        0.6,
    )
    s.add(out, unit(cavity) * curve(s.d(0.3), [(0, 0), (0.35, 1), (1, 0)]), s.d(0.05), 0.5)
    _bubbles(s, out, int(s.lerp(45, 130)), s.d(0.05), s.d(0.9), 0.42, 1.4)
    drops = int(s.lerp(120, 320))
    s.grains(
        out,
        s.cloud_times(drops, s.d(0.12), s.d(1.05), 1.4),
        s.spread_freqs(drops, 1800, 9000),
        s.rng.uniform(0.003, 0.012, drops),
        s.levels(drops, 0.8) * 0.4,
        0.95,
        0.3,
        0.25,
    )
    return out


def _voice(s: Synth, seconds: float, pitch: Arr, openness: Arr, rough: float) -> Arr:
    """Large animal throat: jittered glottal pulses with period doubling, breath and formants."""
    n = samples(seconds)
    wander = 2 ** (0.16 * (slow_random(s.rng, n, 14, 1.5) - 0.5))
    flutter = 2 ** (0.10 * rough * (slow_random(s.rng, n, 90, 25) - 0.5))
    phase = np.cumsum(pitch[:n] * wander * flutter) / SR
    cycle = phase % 1.0
    # Asymmetric glottal flow derivative: slow opening, abrupt closure.
    pulse = np.where(cycle < 0.62, np.sin(np.pi * cycle / 0.62) ** 2 * 0.45, 0.0)
    pulse -= np.exp(-(((cycle - 0.64) / 0.035) ** 2))
    index = np.floor(phase).astype(np.int64)
    shimmer = s.rng.uniform(1 - 0.55 * rough, 1.0, int(index[-1]) + 2)
    shimmer[::2] *= 1 - 0.5 * rough
    pulse *= shimmer[index]
    breath = white(s.rng, n, 0.7) * (0.12 + 0.88 * np.sin(np.pi * np.minimum(cycle / 0.62, 1.0)) ** 2)
    # Radiation at the mouth brightens the source by a few dB per octave.
    source = tilt(np.stack([pulse, pulse]) + 0.30 * breath, 2.4)
    size = s.freq
    tract: list[tuple[Control, float, float]] = [
        ((280 + 430 * openness) * size, 110.0 * size + 30, 1.0),
        ((820 + 520 * openness) * size, 190.0 * size + 40, 0.95),
        ((1900 + 500 * openness) * size, 340.0 * size + 60, 0.7),
        (3400.0 * size, 900.0 * size, 0.42),
    ]
    voiced = formants(source, tract)
    # A long throat radiates little treble: without this, big animals hiss like a small speaker.
    return unit(lowpass(saturate(unit(voiced), 1.2 + 2.6 * rough, 0.2), 4200 * size, 1))


def creature_growl(s: Synth) -> Arr:
    length = s.d(s.jit(1.35, 0.14))
    base = s.f(s.jit(s.lerp(62, 78), 0.10))
    shape = s.pick(
        (
            [(0, 0.85), (0.3, 1.1), (1, 0.7)],
            [(0, 1.0), (0.5, 0.82), (0.8, 1.15), (1, 0.75)],
            [(0, 0.75), (0.7, 1.2), (1, 0.8)],
        )
    )
    pitch = base * curve(length, shape, log=True)
    n = samples(length)
    openness = np.clip(
        curve(length, [(0, 0.1), (0.45, 0.75), (1, 0.05)]) + 0.35 * slow_random(s.rng, n, 4), 0, 1
    )
    env = curve(length, [(0, 0), (0.12, 0.8), (0.5, 1), (0.8, 0.6), (1, 0)])
    # The rattle of a growl comes from slow closures of the throat.
    gate = 0.35 + 0.65 * np.abs(
        np.sin(np.pi * np.cumsum(s.lerp(21, 30) * 2 ** (slow_random(s.rng, n, 6) - 0.5)) / SR)
    )
    x = _voice(s, length, pitch, openness, s.lerp(0.55, 0.95)) * env * gate
    out = s.canvas()
    s.add(out, x)
    s.add(out, lowpass(x, 160 * s.freq + 60), 0.0, 0.6)
    return out


def creature_roar(s: Synth) -> Arr:
    length = s.d(s.jit(1.9, 0.10))
    base = s.f(s.jit(s.lerp(95, 135), 0.10))
    crest = s.jit(1.9, 0.1)
    pitch = base * curve(length, [(0, 0.7), (0.16, crest), (0.5, crest * 0.85), (1, 0.5)], log=True)
    openness = curve(length, [(0, 0.05), (0.18, 1), (0.6, 0.85), (1, 0.15)])
    env = curve(length, [(0, 0), (0.1, 0.85), (0.25, 1), (0.62, 0.7), (1, 0)])
    out = s.canvas()
    for detune, level, pan in ((1.0, 1.0, 0.0), (0.53, 0.75, -0.35), (1.31, 0.3, 0.35)):
        s.add(out, _voice(s, length, pitch * detune, openness, s.lerp(0.7, 1.0)) * env, 0.0, level, pan)
    n = samples(length)
    spit = tilt(white(s.rng, n, 0.9), -3)
    throat = sweep_band(spit, s.f(900) + s.f(900) * openness, 1.8)
    s.add(out, unit(throat) * env * (0.5 + 0.5 * slow_random(s.rng, n, 40, 12)), 0.0, 0.35)
    return fade_end(saturate(unit(out), s.lerp(1.1, 2.2)), 0.02)


def heartbeat_loop(s: Synth) -> Arr:
    out = s.canvas()
    seconds = s.n / SR
    beats = max(1, round(seconds * s.lerp(58, 128) * s.pick((1.0, 1.1, 0.9, 1.2)) / 60))
    period = seconds / beats
    for i in range(beats):
        for offset, level, f in ((0.02, 1.0, 62.0), (0.02 + min(0.3, period * 0.34), 0.62, 78.0)):
            beat = thump(s.f(s.jit(f * 1.5, 0.03)), s.f(f * 0.72), 0.03, 0.2, 0.3)
            valve = band(white(s.rng, samples(0.09), 0.3), s.f(90), s.f(420)) * attack_decay(
                0.09, 0.012, 0.08
            )
            at = i * period + offset
            # The knock against the ribs carries the beat on phones and laptops, which play no bass.
            knock = modal(
                np.array([210.0, 340.0, 520.0, 790.0]) * s.freq * f / 62,
                np.array([0.09, 0.07, 0.05, 0.035]),
                np.array([1.0, 0.7, 0.45, 0.25]),
                0.12,
                contact_ms=2.5,
            )
            s.add(out, unit(knock), at + 0.004, 1.1 * level * s.jit(1, 0.06))
            s.add(out, beat, at, level * s.jit(1, 0.05))
            s.add(out, unit(valve), at, 0.5 * level)
    t = time_axis(seconds)[: s.n]
    flow = 0.5 - 0.5 * np.cos(2 * np.pi * beats * t / seconds)
    bed = band(white(s.rng, s.n, 0.5), 40, 190, 2, loop=True)
    return saturate(unit(out), 2.8, 0.15, True) + 0.035 * unit(bed) * flow
