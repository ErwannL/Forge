"""Pickups, rewards and interface sounds. Pitched in equal temperament at neutral settings."""

from __future__ import annotations

import numpy as np

from .dsp import (
    Arr,
    attack_decay,
    curve,
    modal,
    phase_of,
    samples,
    saw,
    sweep_band,
    sweep_low,
    thump,
    unit,
    white,
    widen,
)
from .synth import Synth


def note(semitones: float) -> float:
    """Frequency of a note given in semitones from C5."""
    return 523.2511 * float(2.0 ** (semitones / 12))


def _mallet(s: Synth, f: float, seconds: float, bright: float = 1.0) -> Arr:
    """Marimba/glass hybrid: tuned partials, soft attack noise, light chorus."""
    tone = modal(
        f * np.array([1.0, 2.0, 3.01, 4.02, 6.8, 9.9]),
        seconds * np.array([1.0, 0.6, 0.4, 0.28, 0.12, 0.07]),
        np.array([1.0, 0.4, 0.22 * bright, 0.3 * bright, 0.12 * bright, 0.06 * bright]),
        seconds * 1.1,
        0.5,
    )
    out = widen(unit(tone))
    tick = s.burst(0.012, 2500, 9000, attack_decay(0.012, 0.0006, 0.007), 0.5)
    out[:, : tick.shape[1]] += 0.06 * bright * tick
    return out


def _bell(s: Synth, f: float, seconds: float, index: float = 1.6) -> Arr:
    """FM bell with an inharmonic modulator whose brightness dies before the note."""
    n = samples(seconds)
    env = attack_decay(seconds, 0.002, seconds * 0.95)
    mod = attack_decay(seconds, 0.001, seconds * 0.45)
    carrier = phase_of(f, n)
    x = np.sin(carrier + index * mod * np.sin(3.5 * carrier)) + 0.35 * np.sin(2 * carrier) * env
    return widen(unit(x * env))


def coin(s: Synth) -> Arr:
    out = s.canvas()
    low, high = s.pick(((11, 16), (11, 18), (9, 14), (12, 19), (11, 23), (7, 12), (14, 19), (12, 16)))
    gap = s.d(s.pick((0.075, 0.062, 0.09, 0.07)))
    ring = s.d(s.lerp(0.55, 0.85))
    for at, step, seconds, level in ((0.001, low, gap * 2.4, 0.75), (gap, high, ring, 1.0)):
        f = s.f(note(step))
        # Harmonic body for the pitch, plus real coin modes (free circular plate) for the metal.
        body = modal(
            f * np.array([1, 2, 3, 4, 5]),
            seconds * np.array([1, 0.7, 0.45, 0.3, 0.2]),
            np.array([1, 0.45, 0.42, 0.2, 0.18]),
            seconds,
            0.2,
        )
        s.add(out, widen(unit(body), 0.7), at, 0.62 * level)
        plate = s.f(s.jit(5250, 0.03)) * np.array([1, 1.73, 2.33, 2.72])
        clink = modal(
            plate, s.d(1) * np.array([0.3, 0.2, 0.16, 0.1]), np.array([1, 0.8, 0.6, 0.4]), 0.3, 0.05
        )
        s.add(out, unit(clink), at, s.lerp(0.16, 0.32) * level, 0.35 if at > 0.01 else -0.35)
        s.add(out, s.burst(0.008, 4000, 15000, attack_decay(0.008, 0.0002, 0.004)), at, 0.22 * level)
    return out


def pickup(s: Synth) -> Arr:
    out = s.canvas()
    pop = s.d(0.07)
    rise = curve(pop, [(0, s.f(260)), (1, s.f(s.jit(820, 0.1)))], log=True)
    bubble = np.sin(phase_of(rise, samples(pop))) * attack_decay(pop, 0.003, pop)
    s.add(out, bubble, 0.0, 0.6)
    steps = s.pick(((7, 14), (4, 12), (9, 16), (2, 9), (7, 19), (5, 12), (4, 11), (7, 12)))
    for i, step in enumerate(steps):
        s.add(
            out, _mallet(s, s.f(note(step)), s.d(0.3), s.lerp(0.6, 1.5)), s.d(0.03 + 0.06 * i), 0.55 + 0.2 * i
        )
    s.add(
        out,
        s.burst(s.d(0.12), 5000, 14000, attack_decay(s.d(0.12), 0.02, s.d(0.09)), 1.0, 1),
        s.d(0.06),
        0.07,
    )
    return out


def _supersaw(s: Synth, freq: Arr, cutoff: Arr) -> Arr:
    """Seven detuned saws spread across the stereo field, then a moving low-pass."""
    n = len(freq)
    out = np.zeros((2, n))
    for i, cents in enumerate((-16, -10, -5, 0, 5, 10, 16)):
        voice = saw(freq * 2 ** (cents / 1200), s.uni(0, 1))
        pan = (i % 2 * 2 - 1) * abs(cents) / 16
        out[0] += voice * np.cos((pan + 1) * np.pi / 4)
        out[1] += voice * np.sin((pan + 1) * np.pi / 4)
    return unit(sweep_low(out, cutoff, 2))


def power_up(s: Synth) -> Arr:
    out = s.canvas()
    length = s.d(0.72)
    n = samples(length)
    root = s.f(note(s.pick((-12, -10, -7, -14))))
    span = s.pick((12, 19, 14, 24))
    freq = curve(length, [(0, root), (1, root * 2 ** (span / 12))], log=True)
    cutoff = curve(length, [(0, 500), (0.85, s.lerp(5000, 11000)), (1, 6000)], log=True)
    env = curve(length, [(0, 0), (0.06, 0.7), (0.85, 1), (1, 0)])
    s.add(out, _supersaw(s, freq, cutoff) * env, 0.0, 0.42)
    arpeggio = s.pick(
        ((0, 4, 7, 12, 16, 19), (0, 5, 9, 12, 17, 21), (0, 3, 7, 12, 15, 19), (0, 7, 12, 14, 19, 24))
    )
    for i, step in enumerate(arpeggio):
        at = length * i / len(arpeggio)
        s.add(out, _mallet(s, root * 2 ** (1 + step / 12), s.d(0.3), 1.4), at, 0.34 + 0.04 * i, 0.5 - i % 2)
    final = root * 2 ** (1 + arpeggio[-1] / 12)
    s.add(out, _bell(s, final, s.d(0.75), 1.1), length, 0.55)
    s.add(out, _bell(s, final / 2, s.d(0.75), 0.8), length, 0.3)
    air = sweep_band(white(s.rng, n, 1.0), freq * 6, 1.0)
    s.add(out, unit(air) * env**2, 0.0, 0.12)
    s.add(out, thump(s.f(180), s.f(60), 0.03, 0.2, 0.26), length, s.lerp(0.2, 0.5))
    return out


def level_up(s: Synth) -> Arr:
    out = s.canvas()
    root = s.f(note(s.pick((-12, -10, -8, -7))))
    beat = s.d(0.105)
    melody = s.pick(((0, 4, 7, 12), (0, 7, 5, 12), (0, 4, 9, 12), (7, 9, 11, 12)))
    chord = (12, 16, 19, 24)
    hits: list[tuple[float, tuple[int, ...], float]] = [
        (i * beat, (step,), 0.24) for i, step in enumerate(melody[:3])
    ]
    hits.append((3 * beat + s.d(0.03), chord, 1.15))
    for at, steps, seconds in hits:
        length = s.d(seconds)
        n = samples(length)
        for i, step in enumerate(steps):
            f = root * 2 ** (step / 12)
            vib = 1 + 0.004 * np.sin(phase_of(5.6, n)) * curve(length, [(0, 0), (0.4, 1), (1, 1)])
            # Brass-like: the filter opens with the envelope.
            env = curve(length, [(0, 0), (0.05, 1), (0.3, 0.65), (1, 0)])
            brass = _supersaw(s, f * vib, f * 1.5 + s.lerp(1800, 4200) * env) * env
            s.add(out, brass, at, 0.42 / len(steps) ** 0.6, (0.0, -0.4, 0.4, 0.0)[i])
            s.add(out, _bell(s, f * 2, length, 1.0), at, 0.26 / len(steps) ** 0.6)
        s.add(out, thump(s.f(140), s.f(62), 0.03, 0.16, 0.22), at, 0.28)
    for i in range(10):
        f = root * 2 ** (2 + s.pick((0, 4, 7, 12, 16), i) / 12)
        s.add(out, _mallet(s, f, s.d(0.3), 1.5), 3 * beat + s.d(0.06 * i + 0.1), 0.13, s.uni(-0.9, 0.9))
    return out


def ui_click(s: Synth) -> Arr:
    """Two-stage switch: press, then a lighter release."""
    out = s.canvas()
    f = s.f(s.jit(1750, 0.10))
    for at, level, k in ((0.001, 1.0, 1.0), (0.001 + s.d(s.jit(0.034, 0.2)), s.lerp(0.2, 0.42), 1.28)):
        body = modal(
            f * k * np.array([0.32, 1, 1.83, 2.76, 4.1]),
            s.d(1) * np.array([0.035, 0.026, 0.017, 0.012, 0.008]),
            np.array([0.7, 1, 0.6, 0.45, 0.3]),
            s.d(0.045),
            s.lerp(0.35, 0.12),
        )
        s.add(out, widen(unit(body), 0.4), at, level)
        tick = s.burst(0.006, 3000, 14000, attack_decay(0.006, 0.0001, 0.003), 0.5)
        s.add(out, tick, at, 0.25 * level)
    return out


def ui_hover(s: Synth) -> Arr:
    out = s.canvas()
    length = s.d(0.075)
    n = samples(length)
    f = s.f(note(s.pick((12, 14, 11, 16, 9))))
    phase = phase_of(curve(length, [(0, f * 0.94), (0.4, f), (1, f)]), n)
    env = curve(length, [(0, 0), (0.14, 1), (0.45, 0.35), (1, 0)])
    s.add(out, widen((np.sin(phase) + 0.18 * np.sin(2 * phase)) * env), 0.0, 0.8)
    air = s.burst(length, 3000, 11000, env, 1.0, 1)
    s.add(out, air, 0.0, s.lerp(0.06, 0.2))
    return out


def ui_success(s: Synth) -> Arr:
    out = s.canvas()
    motif = s.pick(((0, 4, 7), (0, 7), (4, 7, 12), (0, 5, 9), (7, 12), (0, 4, 7, 12)))
    root = s.f(note(5))
    for i, step in enumerate(motif):
        last = i == len(motif) - 1
        f = root * 2 ** (step / 12)
        at = 0.001 + i * s.d(0.085)
        s.add(out, _mallet(s, f, s.d(0.75 if last else 0.4), s.lerp(0.7, 1.4)), at, 0.75 if last else 0.6)
        s.add(out, _bell(s, f * 2, s.d(0.6), 1.0), at, 0.24)
        s.add(out, _mallet(s, f / 2, s.d(0.5), 0.5), at, 0.2)
    return out


def ui_error(s: Synth) -> Arr:
    out = s.canvas()
    steps = s.pick(((0, -1), (0, -3), (0, 0), (0, -6), (1, -2)))
    root = s.f(note(-18))
    for i, step in enumerate(steps):
        length = s.d(0.13 if i == 0 else 0.24)
        n = samples(length)
        f = root * 2 ** (step / 12)
        env = curve(length, [(0, 0), (0.05, 1), (0.55, 0.8), (1, 0)])
        # Two clashing voices (minor second) sound wrong without being harsh.
        reed = saw(np.full(n, f)) + 0.6 * saw(np.full(n, f * 2 ** (1.0 / 12)), 0.4)
        reed = sweep_low(reed, curve(length, [(0, 3000), (1, 900)], log=True) * s.lerp(0.7, 1.4), 2)
        s.add(out, widen(unit(reed) * env), 0.001 + i * s.d(0.15), 0.75)
        s.add(out, np.sin(phase_of(f, n)) * env, 0.001 + i * s.d(0.15), 0.35)
    return out


def notification(s: Synth) -> Arr:
    out = s.canvas()
    motif = s.pick(((7, 12), (12, 7), (4, 11), (7, 11, 14), (12, 16), (9, 16), (0, 7, 12), (14, 11)))
    root = s.f(note(0))
    for i, step in enumerate(motif):
        last = i == len(motif) - 1
        f = root * 2 ** (step / 12)
        at = 0.001 + i * s.d(0.13)
        s.add(out, _bell(s, f, s.d(1.15 if last else 0.7), s.lerp(0.9, 2.0)), at, 0.6, 0.3 * (i % 2 * 2 - 1))
        s.add(out, _mallet(s, f, s.d(0.5), 0.8), at, 0.35)
    return out
