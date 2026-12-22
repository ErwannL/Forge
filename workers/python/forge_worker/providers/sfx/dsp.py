"""Signal-processing building blocks shared by the sound recipes.

Mono signals have shape (n,), stereo signals (2, n). Decay arguments are T60 times in seconds.
Functions taking `loop=True` treat the buffer as circular, which makes loops seamless by design.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt
from scipy import fft, signal

SR = 48_000
#: Loop lengths are multiples of this, so that every short-time analysis hop divides them.
LOOP_QUANTUM = 480
LN_1000 = 6.9078

Arr = npt.NDArray[np.float64]
Control = float | Arr


def samples(seconds: float) -> int:
    return max(8, int(round(seconds * SR)))


def time_axis(seconds: float) -> Arr:
    return np.arange(samples(seconds), dtype=np.float64) / SR


def decay(t: Arr, t60: float) -> Arr:
    return np.asarray(np.exp(-LN_1000 * t / max(t60, 1e-4)), dtype=np.float64)


def attack_decay(seconds: float, attack: float, t60: float) -> Arr:
    """Raised-cosine attack followed by an exponential decay, faded at the very end."""
    t = time_axis(seconds)
    env = decay(np.maximum(t - attack, 0.0), t60)
    rise = min(max(1, int(attack * SR)), len(t))
    env[:rise] = 0.5 - 0.5 * np.cos(np.pi * np.arange(rise) / rise)
    return fade_end(env, 0.004)


def fade_end(x: Arr, seconds: float) -> Arr:
    n = min(x.shape[-1], samples(seconds))
    x[..., -n:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)
    return x


def curve(seconds: float, points: Sequence[tuple[float, float]], log: bool = False) -> Arr:
    """Automation curve through (position 0..1, value) points; smooth between points."""
    x = np.linspace(0.0, 1.0, samples(seconds))
    pos = np.array([p for p, _ in points])
    val = np.array([v for _, v in points], dtype=np.float64)
    if log:
        val = np.log(val)
    k = np.clip(np.searchsorted(pos, x, side="right") - 1, 0, len(pos) - 2)
    u = np.clip((x - pos[k]) / np.maximum(pos[k + 1] - pos[k], 1e-9), 0.0, 1.0)
    u = u * u * (3.0 - 2.0 * u)
    y = val[k] + (val[k + 1] - val[k]) * u
    return np.asarray(np.exp(y) if log else y, dtype=np.float64)


def white(rng: np.random.Generator, n: int, width: float = 0.6) -> Arr:
    """Stereo white noise whose left/right correlation goes from mono (0) to independent (1)."""
    mid, side = rng.standard_normal((2, n))
    angle = width * np.pi / 4
    left = np.cos(angle) * mid + np.sin(angle) * side
    right = np.cos(angle) * mid - np.sin(angle) * side
    return np.stack([left, right])


def spectral(x: Arr, response: Callable[[Arr], npt.NDArray[np.complex128] | Arr], loop: bool = False) -> Arr:
    """Applies a frequency response given as a function of the frequency in Hz (circular on loops)."""
    n = x.shape[-1]
    size = n if loop else fft.next_fast_len(n + 4096, real=True)
    spec = fft.rfft(x, size, axis=-1)
    freqs = np.maximum(fft.rfftfreq(size, 1 / SR), 1.0)
    out: Arr = fft.irfft(spec * response(freqs), size, axis=-1)[..., :n]
    return out


def tilt(x: Arr, db_per_octave: float, loop: bool = False) -> Arr:
    """Colours a signal: -3 turns white noise into pink, -6 into brown (reference 1 kHz)."""
    k = db_per_octave / 6.0206
    return spectral(x, lambda f: (np.maximum(f, 25.0) / 1000.0) ** k, loop)


def band(x: Arr, low: float, high: float, order: int = 2, loop: bool = False) -> Arr:
    """Band-pass; causal (keeps transients sharp) on one-shots, circular on loops."""
    low, high = max(low, 10.0), min(high, SR * 0.46)
    low = min(low, high * 0.8)
    if loop:
        return spectral(
            x, lambda f: 1 / np.sqrt((1 + (low / f) ** (2 * order)) * (1 + (f / high) ** (2 * order))), True
        )
    sos = signal.butter(order, [low, high], "bandpass", fs=SR, output="sos")
    return np.asarray(signal.sosfilt(sos, x, axis=-1), dtype=np.float64)


def lowpass(x: Arr, high: float, order: int = 2) -> Arr:
    sos = signal.butter(order, min(high, SR * 0.46), "lowpass", fs=SR, output="sos")
    return np.asarray(signal.sosfilt(sos, x, axis=-1), dtype=np.float64)


def highpass(x: Arr, low: float, order: int = 2) -> Arr:
    sos = signal.butter(order, low, "highpass", fs=SR, output="sos")
    return np.asarray(signal.sosfilt(sos, x, axis=-1), dtype=np.float64)


def moving_filter(
    x: Arr, gain: Callable[[Arr, Callable[[Control], Arr]], Arr], loop: bool = False, win: int = 960
) -> Arr:
    """Time-varying filter by weighted overlap-add.

    `gain(f, at)` returns the magnitude for each (frame, bin); `at(control)` samples a scalar or a
    per-sample automation curve at the frame centres, as a column that broadcasts against `f`.
    """
    stereo = np.atleast_2d(x)
    n = stereo.shape[-1]
    hop = win // 4
    total = n if loop else (n // hop + 5) * hop
    padded = np.zeros((stereo.shape[0], total + win))
    offset = 0 if loop else win // 2
    padded[:, offset : offset + n] = stereo
    if loop:
        padded[:, total:] = stereo[:, np.arange(win) % n]
    starts = np.arange(0, total, hop)
    window = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win))
    centres = (starts + win // 2 - offset) % n if loop else np.clip(starts + win // 2 - offset, 0, n - 1)

    def at(control: Control) -> Arr:
        if isinstance(control, np.ndarray):
            return np.asarray(control[np.minimum(centres, len(control) - 1)], dtype=np.float64)[:, None]
        return np.full((len(starts), 1), float(control))

    freqs = np.maximum(fft.rfftfreq(win, 1 / SR), 10.0)[None, :]
    response = gain(freqs, at)
    out = np.zeros_like(padded)
    index = starts[:, None] + np.arange(win)[None, :]
    for ch in range(padded.shape[0]):
        frames = fft.irfft(fft.rfft(padded[ch][index] * window, axis=-1) * response, win, axis=-1) * window
        for phase in range(4):
            # Every fourth frame is disjoint from the others, so plain slices can be accumulated.
            part = frames[phase::4]
            begin = phase * hop
            out[ch, begin : begin + part.size] += part.reshape(-1)[: out.shape[1] - begin]
    out *= 0.5
    if loop:
        out[:, :win] += out[:, total:]
        result = out[:, :n]
    else:
        result = out[:, offset : offset + n]
    return result if x.ndim == 2 else result[0]


def sweep_band(x: Arr, centre: Control, octaves: Control, loop: bool = False, win: int = 960) -> Arr:
    """Gaussian band-pass with a moving centre and width."""
    return moving_filter(
        x, lambda f, at: np.exp(-0.5 * (np.log2(f / at(centre)) / (at(octaves) * 0.5)) ** 2), loop, win
    )


def sweep_low(x: Arr, cutoff: Control, order: float = 2.0, loop: bool = False, win: int = 960) -> Arr:
    return moving_filter(x, lambda f, at: 1 / np.sqrt(1 + (f / at(cutoff)) ** (2 * order)), loop, win)


def formants(x: Arr, bands: Sequence[tuple[Control, float, float]], loop: bool = False) -> Arr:
    """Vocal-tract filter: (centre Hz, bandwidth Hz, gain) resonances over a gentle low-pass floor."""

    def gain(f: Arr, at: Callable[[Control], Arr]) -> Arr:
        total = 0.03 / np.sqrt(1 + (f / 1500.0) ** 2) * np.ones_like(at(1.0))
        for centre, bandwidth, level in bands:
            total = total + level / np.sqrt(1 + ((f - at(centre)) / (bandwidth * 0.5)) ** 2)
        return total

    return moving_filter(x, gain, loop)


def phase_of(freq: Control, n: int) -> Arr:
    """Running phase (radians) of an oscillator with a constant or automated frequency."""
    if isinstance(freq, np.ndarray):
        return np.asarray(2 * np.pi * np.cumsum(freq[:n]) / SR, dtype=np.float64)
    return 2 * np.pi * freq * np.arange(n, dtype=np.float64) / SR


def saw(freq: Arr, phase: float = 0.0) -> Arr:
    """Band-limited (PolyBLEP) sawtooth following a per-sample frequency curve."""
    dt = np.clip(freq / SR, 1e-6, 0.45)
    p = (np.cumsum(dt) + phase) % 1.0
    y = 2.0 * p - 1.0
    rising = p < dt
    falling = p > 1.0 - dt
    a = p[rising] / dt[rising]
    y[rising] -= a + a - a * a - 1.0
    b = (p[falling] - 1.0) / dt[falling]
    y[falling] -= b * b + b + b + 1.0
    return y


def saturate(x: Arr, drive: float, bias: float = 0.0, loop: bool = False) -> Arr:
    """Soft clipping at 4x oversampling; `bias` adds even harmonics. Output peak stays below 1."""
    pad = 64
    edges = [(0, 0)] * (x.ndim - 1) + [(pad, pad)]
    padded = np.pad(x, edges, mode="wrap") if loop else np.pad(x, edges)
    up = signal.resample_poly(padded, 4, 1, axis=-1)
    shaped = np.tanh(drive * up + bias) - np.tanh(bias)
    down = signal.resample_poly(shaped, 1, 4, axis=-1)[..., pad : pad + x.shape[-1]]
    return np.asarray(down, dtype=np.float64)


def unit(x: Arr) -> Arr:
    """Peak normalisation, used to balance layers independently of how they were produced."""
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return x / peak if peak > 1e-9 else x


def modal(
    freqs: Arr, t60s: Arr, amps: Arr, seconds: float, contact_ms: float = 0.3, phases: Arr | None = None
) -> Arr:
    """Struck solid: a bank of damped resonances excited by a contact pulse.

    A longer contact (softer striker) removes the high modes, as with a real mallet.
    """
    t = time_axis(seconds)
    keep = (freqs > 20.0) & (freqs < SR * 0.45)
    f, d, a = freqs[keep], t60s[keep], amps[keep]
    ph = np.zeros_like(f) if phases is None else phases[keep]
    out = np.zeros_like(t)
    for fi, di, ai, pi in zip(f, d, a, ph, strict=True):
        m = min(len(t), samples(di * 1.1))
        out[:m] += ai * np.sin(2 * np.pi * fi * t[:m] + pi) * np.exp(-LN_1000 * t[:m] / di)
    pulse_len = max(2, int(contact_ms * SR / 1000))
    pulse = np.sin(np.pi * (np.arange(pulse_len) + 0.5) / pulse_len)
    out = np.asarray(signal.fftconvolve(out, pulse / pulse.sum()), dtype=np.float64)[: len(t)]
    return fade_end(out, 0.003)


def thump(start: float, end: float, drop: float, t60: float, seconds: float) -> Arr:
    """Body of an impact: a sine whose pitch falls exponentially from `start` to `end`."""
    t = time_axis(seconds)
    freq = end + (start - end) * np.exp(-t / drop)
    return np.sin(phase_of(freq, len(t))) * attack_decay(seconds, 0.0008, t60)


def blast(positive_ms: float, seconds: float) -> Arr:
    """Friedlander waveform: overpressure jump, exponential decay and suction phase."""
    t = time_axis(seconds) / (positive_ms / 1000)
    return (1 - t) * np.exp(-t) * np.minimum(1.0, np.arange(len(t)) / 3.0)


def resonator(x: Arr, delay_s: float, feedback: float, damping: float, loop: bool = False) -> Arr:
    """Feedback comb with a damped loop: tubes, barrels, exhausts and metallic colouring."""

    def response(f: Arr) -> npt.NDArray[np.complex128]:
        loss = feedback / np.sqrt(1 + (f / damping) ** 2)
        return np.asarray(1 / (1 - loss * np.exp(-2j * np.pi * f * delay_s)), dtype=np.complex128)

    if loop:
        return spectral(x, response, True)
    tail = np.zeros((*x.shape[:-1], x.shape[-1] + SR))
    tail[..., : x.shape[-1]] = x
    return spectral(tail, response)[..., : x.shape[-1]]


def slow_random(rng: np.random.Generator, n: int, max_hz: float, min_hz: float = 0.0) -> Arr:
    """Smooth periodic random curve in 0..1 (random Fourier series), usable as a seamless LFO."""
    top = max(2, int(max_hz * n / SR))
    low = min(max(1, int(min_hz * n / SR)), top)
    k = np.arange(low, top + 1)
    spec = np.zeros(n // 2 + 1, dtype=np.complex128)
    spec[k] = (rng.standard_normal(len(k)) + 1j * rng.standard_normal(len(k))) / np.sqrt(1 + (k / low) ** 1.2)
    y: Arr = fft.irfft(spec, n)
    return 0.5 + 0.5 * np.tanh(y / (np.std(y) * 1.6 + 1e-12))


def widen(x: Arr, depth: float = 1.0) -> Arr:
    """Chorus: turns a mono tone into stereo with two slowly drifting micro-delays."""
    base = np.arange(len(x), dtype=np.float64)
    drift = 17.0 * depth * np.sin(2 * np.pi * 0.9 * base / SR)
    left = np.interp(base - 14 - 17 * depth - drift, base, x, left=0.0)
    right = np.interp(base - 31 - 17 * depth + drift, base, x, left=0.0)
    return np.stack([0.75 * x + 0.45 * left, 0.75 * x + 0.45 * right])
