"""Audio processing blocks: filters, space, dynamics, BS.1770 loudness and a true-peak limiter."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy import ndimage, signal

SR = 48_000
#: (2, frames) samples.
Stereo = npt.NDArray[np.float64]
Sos = npt.NDArray[np.float64]


def _biquad(b: tuple[float, float, float], a: tuple[float, float, float]) -> Sos:
    return np.array([[b[0] / a[0], b[1] / a[0], b[2] / a[0], 1.0, a[1] / a[0], a[2] / a[0]]])


def peaking(frequency: float, gain_db: float, q: float) -> Sos:
    amp = 10 ** (gain_db / 40)
    w = 2 * np.pi * frequency / SR
    alpha, cos = np.sin(w) / (2 * q), np.cos(w)
    return _biquad((1 + alpha * amp, -2 * cos, 1 - alpha * amp), (1 + alpha / amp, -2 * cos, 1 - alpha / amp))


def shelf(frequency: float, gain_db: float, *, high: bool) -> Sos:
    amp = 10 ** (gain_db / 40)
    w = 2 * np.pi * frequency / SR
    sign = 1.0 if high else -1.0
    cos, root = np.cos(w), 2 * np.sqrt(amp) * np.sin(w) / 2 * np.sqrt(2)
    return _biquad(
        (
            amp * ((amp + 1) + sign * (amp - 1) * cos + root),
            -sign * 2 * amp * ((amp - 1) + sign * (amp + 1) * cos),
            amp * ((amp + 1) + sign * (amp - 1) * cos - root),
        ),
        (
            (amp + 1) - sign * (amp - 1) * cos + root,
            sign * 2 * ((amp - 1) - sign * (amp + 1) * cos),
            (amp + 1) - sign * (amp - 1) * cos - root,
        ),
    )


def cut(frequency: float, kind: Literal["highpass", "lowpass"], order: int = 2) -> Sos:
    """Butterworth `highpass` or `lowpass`."""
    sos: Sos = signal.butter(order, frequency, kind, fs=SR, output="sos")
    return sos


def apply_filters(audio: Stereo, filters: Iterable[Sos], *, loop: bool) -> Stereo:
    """Runs a filter chain; loops are pre-rolled so that the filter state matches at the seam."""
    chain = list(filters)
    if not chain:
        return audio
    sos = np.vstack(chain)
    if not loop:
        return np.asarray(signal.sosfilt(sos, audio, axis=1))
    preroll = min(audio.shape[1], SR)
    extended = np.concatenate([audio[:, -preroll:], audio], axis=1)
    return np.asarray(signal.sosfilt(sos, extended, axis=1))[:, preroll:]


def fold(audio: Stereo, frames: int) -> Stereo:
    """Wraps everything after `frames` back to the start, which makes a loop seamless."""
    out = audio[:, :frames].copy()
    position = frames
    while position < audio.shape[1]:
        part = audio[:, position : position + frames]
        out[:, : part.shape[1]] += part
        position += frames
    return out


def room(rng: np.random.Generator, decay: float, predelay_ms: float, damping: float) -> Stereo:
    """Synthetic stereo impulse response: early reflections, then noise whose highs die first."""
    length = int(SR * (decay * 1.15 + 0.05))
    t = np.arange(length) / SR
    noise = rng.standard_normal((2, length))
    bands = (
        (signal.butter(2, 350, "lowpass", fs=SR, output="sos"), 1.0, 0.85),
        (signal.butter(2, [350, 3500], "bandpass", fs=SR, output="sos"), 1.0, 1.0),
        (signal.butter(2, 3500, "highpass", fs=SR, output="sos"), 1 - 0.65 * damping, 0.62 - 0.35 * damping),
    )
    tail = np.zeros((2, length))
    for sos, rate, gain in bands:
        tail += gain * signal.sosfilt(sos, noise, axis=1) * np.exp(-6.91 * t / (decay * rate))
    # The diffuse field builds up over the first tens of milliseconds.
    tail *= 1 - np.exp(-t / 0.018)
    tail /= np.sqrt(np.sum(tail**2) / 2)
    early = np.zeros((2, length))
    for channel in range(2):
        for i in range(9):
            at = int(SR * (0.004 + 0.0075 * i + 0.004 * float(rng.random())))
            if at < length:
                early[channel, at] += (0.75**i) * float(rng.choice([-1, 1]))
    early = signal.sosfilt(cut(6000, "lowpass", 1), early, axis=1)
    early /= np.sqrt(np.sum(early**2) / 2)
    response = 0.88 * tail + 0.35 * early
    predelay = int(predelay_ms * SR / 1000)
    response = np.concatenate([np.zeros((2, predelay)), response], axis=1)
    return np.asarray(signal.sosfilt(cut(170, "highpass"), response, axis=1))


def convolve(audio: Stereo, response: Stereo, frames: int, *, loop: bool) -> Stereo:
    wet = np.stack(
        [signal.oaconvolve(audio[c].astype(np.float32), response[c].astype(np.float32)) for c in range(2)]
    )
    return fold(wet, frames) if loop else wet[:, :frames]


def ping_pong(audio: Stereo, seconds: float, *, loop: bool, feedback: float = 0.42, taps: int = 5) -> Stereo:
    """Tempo-synced echoes alternating between the sides, darker at each repeat."""
    step = int(seconds * SR)
    mono = audio.mean(axis=0, keepdims=True)
    current = apply_filters(mono, [cut(350, "highpass"), cut(4200, "lowpass")], loop=loop)
    out = np.zeros_like(audio)
    frames = audio.shape[1]
    for tap in range(1, taps + 1):
        shift = step * tap
        level = feedback ** (tap - 1)
        if loop:
            echo = np.roll(current, shift, axis=1)[0]
        elif shift < frames:
            echo = np.concatenate([np.zeros(shift), current[0, : frames - shift]])
        else:
            break
        near = tap % 2
        out[near] += level * echo
        out[1 - near] += 0.25 * level * echo
    return out


def duck_curve(times: Iterable[float], frames: int, depth: float, release: float, *, loop: bool) -> Stereo:
    """Side-chain gain: drops at each kick and recovers smoothly."""
    length = int(release * SR)
    ramp = np.linspace(0, 1, length)
    dip = 1 - depth * (1 - ramp**1.4) * np.clip(np.arange(length) / (0.004 * SR), 0, 1)
    dip[-1] = 1.0
    gain = np.ones(frames)
    for time in times:
        start = int(time * SR)
        index = np.arange(start, start + length)
        index = index % frames if loop else index[index < frames]
        gain[index] = np.minimum(gain[index], dip[: len(index)])
    return np.asarray(gain[np.newaxis, :])


def widen(audio: Stereo, width: float) -> Stereo:
    mid, side = (audio[0] + audio[1]) / 2, (audio[0] - audio[1]) / 2 * width
    return np.stack([mid + side, mid - side])


def pan_stereo(audio: Stereo, position: float) -> Stereo:
    """Balance that keeps part of the far channel, so that wide samples stay wide."""
    if position == 0:
        return audio
    angle = (position + 1) * np.pi / 4
    left, right = np.cos(angle) * np.sqrt(2), np.sin(angle) * np.sqrt(2)
    cross = 0.5 * abs(position)
    a = audio[0] * (1 - cross) + audio[1] * cross
    b = audio[1] * (1 - cross) + audio[0] * cross
    return np.stack([a * left, b * right])


def modulated_delay(audio: Stereo, delay: npt.NDArray[np.float64], *, loop: bool) -> Stereo:
    """Reads the signal `delay` samples late (time varying): vibrato, chorus or tape wow."""
    frames = audio.shape[1]
    position = np.arange(frames) - delay
    base = np.floor(position).astype(np.int64)
    fraction = position - base
    if loop:
        return np.asarray(audio[:, base % frames] * (1 - fraction) + audio[:, (base + 1) % frames] * fraction)
    low, high = np.clip(base, 0, frames - 1), np.clip(base + 1, 0, frames - 1)
    return np.asarray(audio[:, low] * (1 - fraction) + audio[:, high] * fraction)


def chorus(audio: Stereo, depth: float, *, loop: bool) -> Stereo:
    frames = audio.shape[1]
    cycles = max(1, round(0.6 * frames / SR))
    phase = 2 * np.pi * cycles * np.arange(frames) / frames
    out = audio.copy()
    for channel, offset in ((0, 0.0), (1, np.pi / 2)):
        delay = SR * (0.012 + 0.0022 * np.sin(phase + offset))
        out[channel] += depth * modulated_delay(audio[channel : channel + 1], delay, loop=loop)[0]
    return out / (1 + 0.5 * depth)


def saturate(audio: Stereo, amount: float) -> Stereo:
    """Gentle tape-like curve, level-matched for small signals."""
    if amount <= 0:
        return audio
    drive = 1 + 3 * amount
    bias = 0.06 * amount
    return np.asarray((np.tanh(audio * drive + bias) - np.tanh(bias)) / drive)


# --- Loudness ---------------------------------------------------------------------------------------------

_K_SHELF = np.array([[1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241,
                      0.73248077421585]])  # fmt: skip
_K_HIGHPASS = np.array([[1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621]])


def _block_power(audio: Stereo) -> npt.NDArray[np.float64]:
    weighted = signal.sosfilt(np.vstack([_K_SHELF, _K_HIGHPASS]), audio, axis=1)
    energy = np.concatenate([[0.0], np.cumsum(np.sum(weighted**2, axis=0))])
    window, hop = int(0.4 * SR), int(0.1 * SR)
    if audio.shape[1] < window:
        return np.array([energy[-1] / max(1, audio.shape[1])])
    starts = np.arange(0, audio.shape[1] - window + 1, hop)
    return np.asarray((energy[starts + window] - energy[starts]) / window)


def integrated_loudness(audio: Stereo) -> float:
    """Gated programme loudness in LUFS (ITU-R BS.1770-4); -inf-like -120 for silence."""
    power = _block_power(audio)
    loud = power[power > 10 ** ((-70 + 0.691) / 10)]
    if loud.size == 0:
        return -120.0
    gated = loud[loud > loud.mean() / 10]
    return float(-0.691 + 10 * np.log10(gated.mean()))


def true_peak_envelope(audio: Stereo) -> npt.NDArray[np.float64]:
    """Largest 4x-oversampled magnitude around each sample, over both channels."""
    peak = np.zeros(audio.shape[1])
    for channel in audio:
        up = np.abs(signal.resample_poly(channel, 4, 1)).reshape(-1, 4).max(axis=1)
        peak = np.maximum(peak, up)
    return np.asarray(np.maximum(peak, np.abs(audio).max(axis=0)))


def true_peak_db(audio: Stereo) -> float:
    return float(20 * np.log10(max(1e-9, true_peak_envelope(audio).max())))


# --- Dynamics ---------------------------------------------------------------------------------------------


def _smooth_control(
    values: npt.NDArray[np.float64], attack: float, release: float
) -> npt.NDArray[np.float64]:
    out = np.empty_like(values)
    state = float(values[0]) if values.size else 0.0
    for i, value in enumerate(values.tolist()):
        state += (attack if value < state else release) * (value - state)
        out[i] = state
    return out


def compress(audio: Stereo, *, threshold: float, ratio: float, attack_ms: float, release_ms: float) -> Stereo:
    """Bus compressor (soft knee, RMS, side-chain high-pass so that the bass does not pump the mix)."""
    block = 48
    frames = audio.shape[1]
    detector = signal.sosfilt(cut(110, "highpass"), audio, axis=1)
    padded = np.zeros(int(np.ceil(frames / block)) * block)
    padded[:frames] = np.mean(detector**2, axis=0)
    level = 10 * np.log10(np.maximum(padded.reshape(-1, block).mean(axis=1), 1e-12))
    knee = 6.0
    over = np.clip(level - threshold + knee / 2, 0, None)
    reduction = np.where(over < knee, over**2 / (2 * knee), over - knee / 2) * (1 / ratio - 1)
    smooth = _smooth_control(
        reduction,
        1 - np.exp(-block / (attack_ms * SR / 1000)),
        1 - np.exp(-block / (release_ms * SR / 1000)),
    )
    centres = np.arange(len(smooth)) * block + block / 2
    gain = np.interp(np.arange(frames), centres, smooth)
    return np.asarray(audio * 10 ** (gain / 20))


class Limiter:
    """Look-ahead true-peak limiter; the oversampled peaks are measured once and reused for any gain."""

    BLOCK = 16
    LOOKAHEAD = 192

    def __init__(self, audio: Stereo) -> None:
        self._audio = audio
        self._peaks = true_peak_envelope(audio)

    def render(self, gain: float, ceiling: float) -> Stereo:
        frames = self._audio.shape[1]
        need = np.minimum(1.0, ceiling / np.maximum(self._peaks * gain, 1e-9))
        size = int(np.ceil(frames / self.BLOCK))
        padded = np.ones(size * self.BLOCK)
        padded[:frames] = need
        blocks = padded.reshape(-1, self.BLOCK).min(axis=1)
        # Instant attack (the look-ahead smooths it), then a two-stage release.
        release = 1 - np.exp(-self.BLOCK / (0.09 * SR))
        held = np.repeat(_smooth_control(blocks, 1.0, float(release)), self.BLOCK)[:frames]
        held = np.minimum(held, need)
        window = self.LOOKAHEAD
        floor = ndimage.minimum_filter1d(held, 2 * window + 1, mode="nearest")
        smooth = ndimage.uniform_filter1d(floor, window, mode="nearest")
        smooth = ndimage.uniform_filter1d(smooth, window, mode="nearest")
        return np.asarray(self._audio * gain * smooth)


def with_rolls(
    audio: Stereo, process: Callable[[Stereo], Stereo], *, loop: bool, seconds: float = 3.0
) -> Stereo:
    """Runs a level-dependent process on a loop as if it had already been playing."""
    if not loop:
        return process(audio)
    pre, post = min(audio.shape[1], int(seconds * SR)), min(audio.shape[1], SR // 2)
    extended = np.concatenate([audio[:, -pre:], audio, audio[:, :post]], axis=1)
    return process(extended)[:, pre : pre + audio.shape[1]]


def dither16(rng: np.random.Generator, audio: npt.NDArray[np.float64 | np.float32]) -> npt.NDArray[np.int16]:
    """Triangular dither, then 16-bit samples interleaved as (frames, 2)."""
    noise = rng.random(audio.shape) - rng.random(audio.shape)
    return np.asarray(np.clip(np.round(audio * 32767 + noise), -32768, 32767).astype(np.int16).T)
