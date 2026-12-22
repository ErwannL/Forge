"""Audio finishing for the generated tracks: loudness, silence trimming, WAV output."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import lfilter, resample_poly

Samples = NDArray[np.float64]


def _k_weighting(rate: int) -> list[tuple[list[float], list[float]]]:
    """ITU-R BS.1770-4 pre-filter: a high shelf then a high-pass, derived for any sample rate."""
    k = np.tan(np.pi * 1681.974450955533 / rate)
    q = 0.7071752369554196
    vh = 10 ** (3.999843853973347 / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = (
        [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
        [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0],
    )
    k = np.tan(np.pi * 38.13547087602444 / rate)
    q = 0.5003270373238773
    a0 = 1 + k / q + k * k
    high_pass = ([1.0, -2.0, 1.0], [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    return [shelf, high_pass]


def loudness_lufs(audio: Samples, rate: int) -> float:
    """Gated integrated loudness of (samples, channels) audio, -inf for silence."""
    weighted = audio
    for b, a in _k_weighting(rate):
        weighted = lfilter(b, a, weighted, axis=0)
    size, hop = int(0.4 * rate), int(0.1 * rate)
    if len(weighted) < size:
        weighted = np.pad(weighted, ((0, size - len(weighted)), (0, 0)))
    energy = np.vstack([np.zeros((1, weighted.shape[1])), np.cumsum(weighted**2, axis=0)])
    starts = np.arange(0, len(weighted) - size + 1, hop)
    power = ((energy[starts + size] - energy[starts]) / size).sum(axis=1)
    levels = -0.691 + 10 * np.log10(np.maximum(power, 1e-12))
    kept = power[levels > -70]
    if len(kept) == 0:
        return float("-inf")
    relative_gate = -0.691 + 10 * np.log10(kept.mean()) - 10
    kept = power[levels > max(-70.0, relative_gate)]
    return float(-0.691 + 10 * np.log10(kept.mean()))


def true_peak(audio: Samples) -> float:
    """Peak of the 4x oversampled signal, in linear amplitude."""
    return float(np.abs(resample_poly(audio, 4, 1, axis=0)).max(initial=0.0))


def normalize(audio: Samples, rate: int, *, lufs: float, ceiling_db: float = -1.0) -> Samples:
    """Applies one constant gain: reaches the loudness target unless the peak ceiling is hit first."""
    level, peak = loudness_lufs(audio, rate), true_peak(audio)
    if peak <= 0 or not np.isfinite(level):
        return audio
    gain = min(10 ** ((lufs - level) / 20), 10 ** (ceiling_db / 20) / peak)
    return audio * gain


def trim_silence(audio: Samples, rate: int, *, threshold_db: float = -45.0, keep_ms: int = 40) -> Samples:
    """Removes the quiet edges of a mono clip, keeping a short margin so that no consonant is cut."""
    loud = np.flatnonzero(np.abs(audio) > np.abs(audio).max(initial=0.0) * 10 ** (threshold_db / 20))
    if len(loud) == 0:
        return audio[:0]
    margin = rate * keep_ms // 1000
    return audio[max(0, loud[0] - margin) : loud[-1] + 1 + margin]


def fade_edges(audio: Samples, rate: int, *, ms: int = 8) -> Samples:
    """Short raised-cosine fades that prevent clicks where clips meet silence."""
    size = min(rate * ms // 1000, len(audio) // 2)
    if size == 0:
        return audio
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(size) + 0.5) / size)
    faded = audio.copy()
    faded[:size] *= ramp
    faded[-size:] *= ramp[::-1]
    return faded


def write_wav(path: Path, audio: NDArray[Any], rate: int) -> None:
    """Writes (samples,) or (samples, channels) floats as 16-bit PCM."""
    frames = audio.reshape(len(audio), -1)
    pcm = np.round(np.clip(frames, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(pcm.shape[1])
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm.tobytes())
