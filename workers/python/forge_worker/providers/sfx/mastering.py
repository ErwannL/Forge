"""Final stage: clean-up, loudness matching, true-peak limiting, trimming and WAV export."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import ndimage, signal

from .dsp import SR, Arr, fade_end, highpass, samples, spectral

#: Limiter ceiling; leaves a margin under the advertised -1 dBTP.
CEILING_DB = -1.3
#: The limiter may shave transients by this much at most before the level is reduced instead.
MAX_REDUCTION_DB = 7.0


def db(x: float) -> float:
    return 20 * float(np.log10(max(x, 1e-9)))


def _k_weight(f: Arr) -> Arr:
    """Magnitude of the ITU-R BS.1770 K-weighting curve (48 kHz coefficients)."""
    z = np.exp(-2j * np.pi * f / SR)
    shelf = (1.53512485958697 - 2.69169618940638 * z + 1.19839281085285 * z**2) / (
        1 - 1.69065929318241 * z + 0.73248077421585 * z**2
    )
    high = (1 - 2 * z + z**2) / (1 - 1.99004745483398 * z + 0.99007225036621 * z**2)
    return np.asarray(np.abs(shelf * high), dtype=np.float64)


def loudness(x: Arr, loop: bool) -> float:
    """K-weighted level in LUFS: whole-file for loops, loudest 100 ms for one-shots.

    Standard 400 ms gating does not describe a 60 ms click, hence the shorter window.
    """
    weighted = spectral(x, _k_weight, loop)
    power = np.sum(weighted**2, axis=0)
    if loop:
        return -0.691 + 10 * float(np.log10(np.mean(power) + 1e-12))
    win = samples(0.1)
    if len(power) < win:
        power = np.pad(power, (0, win - len(power)))
    total = np.concatenate([[0.0], np.cumsum(power)])
    return -0.691 + 10 * float(np.log10(np.max(total[win:] - total[:-win]) / win + 1e-12))


def _oversampled_peaks(x: Arr) -> Arr:
    up = signal.resample_poly(np.pad(x, ((0, 0), (32, 32)), mode="wrap"), 4, 1, axis=1)[
        :, 128 : 128 + 4 * x.shape[1]
    ]
    return np.asarray(np.max(np.abs(up), axis=0).reshape(-1, 4).max(axis=1), dtype=np.float64)


def true_peak_db(x: Arr) -> float:
    return db(float(np.max(_oversampled_peaks(x))))


def _limit(x: Arr, ceiling: float, loop: bool) -> Arr:
    """Look-ahead true-peak limiter with a smooth 5 ms gain curve."""
    half = samples(0.005)
    mode: Literal["wrap", "nearest"] = "wrap" if loop else "nearest"
    needed = np.minimum(1.0, ceiling / np.maximum(_oversampled_peaks(x), 1e-9))
    held = ndimage.minimum_filter1d(needed, 2 * half + 1, mode=mode)
    window = np.hanning(2 * half + 3)[1:-1]
    gain = ndimage.convolve1d(held, window / window.sum(), mode=mode)
    return x * gain


def clean(x: Arr, loop: bool, width: float, brightness: float) -> Arr:
    """Removes DC and infrasound, keeps bass mono, applies width and brightness."""
    if loop:
        x = spectral(x, lambda f: np.where(f < 2, 0.0, 1 / np.sqrt(1 + (22 / f) ** 6)), True)
    else:
        x = highpass(x, 22.0, 3)
    mid, side = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2
    side = spectral(side, lambda f: 1 / np.sqrt(1 + (130 / f) ** 4), loop) * width
    x = np.stack([mid + side, mid - side])
    if brightness:
        x = spectral(x, lambda f: 10 ** (brightness * np.tanh(np.log2(f / 1200) / 2) / 20), loop)
    return x


def trim(x: Arr, floor_db: float = -58.0) -> Arr:
    """Cuts leading silence and the inaudible end of the tail."""
    level = np.max(np.abs(x), axis=0)
    peak = float(level.max())
    if peak <= 0:
        return x
    start = max(0, int(np.argmax(level > peak * 0.004)) - 16)
    smooth = ndimage.maximum_filter1d(level, samples(0.01))
    above = np.nonzero(smooth > peak * 10 ** (floor_db / 20))[0]
    return x[:, start : int(above[-1]) + 1]


def finish_ends(x: Arr, tail: float) -> Arr:
    """Starts and ends exactly on zero, without clicks."""
    x = x.copy()
    rise = 12
    x[:, :rise] *= np.arange(rise) / rise
    return fade_end(x, min(tail, 0.4 * x.shape[1] / SR))


def to_level(x: Arr, target: float, loop: bool) -> Arr:
    """Brings the sound to `target` LUFS as far as the limiter allows."""
    ceiling = 10 ** (CEILING_DB / 20)
    gain_db = target - loudness(x, loop)
    headroom = CEILING_DB - true_peak_db(x)
    y = _limit(x * 10 ** (min(gain_db, headroom + MAX_REDUCTION_DB) / 20), ceiling, loop)
    over = true_peak_db(y) - CEILING_DB
    return y * 10 ** (-over / 20) if over > 0 else y


def match_loudness(takes: list[Arr], loop: bool) -> list[Arr]:
    """Lowers the louder takes so that a set of variations plays back at one level."""
    levels = [loudness(x, loop) for x in takes]
    reference = max(min(levels), max(levels) - 6.0)
    return [x * 10 ** (min(0.0, reference - level) / 20) for x, level in zip(takes, levels, strict=True)]


def write_wav(path: Path, x: Arr, loop: bool) -> None:
    """24-bit PCM WAV; loops carry a `smpl` chunk so that engines detect the loop points."""
    ints = np.round(np.clip(x.T, -1.0, 1.0) * 8388607).astype("<i4")
    data = ints.reshape(-1, 1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    chunks = [
        (b"fmt ", struct.pack("<HHIIHH", 1, 2, SR, SR * 6, 6, 24)),
        (b"data", data),
    ]
    if loop:
        header = struct.pack("<9I", 0, 0, 1_000_000_000 // SR, 60, 0, 0, 0, 1, 0)
        chunks.append((b"smpl", header + struct.pack("<6I", 0, 0, 0, x.shape[1] - 1, 0, 0)))
    body = b"WAVE" + b"".join(k + struct.pack("<I", len(v)) + v for k, v in chunks)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
