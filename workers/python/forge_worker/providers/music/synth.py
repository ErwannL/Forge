"""Built-in instruments for styles where General MIDI samples sound cheesy: chip, analog and pad voices."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import numpy.typing as npt

from .dsp import SR, Stereo
from .score import FloatArray, Song, Track

_TABLE = 2048
_LEVELS = 12
Tables = npt.NDArray[np.float64]


def frequency(pitch: float) -> float:
    return float(440.0 * 2 ** ((pitch - 69) / 12))


@lru_cache(maxsize=256)
def _tables(wave: str, pitch: int, resonance: float) -> Tables:
    """One cycle of `wave` at `_LEVELS` low-pass cutoffs, band-limited; rows go dark to open."""
    f0 = frequency(pitch)
    count = min(_TABLE // 2 - 1, max(1, int(20_000 / f0)))
    n = np.arange(1, count + 1)
    if wave == "saw":
        amplitude = 1.0 / n
    elif wave == "square":
        amplitude = np.where(n % 2 == 1, 1.0 / n, 0.0)
    else:  # Pulse waves: "pulse12", "pulse25".
        duty = {"pulse12": 0.125, "pulse25": 0.25}[wave]
        amplitude = np.sin(np.pi * n * duty) / n * 1.4
    cutoffs = np.geomspace(max(120.0, f0 * 0.8), 18_000, _LEVELS)
    rows = np.zeros((_LEVELS, _TABLE + 1))
    for i, cutoff in enumerate(cutoffs):
        ratio = n * f0 / cutoff
        # Magnitude of a resonant 4-pole low-pass.
        response = (
            1 / np.sqrt((1 - ratio**2) ** 2 + (ratio * (1.35 - resonance)) ** 2) / np.sqrt(1 + ratio**4)
        )
        spectrum = np.zeros(_TABLE // 2 + 1, dtype=np.complex128)
        spectrum[1 : count + 1] = -1j * amplitude * response
        rows[i, :_TABLE] = np.fft.irfft(spectrum) * _TABLE / 2
        rows[i, _TABLE] = rows[i, 0]
    return rows


def _oscillate(tables: Tables, phase: FloatArray, brightness: FloatArray) -> FloatArray:
    """Reads the wavetable at `phase` (cycles), cross-fading the cutoff rows by `brightness` in [0, 1]."""
    position = (phase % 1.0) * _TABLE
    index = position.astype(np.int64)
    fraction = position - index
    level = np.clip(brightness, 0, 1) * (_LEVELS - 1)
    row = np.minimum(level.astype(np.int64), _LEVELS - 2)
    blend = level - row
    low = tables[row, index] * (1 - fraction) + tables[row, index + 1] * fraction
    high = tables[row + 1, index] * (1 - fraction) + tables[row + 1, index + 1] * fraction
    return np.asarray(low * (1 - blend) + high * blend)


def _adsr(length: int, gate: int, attack: float, decay: float, sustain: float, release: float) -> FloatArray:
    """Exponential decay and release; `gate` is the note length in samples."""
    t = np.arange(length) / SR
    body = np.minimum(1.0, t / max(attack, 1e-4)) * (
        sustain + (1 - sustain) * np.exp(-np.maximum(0, t - attack) / decay)
    )
    held = body[min(gate, length - 1)]
    after = t[gate:] - gate / SR
    body[gate:] = held * np.exp(-after / (release / 3))
    fade = min(length, 96)
    body[-fade:] *= np.linspace(1, 0, fade)
    return np.asarray(body)


@dataclass(frozen=True)
class Voice:
    """Subtractive voice. Envelopes in seconds; brightness values are positions in the cutoff table."""

    wave: str
    detune: tuple[float, ...] = (0.0,)
    spread: float = 0.0
    attack: float = 0.004
    decay: float = 0.3
    sustain: float = 0.7
    release: float = 0.12
    bright: float = 1.0
    sweep: float = 0.0
    sweep_time: float = 0.2
    resonance: float = 0.2
    vibrato: float = 0.0
    sub: float = 0.0
    drift: float = 0.0


VOICES: dict[str, Voice] = {
    "pulse12": Voice("pulse12", decay=0.35, sustain=0.45, release=0.04, vibrato=0.1),
    "pulse25": Voice("pulse25", decay=0.5, sustain=0.6, release=0.04, vibrato=0.16),
    "pulse50": Voice("square", decay=0.5, sustain=0.55, release=0.04, vibrato=0.14),
    "chiparp": Voice("pulse25", decay=0.12, sustain=0.6, release=0.015),
    "sawbass": Voice("saw", (-6, 6), 0.15, 0.003, 0.25, 0.65, 0.06, 0.3, 0.42, 0.11, 0.75, sub=0.55),
    "reese": Voice("saw", (-19, -7, 8, 18), 0.35, 0.008, 0.6, 0.85, 0.07, 0.36, 0.16, 0.5, 0.45, sub=0.8,
                   drift=0.13),
    "supersaw": Voice("saw", (-17, -11, -5, 0, 6, 11, 17), 0.9, 0.09, 0.8, 0.85, 0.45, 0.58, 0.16, 0.7, 0.15,
                      drift=0.05),
    "polybrass": Voice("saw", (-8, 0, 7), 0.6, 0.02, 0.4, 0.7, 0.2, 0.45, 0.3, 0.3, 0.3),
    "pluck": Voice("saw", (-5, 5), 0.5, 0.002, 0.16, 0.12, 0.18, 0.28, 0.5, 0.09, 0.5),
    "lead": Voice("saw", (-7, 0, 7), 0.4, 0.012, 0.6, 0.75, 0.16, 0.6, 0.2, 0.25, 0.3, vibrato=0.2, sub=0.12),
    "softlead": Voice("square", (-4, 5), 0.4, 0.015, 0.6, 0.75, 0.18, 0.46, 0.2, 0.3, 0.25, vibrato=0.2),
}  # fmt: skip


def _play_voice(voice: Voice, pitch: int, seconds: float, velocity: float) -> Stereo:
    gate = max(1, int(seconds * SR))
    length = gate + int(voice.release * 1.6 * SR)
    t = np.arange(length) / SR
    tables = _tables(voice.wave, pitch, voice.resonance)
    f0 = frequency(pitch)
    amplitude = _adsr(length, gate, voice.attack, voice.decay, voice.sustain, voice.release)
    bright = voice.bright + voice.sweep * np.exp(-t / voice.sweep_time) + 0.12 * (velocity - 0.7)
    if voice.drift:
        bright = bright + voice.drift * np.sin(2 * np.pi * 0.55 * t + pitch)
    bend = np.zeros(length)
    if voice.vibrato:
        onset = np.clip((t - 0.22) / 0.25, 0, 1)
        bend = voice.vibrato / 12 * onset * np.sin(2 * np.pi * 5.4 * t)
    cycles = f0 * (t + np.cumsum(bend) * np.log(2) / SR)
    out = np.zeros((2, length))
    count = len(voice.detune)
    for i, cents in enumerate(voice.detune):
        phase = cycles * 2 ** (cents / 1200) + (i * 0.381966 + pitch * 0.17) % 1.0 * (count > 1)
        tone = _oscillate(tables, phase, bright)
        position = 0.0 if count == 1 else voice.spread * (2 * i / (count - 1) - 1)
        out[0] += tone * np.sqrt(0.5 - 0.5 * position)
        out[1] += tone * np.sqrt(0.5 + 0.5 * position)
    out /= np.sqrt(count)
    if voice.sub:
        out += voice.sub * np.sin(2 * np.pi * cycles * (0.5 if pitch > 45 else 1.0))
    return np.asarray(out * amplitude * velocity**1.3)


def _play_triangle(pitch: int, seconds: float, velocity: float) -> Stereo:
    """The 4-bit stepped triangle of 8-bit consoles, without volume control, plus a click-free gate."""
    gate = max(1, int(seconds * SR))
    length = gate + 240
    phase = (frequency(pitch) * np.arange(length) / SR) % 1.0
    triangle = 1 - 4 * np.abs(phase - 0.5)
    stepped = np.round(triangle * 7.5) / 7.5
    envelope = np.minimum(1.0, np.arange(length) / 96) * np.clip((length - np.arange(length)) / 240, 0, 1)
    mono = (0.75 * stepped + 0.25 * triangle) * envelope * velocity
    return np.stack([mono, mono])


def _play_bell(pitch: int, seconds: float, velocity: float) -> Stereo:
    """Two-operator FM bell with a slightly different modulator on each side."""
    length = int(SR * min(4.0, 1.6 + seconds))
    t = np.arange(length) / SR
    f0 = frequency(pitch)
    decay = 1.1 * (72 / pitch) ** 2
    out = np.zeros((2, length))
    for channel, ratio in enumerate((3.497, 3.503)):
        index = 2.4 * velocity * np.exp(-t / 0.35)
        modulator = np.sin(2 * np.pi * f0 * ratio * t)
        out[channel] = np.sin(2 * np.pi * f0 * t + index * modulator) * np.exp(-t / decay)
        out[channel] += 0.25 * np.sin(2 * np.pi * 2.001 * f0 * t) * np.exp(-t / (decay * 0.4))
    out *= np.minimum(1.0, t / 0.002) * np.clip((length - np.arange(length)) / 4800, 0, 1)
    return np.asarray(out * velocity)


def _play_sub(pitch: int, seconds: float, velocity: float) -> Stereo:
    gate = max(1, int(seconds * SR))
    length = gate + int(0.5 * SR)
    t = np.arange(length) / SR
    phase = 2 * np.pi * frequency(pitch) * t
    tone = np.sin(phase) + 0.22 * np.sin(2 * phase) + 0.08 * np.sin(3 * phase)
    mono = tone * _adsr(length, gate, 0.12, 2.0, 0.85, 0.4) * velocity
    return np.stack([mono, mono])


#: Pad timbres: (harmonic roll-off, bandwidth in cents, formant centre in Hz or 0, odd-harmonic weight).
_PADS = {
    "softpad": (1.55, 26.0, 0.0, 1.0),
    "glass": (1.1, 9.0, 2600.0, 0.35),
    "drone": (1.15, 38.0, 420.0, 0.8),
}


@lru_cache(maxsize=96)
def _pad_table(kind: str, pitch: int, channel: int) -> FloatArray:
    """PADsynth: harmonics smeared in frequency with random phases make a long, chorused, seamless loop."""
    slope, cents, formant, even = _PADS[kind]
    size = 2**18
    f0 = frequency(pitch)
    spectrum = np.zeros(size // 2 + 1)
    bins = np.arange(size // 2 + 1) * SR / size
    for n in range(1, min(64, int(15_000 / f0)) + 1):
        centre = n * f0
        amplitude = n**-slope * (even if n % 2 == 0 else 1.0)
        if formant:
            amplitude *= 0.25 + np.exp(-0.5 * (np.log2(centre / formant) / 0.8) ** 2)
        width = (2 ** (cents / 1200) - 1) * centre * n**0.15 + 0.3
        first, last = np.searchsorted(bins, [centre - 4 * width, centre + 4 * width])
        spectrum[first:last] += (
            amplitude / np.sqrt(width) * np.exp(-(((bins[first:last] - centre) / width) ** 2))
        )
    rng = np.random.default_rng([pitch, channel, len(kind)])
    phases = np.exp(2j * np.pi * rng.random(len(spectrum)))
    table = np.fft.irfft(spectrum * phases)
    return np.asarray(table / np.sqrt(np.mean(table**2)) * 0.25)


def _play_pad(kind: str, pitch: int, seconds: float, velocity: float) -> Stereo:
    attack, release = (0.6, 1.4) if kind != "glass" else (0.9, 2.0)
    gate = max(1, int(seconds * SR))
    length = gate + int(release * SR)
    attack = min(attack, seconds * 0.5)
    envelope = _adsr(length, gate, attack, 4.0, 0.85, release)
    # Offset by pitch, so that repeated notes do not always replay the same texture.
    start = (pitch * 7919 + gate) % 2**18
    out = np.stack(
        [np.take(_pad_table(kind, pitch, c), np.arange(start, start + length), mode="wrap") for c in range(2)]
    )
    return np.asarray(out * envelope * velocity)


Player = Callable[[int, float, float], Stereo]


def _player(patch: str) -> Player:
    if patch == "triangle":
        return _play_triangle
    if patch == "bell":
        return _play_bell
    if patch == "sub":
        return _play_sub
    if patch in _PADS:
        return lambda pitch, seconds, velocity: _play_pad(patch, pitch, seconds, velocity)
    voice = VOICES[patch]
    return lambda pitch, seconds, velocity: _play_voice(voice, pitch, seconds, velocity)


def mix_note(out: Stereo, audio: Stereo, start: int) -> None:
    end = min(out.shape[1], start + audio.shape[1])
    if end > start:
        out[:, start:end] += audio[:, : end - start]


def render_synth(song: Song, track: Track, frames: int, check: Callable[[], None]) -> Stereo:
    """Plays a melodic built-in patch. Equal notes are rendered once and reused."""
    play = _player(track.patch)
    out = np.zeros((2, frames))
    cache: dict[tuple[int, int, int], Stereo] = {}
    curve = np.array([v for _, v in track.expression], dtype=np.float64) / 100
    curve_beats = np.array([b for b, _ in track.expression])
    for i, note in enumerate(sorted(track.notes, key=lambda n: n.start)):
        if i % 32 == 0:
            check()
        start, end = song.seconds(note.start), song.seconds(note.start + note.dur)
        key = (note.pitch, round((end - start) * 200), note.vel // 6)
        audio = cache.get(key)
        if audio is None:
            audio = play(note.pitch, max(0.02, key[1] / 200), min(1.0, (key[2] * 6 + 3) / 110))
            if len(cache) < 400:
                cache[key] = audio
        level = float(np.interp(note.start, curve_beats, curve)) if curve.size else 1.0
        mix_note(out, audio * (0.6 + 0.4 * level), int(start * SR))
    return out
