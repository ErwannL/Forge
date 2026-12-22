"""Mixing and mastering: per-instrument processing, stem buses, shared space, glue and loudness."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy import signal

from . import dsp
from .drumsynth import render_drums, render_effects
from .dsp import SR, Stereo
from .score import Song, Track
from .soundfont import render_tracks
from .styles import Layer, Style
from .synth import render_synth

STEMS = ("drums", "bass", "harmony", "melody", "texture")
#: Loudness of a lead at level 0 before mastering, in LUFS.
_REFERENCE = -23.0
CEILING = 10 ** (-1.15 / 20)
_RING_SECONDS = 4.0


#: Buses are kept in single precision: a three-minute piece has a dozen of them.
Bus = npt.NDArray[np.float32]


@dataclass
class Mixdown:
    master: Stereo
    stems: dict[str, Bus]
    loudness: float


def _strip(audio: Stereo, layer: Layer, song: Song, ducks: Stereo | None) -> Stereo:
    """EQ, colour, width and pan of one instrument, then its level relative to the lead."""
    loop = song.loop
    filters = []
    if layer.hp:
        filters.append(dsp.cut(layer.hp, "highpass"))
    if layer.lp:
        filters.append(dsp.cut(layer.lp, "lowpass"))
    filters += [dsp.peaking(*band) for band in layer.eq]
    audio = dsp.apply_filters(audio, filters, loop=loop)
    loudness = dsp.integrated_loudness(audio)
    if loudness <= -100:
        return audio
    audio = audio * 10 ** ((_REFERENCE + layer.level - loudness) / 20)
    if layer.drive:
        audio = dsp.saturate(audio * 4, layer.drive) / 4
    if layer.chorus:
        audio = dsp.chorus(audio, layer.chorus, loop=loop)
    if layer.width != 1.0:
        audio = dsp.widen(audio, layer.width)
    audio = dsp.pan_stereo(audio, layer.pan)
    if ducks is not None and layer.duck:
        audio = audio * (1 - layer.duck * (1 - ducks))
    return audio


def _transition_layer(track: Track) -> Layer:
    return Layer(track.name, "fx", "texture", (), level=-7.0, reverb=track.reverb, width=1.2)


def _tape(rng: np.random.Generator, audio: Stereo, *, loop: bool) -> Stereo:
    """Wow and flutter: slow pitch drift with a whole number of cycles, so that loops still close."""
    frames = audio.shape[1]
    t = np.arange(frames) / frames
    delay = np.full(frames, 160.0)
    for rate, depth in ((0.55, 62.0), (1.3, 14.0), (6.1, 1.6)):
        cycles = max(1, round(rate * frames / SR))
        delay += depth * np.sin(2 * np.pi * (cycles * t + float(rng.random())))
    return dsp.modulated_delay(audio, delay, loop=loop)


def _vinyl(rng: np.random.Generator, frames: int) -> Stereo:
    """Surface noise: soft hiss plus sparse crackles of random size."""
    hiss = dsp.apply_filters(
        rng.standard_normal((2, frames)), [dsp.cut(900, "highpass"), dsp.cut(6500, "lowpass")], loop=True
    )
    clicks = np.zeros((2, frames))
    count = int(frames / SR * 9)
    at = rng.integers(0, frames, count)
    size = rng.pareto(2.2, count).clip(0, 8) * rng.choice([-1, 1], count)
    balance = rng.random(count)
    clicks[0, at] += size * balance
    clicks[1, at] += size * (1 - balance)
    clicks = dsp.apply_filters(clicks, [dsp.cut(1400, "highpass", 1), dsp.cut(5000, "lowpass")], loop=True)
    return np.asarray(hiss * 0.0011 + clicks * 0.02)


def mix_song(
    song: Song,
    style: Style,
    frames: int,
    seed: int,
    intensity: int,
    work: Path,
    check: Callable[[], None],
    *,
    separate: bool,
) -> Mixdown:
    """Renders every track and mixes it. `frames` is the exact length of the result.

    Without `separate` stems, instruments share two buses: same master, far fewer convolutions.
    """
    loop = song.loop
    ring = int(_RING_SECONDS * SR) if loop else 0
    layers = {layer.name: layer for layer in style.layers}
    rng = np.random.default_rng([seed, 77])
    ducks: Stereo | None = None
    if song.kicks:
        depth = 1.0  # Each layer scales it by its own `duck` amount.
        release = min(0.32, 0.75 * 60 / song.bpm)
        ducks = dsp.duck_curve([song.seconds(k) for k in song.kicks], frames, depth, release, loop=loop)

    # -200 dB of noise: recursive filters are ten times slower on the denormal numbers left by silence.
    noise_floor = np.random.default_rng(0).standard_normal(frames)[np.newaxis, :] * 1e-10
    dry: dict[str, Bus] = {}
    send: dict[str, Bus] = {}
    echo: dict[str, Bus] = {}

    def add(track: Track, audio: Stereo) -> None:
        layer = layers.get(track.name) or _transition_layer(track)
        audio = (dsp.fold(audio, frames) if loop else audio) + noise_floor
        audio = _strip(audio, layer, song, ducks)
        name = track.stem if separate or track.stem == "drums" else "texture"
        for bus, amount in ((dry, 1.0), (send, layer.reverb), (echo, layer.delay)):
            if amount:
                current = bus.get(name)
                if current is None:
                    current = bus[name] = np.zeros((2, frames), dtype=np.float32)
                current += (audio * amount).astype(np.float32)
        check()

    for track, audio in render_tracks(
        song, [t for t in song.tracks if not t.patch], frames + ring, work, check
    ):
        add(track, audio)
    for track in song.tracks:
        if not track.patch:
            continue
        if track.drums:
            add(track, render_drums(rng, song, track, frames + ring, check))
        elif track.patch.startswith("fx-"):
            add(track, render_effects(rng, song, track, frames + ring))
        else:
            add(track, render_synth(song, track, frames + ring, check))

    response = dsp.room(np.random.default_rng(len(style.layers)), *style.space)
    delay_time = 60 / song.bpm * 0.75
    stems: dict[str, Bus] = {}
    for name in STEMS:
        if name not in dry:
            continue
        out = dry.pop(name).astype(np.float64)
        wet = send.pop(name).astype(np.float64) if name in send else np.zeros((2, frames))
        if name in echo:
            repeats = dsp.ping_pong(echo.pop(name).astype(np.float64), delay_time, loop=loop)
            out += repeats
            wet += 0.4 * repeats
        out += dsp.convolve(wet, response, frames, loop=loop)
        if style.lofi and name != "drums":
            out = _tape(np.random.default_rng([seed, 5]), out, loop=loop)
        if style.lofi and name == "texture":
            out += _vinyl(rng, frames)
        if not loop:
            out *= _end_fade(frames)
        stems[name] = out.astype(np.float32)
        check()
    return _master(song, style, stems, intensity, check)


def _end_fade(frames: int) -> Stereo:
    length = min(frames, int(1.2 * SR))
    fade = np.ones(frames)
    fade[-length:] = np.cos(np.linspace(0, np.pi / 2, length)) ** 2
    return fade[np.newaxis, :]


def _section_ride(song: Song, mix: Stereo) -> Stereo:
    """Fader automation: quiet sections are lifted part of the way, so that intros stay usable in a video."""
    frames = mix.shape[1]
    edges = [int(song.seconds(s.first_bar * song.beats_per_bar) * SR) for s in song.sections] + [frames]
    levels = [dsp.integrated_loudness(mix[:, a:b]) for a, b in zip(edges, edges[1:], strict=False)]
    loudest = max(levels)
    gains = [min(5.0, 0.45 * (loudest - level)) if level > -60 else 0.0 for level in levels]
    half = int(0.35 * SR)
    # Gains are reached slightly before each boundary, so that the downbeat already has its full level.
    points, values = [0], [gains[-1] if song.loop else gains[0]]
    if song.loop:
        points.append(half)
        values.append(gains[0])
    for edge, before, after in zip(edges[1:-1], gains, gains[1:], strict=False):
        points += [max(points[-1] + 1, edge - half), edge]
        values += [before, after]
    points.append(frames)
    values.append(gains[-1])
    curve = np.interp(np.arange(frames), points, values)
    return np.asarray(10 ** (curve / 20))[np.newaxis, :]


#: Octave-band levels (dB) of a balanced contemporary mix, from 63 Hz to 16 kHz.
_BALANCE = {63: -7, 125: -7, 250: -8, 500: -9, 1000: -10, 2000: -12, 4000: -15, 8000: -19, 12500: -26}


def _tonal_match(mix: Stereo, air: float) -> list[dsp.Sos]:
    """Mastering EQ: moves each octave part of the way towards a reference balance, within a few dB."""
    frequencies, power = signal.welch(mix.mean(axis=0), SR, nperseg=8192)
    gaps: dict[int, float] = {}
    for centre, target in _BALANCE.items():
        band = (frequencies >= centre / np.sqrt(2)) & (frequencies < centre * np.sqrt(2))
        level = 10 * np.log10(power[band].sum() + 1e-15)
        gaps[centre] = target + air * max(0.0, np.log2(centre / 1000)) - level
    reference = float(np.mean([gaps[c] for c in (250, 500, 1000, 2000)]))
    filters = []
    for centre, gap in gaps.items():
        ceiling = 1.5 if centre < 100 else 5.0
        gain = float(np.clip(0.55 * (gap - reference), -5.0, ceiling))
        if centre == 12500:
            filters.append(dsp.shelf(11000, min(gain, 3.0), high=True))
        else:
            filters.append(dsp.peaking(centre, gain, 1.1))
    return filters


def _master(
    song: Song, style: Style, stems: dict[str, Bus], intensity: int, check: Callable[[], None]
) -> Mixdown:
    loop = song.loop
    mix = np.zeros_like(next(iter(stems.values())), dtype=np.float64)
    for audio in stems.values():
        mix += audio
    ride = _section_ride(song, mix)
    for audio in stems.values():
        audio *= ride.astype(np.float32)
    mix *= ride
    pre = 10 ** ((-18.0 - dsp.integrated_loudness(mix)) / 20)
    mix *= pre
    if style.lofi:
        filters = [dsp.cut(35, "highpass"), dsp.cut(10500, "lowpass")]
    else:
        filters = [dsp.cut(28, "highpass")]
    filters += _tonal_match(mix, style.air)

    def glue(audio: Stereo) -> Stereo:
        squeeze = 1.6 + intensity / 125
        audio = dsp.compress(audio, threshold=-20, ratio=squeeze, attack_ms=25, release_ms=180)
        return dsp.saturate(audio, style.warmth * 0.5)

    check()
    mix = dsp.with_rolls(dsp.apply_filters(mix, filters, loop=loop), glue, loop=loop)
    check()
    # Limiting lowers the loudness a little, so the gain is refined until the target is met.
    pre_roll = min(mix.shape[1], SR) if loop else 0
    padded = np.concatenate([mix[:, mix.shape[1] - pre_roll :], mix, mix[:, :pre_roll]], axis=1)
    limiter = dsp.Limiter(padded)
    gain_db = style.loudness - dsp.integrated_loudness(mix)
    master = mix
    loudness = -120.0
    for _ in range(3):
        check()
        limited = limiter.render(10 ** (gain_db / 20), CEILING)
        master = limited[:, pre_roll : pre_roll + mix.shape[1]]
        loudness = dsp.integrated_loudness(master)
        if abs(loudness - style.loudness) < 0.15:
            break
        gain_db += style.loudness - loudness
    # Stems keep the mix balance at the master's level; one shared gain prevents clipping.
    scale = pre * 10 ** (gain_db / 20)
    peak = max(float(np.abs(audio).max()) for audio in stems.values()) * scale
    scale *= min(1.0, CEILING / max(peak, 1e-9))
    for audio in stems.values():
        audio *= scale
    return Mixdown(master, stems, loudness)
