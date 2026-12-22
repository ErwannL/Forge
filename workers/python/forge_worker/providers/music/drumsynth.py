"""Synthesised drum kits and transition effects."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import signal

from .compose import FX_IMPACT, FX_RISER
from .drums import LANES
from .dsp import SR, Stereo, apply_filters, cut, peaking, saturate
from .score import FloatArray, Song, Track
from .synth import mix_note

Rng = np.random.Generator


@dataclass(frozen=True)
class Kit:
    """Tuning of one kit; times in seconds, frequencies in Hz."""

    kick: tuple[float, float, float, float] = (150, 48, 0.035, 0.3)  # start, end, sweep, decay
    click: float = 0.35
    drive: float = 0.4
    snare: tuple[float, float, float] = (185, 0.12, 0.18)  # body pitch, body decay, noise decay
    snap: float = 0.8
    gated: bool = False
    hat: float = 0.045
    hat_tone: float = 7500.0
    lowpass: float = 0.0
    crush: int = 0


KITS: dict[str, Kit] = {
    "lofi": Kit((120, 50, 0.04, 0.26), 0.18, 0.7, (170, 0.11, 0.15), 0.62, hat=0.035, hat_tone=6000,
                lowpass=7000),
    "retro": Kit((165, 46, 0.03, 0.32), 0.45, 0.5, (178, 0.16, 0.34), 0.95, gated=True, hat=0.045),
    "dnb": Kit((210, 52, 0.022, 0.2), 0.6, 0.8, (205, 0.11, 0.17), 1.0, hat=0.032, hat_tone=8000),
    "pop": Kit((140, 47, 0.032, 0.3), 0.4, 0.35, (190, 0.11, 0.19), 0.75, hat=0.04, hat_tone=8500),
    "soft": Kit((85, 42, 0.05, 0.42), 0.0, 0.1, (160, 0.1, 0.12), 0.4, hat=0.05, lowpass=3500),
    "chip": Kit((320, 48, 0.03, 0.12), 0.0, 0.9, (240, 0.05, 0.12), 1.0, hat=0.025, crush=1),
}  # fmt: skip


def _time(seconds: float) -> FloatArray:
    return np.arange(int(seconds * SR)) / SR


def _noise(rng: Rng, length: int, crush: int, hold: int) -> Stereo:
    """White noise; chip kits hold each random level for several samples, like a shift-register generator."""
    if crush:
        coarse = rng.choice([-0.6, 0.6], size=length // hold + 1)
        mono = np.repeat(coarse, hold)[:length]
        return np.stack([mono, mono])
    common, sides = rng.standard_normal(length), rng.standard_normal((2, length))
    return np.asarray(0.33 * (0.8 * common + 0.6 * sides))


def _band(audio: Stereo, *filters: FloatArray) -> Stereo:
    return apply_filters(audio, filters, loop=False)


def _kick(rng: Rng, kit: Kit, vel: float) -> Stereo:
    start, end, sweep, decay = kit.kick
    t = _time(decay * 3)
    phase = 2 * np.pi * (end * t + (start - end) * sweep * (1 - np.exp(-t / sweep)))
    # A short extra sweep gives the beater knock.
    phase += 2 * np.pi * 220 * 0.004 * (1 - np.exp(-t / 0.004)) * (kit.click > 0)
    body = np.sin(phase) * np.exp(-((t / decay) ** 1.4) * 1.6)
    out = np.stack([body, body])
    if kit.click:
        burst = _noise(rng, len(t), 0, 1) * np.exp(-t / 0.004)
        out += kit.click * vel * _band(burst, cut(1800, "highpass"), cut(9000, "lowpass"))
    out = saturate(out * 1.3, kit.drive)
    if kit.crush:
        out = np.round(out * 7) / 7
    return np.asarray(out * np.clip((t[-1] - t) / 0.01, 0, 1) * 1.35)


def _snare(rng: Rng, kit: Kit, vel: float) -> Stereo:
    pitch, body_decay, noise_decay = kit.snare
    t = _time(noise_decay * 4 if not kit.gated else noise_decay * 1.6)
    bend = pitch * (t + 0.35 * 0.012 * (1 - np.exp(-t / 0.012)))
    body = np.sin(2 * np.pi * bend) + 0.6 * np.sin(2 * np.pi * bend * 1.78 + 0.4)
    body = body * np.exp(-t / (body_decay * 0.55))
    noise = _noise(rng, len(t), kit.crush, 3)
    envelope = np.exp(-t / (noise_decay * 0.5))
    if kit.gated:
        # The 80s sound: a flat room burst cut short.
        gate = np.clip((noise_decay * 1.35 - t) / 0.04, 0, 1)
        envelope = 0.6 * np.exp(-t / 0.05) + 0.42 * gate * np.exp(-t / 0.5)
    if not kit.crush:
        noise = _band(noise, cut(900, "highpass"), peaking(3800, 5, 0.8), cut(11500, "lowpass"))
    crack = _band(_noise(rng, len(t), 0, 1), cut(2500, "highpass")) * np.exp(-t / 0.006)
    out = 0.55 * np.stack([body, body]) + kit.snap * (0.6 + 0.4 * vel) * 1.6 * noise * envelope
    out += 0.7 * vel * crack * (not kit.crush)
    out = saturate(out, kit.drive * 0.6)
    return np.asarray(out * np.clip((t[-1] - t) / 0.01, 0, 1))


def _metal(rng: Rng, kit: Kit, vel: float, decay: float, tone: float, seconds: float) -> Stereo:
    """Cymbals: noise plus inharmonic square partials, high-passed."""
    t = _time(seconds)
    noise = _noise(rng, len(t), kit.crush, 1)
    if not kit.crush:
        ring = np.zeros(len(t))
        for ratio in (2.0, 3.0, 4.16, 5.43, 6.79, 8.21):
            ring += np.sign(np.sin(2 * np.pi * 540 * ratio * t + float(rng.random()) * 6.28))
        noise = 0.75 * noise + 0.05 * np.stack([ring, np.roll(ring, 13)])
        noise = _band(noise, cut(tone, "highpass", 3), cut(15000, "lowpass"))
    envelope = 0.65 * np.exp(-t / decay) + 0.35 * np.exp(-t / (decay * 0.25))
    envelope = envelope * np.minimum(1, t / 0.0006) * np.clip((t[-1] - t) / 0.01, 0, 1)
    return np.asarray(noise * envelope * (0.5 + 0.5 * vel) * (0.5 if kit.crush else 1.0))


def _clap(rng: Rng, kit: Kit, vel: float) -> Stereo:
    t = _time(0.35)
    envelope = np.zeros(len(t))
    for at in (0.0, 0.011, 0.023):
        envelope += (t >= at) * np.exp(-np.maximum(0, t - at) / 0.006) * 0.7
    envelope += (t >= 0.03) * np.exp(-np.maximum(0, t - 0.03) / 0.07)
    noise = _band(_noise(rng, len(t), kit.crush, 2), cut(700, "highpass"), peaking(1500, 8, 1.2),
                  cut(8500, "lowpass"))  # fmt: skip
    return np.asarray(noise * envelope * vel * 1.3)


def _rim(rng: Rng, kit: Kit, vel: float) -> Stereo:
    t = _time(0.09)
    tone = (
        np.sin(2 * np.pi * 1720 * t) + 0.7 * np.sin(2 * np.pi * 820 * t) + 0.4 * np.sin(2 * np.pi * 455 * t)
    )
    click = _noise(rng, len(t), 0, 1) * np.exp(-t / 0.002)
    mono = tone * np.exp(-t / 0.014) * 0.45
    return np.asarray((np.stack([mono, mono]) + 0.5 * click) * vel)


def _tom(pitch: float) -> Callable[[Rng, Kit, float], Stereo]:
    def play(rng: Rng, kit: Kit, vel: float) -> Stereo:
        t = _time(0.5)
        phase = 2 * np.pi * pitch * (t + 0.5 * 0.05 * (1 - np.exp(-t / 0.05)))
        body = np.sin(phase) * np.exp(-t / 0.13)
        hit = _band(
            _noise(rng, len(t), 0, 1) * np.exp(-t / 0.012), cut(500, "highpass"), cut(6000, "lowpass")
        )
        return saturate(np.stack([body, body]) + 0.6 * vel * hit, kit.drive)

    return play


def _shaker(rng: Rng, kit: Kit, vel: float) -> Stereo:
    t = _time(0.11)
    envelope = np.minimum(1, t / 0.018) * np.exp(-np.maximum(0, t - 0.018) / 0.022)
    noise = _band(_noise(rng, len(t), 0, 1), cut(5200, "highpass"), cut(12000, "lowpass"))
    return np.asarray(noise * envelope * vel * 0.9)


def _strike(rng: Rng, kit: Kit, lane: str, vel: float) -> Stereo:
    match lane:
        case "kick":
            return _kick(rng, kit, vel)
        case "snare":
            return _snare(rng, kit, vel)
        case "clap":
            return _clap(rng, kit, vel)
        case "rim":
            return _rim(rng, kit, vel)
        case "low" | "mid" | "high":
            return _tom({"low": 82.0, "mid": 118.0, "high": 160.0}[lane])(rng, kit, vel)
        case "shaker" | "tamb":
            return _shaker(rng, kit, vel)
        case "open":
            return 0.6 * _metal(rng, kit, vel, 0.16, kit.hat_tone * 0.95, 0.42)
        case "crash" | "splash":
            return 0.8 * _metal(rng, kit, vel, 0.75, 3800, 2.6)
        case "ride" | "bell":
            return 0.4 * _metal(rng, kit, vel, 0.3, 6500, 0.9)
        case _:
            return 0.62 * _metal(rng, kit, vel, kit.hat, kit.hat_tone, 0.16)


_LEVELS = {
    "kick": 1.0,
    "snare": 1.15,
    "clap": 0.6,
    "hat": 0.8,
    "open": 0.75,
    "rim": 0.6,
    "low": 0.8,
    "mid": 0.75,
    "high": 0.7,
}
_PANS = {"hat": 0.22, "open": 0.22, "shaker": -0.35, "tamb": 0.4, "ride": -0.3, "crash": -0.2, "low": 0.35,
         "high": -0.3, "rim": 0.12}  # fmt: skip
_VARIANTS = 4


def render_drums(rng: Rng, song: Song, track: Track, frames: int, check: Callable[[], None]) -> Stereo:
    """Plays a kit with round-robin variants, so that repeated hits never sound machine-gunned."""
    kit = KITS[track.patch]
    names = {number: lane for lane, number in LANES.items()}
    out = np.zeros((2, frames))
    cache: dict[tuple[str, int, int], Stereo] = {}
    count = 0
    for note in track.notes:
        lane = names[note.pitch]
        count += 1
        variant, layer = (0 if kit.crush else count % _VARIANTS), note.vel // 16
        key = (lane, layer, variant)
        audio = cache.get(key)
        if audio is None:
            check()
            vel = min(1.0, (layer * 16 + 8) / 120)
            audio = _strike(rng, kit, lane, vel) * _LEVELS.get(lane, 0.5) * vel**1.5
            pan = _PANS.get(lane, 0.0)
            audio = audio * np.array([[np.sqrt(1 - pan)], [np.sqrt(1 + pan)]])
            cache[key] = audio
        mix_note(out, audio * (0.94 + 0.12 * float(rng.random())), int(song.seconds(note.start) * SR))
    if kit.lowpass:
        out = apply_filters(out, [cut(kit.lowpass, "lowpass")], loop=False)
    return out


def _riser(rng: Rng, seconds: float, synthetic: bool) -> Stereo:
    """Filtered noise that opens and swells; the synthetic version adds a rising tone."""
    t = _time(max(0.3, seconds))
    x = t / t[-1]
    noise = _noise(rng, len(t), 0, 1)
    out = np.zeros((2, len(t)))
    centres = np.geomspace(350, 9000, 9)
    position = x**1.2 * (len(centres) - 1)
    for i, centre in enumerate(centres):
        weight = np.exp(-0.5 * ((position - i) / 1.1) ** 2)
        sos = signal.butter(2, [centre * 0.7, min(20000, centre * 1.4)], "bandpass", fs=SR, output="sos")
        out += weight * signal.sosfilt(sos, noise, axis=1) * (0.8 + 0.1 * i)
    if synthetic:
        pitch = 160 * 2 ** (2.2 * x)
        tone = np.sin(2 * np.pi * np.cumsum(pitch) / SR)
        out += 0.12 * np.stack([tone, tone])
    return np.asarray(out * x**2.4 * np.clip((1 - x) / 0.006, 0, 1))


def _impact(rng: Rng, synthetic: bool) -> Stereo:
    """Sub drop with a dark noise burst."""
    t = _time(2.2)
    phase = 2 * np.pi * (34 * t + 46 * 0.16 * (1 - np.exp(-t / 0.16)))
    boom = np.sin(phase) * np.exp(-t / 0.55)
    burst = _band(_noise(rng, len(t), 0, 1), cut(2600 if synthetic else 1200, "lowpass"))
    out = 0.9 * np.stack([boom, boom]) + 1.1 * burst * np.exp(-t / 0.22)
    return np.asarray(saturate(out, 0.5) * np.clip((t[-1] - t) / 0.05, 0, 1) * np.minimum(1, t / 0.002))


def render_effects(rng: Rng, song: Song, track: Track, frames: int) -> Stereo:
    out = np.zeros((2, frames))
    synthetic = track.patch == "fx-synth"
    for note in track.notes:
        start = song.seconds(note.start)
        if note.pitch == FX_RISER:
            audio = _riser(rng, song.seconds(note.start + note.dur) - start, synthetic)
            if song.loop and start < 0:
                start += song.seconds(song.total_beats)
        else:
            assert note.pitch == FX_IMPACT
            audio = _impact(rng, synthetic)
        mix_note(out, audio * (note.vel / 100) ** 1.5, max(0, int(start * SR)))
    return out
