"""Style definitions: harmony colour, tempo, feel, instrumentation and mix of each musical genre."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sound:
    """A SoundFont preset, or a built-in synth `patch` with `program` as its General MIDI equivalent."""

    program: int
    bank: int = 0
    patch: str = ""


def sf(*programs: int, bank: int = 0) -> tuple[Sound, ...]:
    return tuple(Sound(p, bank) for p in programs)


def syn(patch: str, program: int) -> tuple[Sound, ...]:
    return (Sound(program, 0, patch),)


@dataclass(frozen=True)
class Layer:
    """One part of the arrangement. It plays in sections listed in `on` once the energy reaches `floor`."""

    name: str
    role: str
    stem: str
    sounds: tuple[Sound, ...]
    pattern: str = ""
    low: int = 48
    high: int = 76
    voices: int = 4
    on: str = "IABCO"
    floor: float = 0.0
    #: Loudness relative to the lead, in dB.
    level: float = -6.0
    pan: float = 0.0
    reverb: float = 0.25
    delay: float = 0.0
    hp: float = 0.0
    lp: float = 0.0
    #: (frequency, gain dB, Q) peaking filters.
    eq: tuple[tuple[float, float, float], ...] = ()
    duck: float = 0.0
    chorus: float = 0.0
    width: float = 1.0
    drive: float = 0.0
    #: Velocity offset: sampled pianos only open up when played firmly.
    touch: int = 0


@dataclass(frozen=True)
class Style:
    tempo: tuple[int, int, int]
    scales: dict[str, str]
    feel: str
    layers: tuple[Layer, ...]
    beats: int = 4
    family: str = "modal"
    colour: str = "triad"
    groove: str = ""
    #: Swing unit in quarter notes and position of the off-beat inside a pair (0.5 straight).
    swing: tuple[float, float] = (0.5, 0.5)
    humanize: float = 0.008
    crashes: bool = False
    pentatonic: bool = False
    ritardando: bool = False
    energy: float = 0.0
    #: Reverb: decay seconds, pre-delay ms, high-frequency damping (0-1).
    space: tuple[float, float, float] = (1.8, 20.0, 0.5)
    lofi: bool = False
    warmth: float = 0.25
    loudness: float = -14.0
    #: Tonal balance of the master: dB added per octave above 1 kHz to the reference curve.
    air: float = 0.0
    #: Transition effects: "cinematic", "synth" or none.
    transitions: str = ""


def scales_by_mood(auto: str, bright: str, dark: str, odd: str, tense: str, calm: str) -> dict[str, str]:
    """Scale by mood."""
    return {
        "auto": auto, "heroic": auto, "happy": bright, "calm": calm,
        "melancholic": dark, "mysterious": odd, "tense": tense,
    }  # fmt: skip
