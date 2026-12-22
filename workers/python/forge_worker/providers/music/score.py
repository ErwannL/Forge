"""Score data model shared by the composer, the MIDI writer and the renderers. Times are in quarter notes."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from .theory import Chord

FloatArray = npt.NDArray[np.float64]


@dataclass
class Note:
    start: float
    dur: float
    pitch: int
    vel: int


@dataclass(frozen=True)
class ChordSpan:
    """A chord sounding from `start` to `end` (absolute quarter notes)."""

    start: float
    end: float
    chord: Chord


@dataclass(frozen=True)
class Section:
    """`letter`: I intro, A verse, B chorus, C bridge, O outro. `take` counts earlier uses of the letter."""

    letter: str
    take: int
    first_bar: int
    bars: int
    energy: float


@dataclass
class Track:
    """One instrument. `patch` names a built-in synth; without it the SoundFont preset is played."""

    name: str
    stem: str
    program: int
    bank: int = 0
    patch: str = ""
    drums: bool = False
    pan: float = 0.0
    reverb: float = 0.2
    notes: list[Note] = field(default_factory=list)
    #: (beat, value 0-127) breakpoints of the expression curve.
    expression: list[tuple[float, int]] = field(default_factory=list)


@dataclass
class Song:
    bpm: float
    beats_per_bar: float
    bars: int
    key: int
    scale: str
    loop: bool
    sections: list[Section]
    spans: list[ChordSpan]
    tracks: list[Track]
    #: (beat, bpm) steps, starting at beat 0.
    tempo_map: list[tuple[float, float]]
    kicks: list[float] = field(default_factory=list)
    #: Extra length of the final chord, when a fixed tempo leaves part of a bar unused.
    final_hold: float = 0.0

    @property
    def total_beats(self) -> float:
        return self.bars * self.beats_per_bar

    def seconds(self, beat: float) -> float:
        """Converts a position in quarter notes to seconds through the tempo map."""
        elapsed = 0.0
        for i, (start, bpm) in enumerate(self.tempo_map):
            end = self.tempo_map[i + 1][0] if i + 1 < len(self.tempo_map) else float("inf")
            if beat <= end:
                return elapsed + (beat - start) * 60.0 / bpm
            elapsed += (end - start) * 60.0 / bpm
        return elapsed

    def span_at(self, beat: float) -> ChordSpan:
        for span in self.spans:
            if beat < span.end - 1e-6:
                return span
        return self.spans[-1]
