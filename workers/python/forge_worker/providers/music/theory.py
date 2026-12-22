"""Pitch material: scales, roman-numeral chords, extensions and voice leading."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

KEYS = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

SCALES: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "harmonic-minor": (0, 2, 3, 5, 7, 8, 11),
}
MINOR_FAMILY = frozenset({"minor", "dorian", "phrygian", "harmonic-minor"})

_NUMERALS = {"i": 0, "ii": 2, "iii": 4, "iv": 5, "v": 7, "vi": 9, "vii": 11}
_UPPER = {
    "": (0, 4, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "maj9": (0, 4, 7, 11, 14),
    "6": (0, 4, 7, 9),
    "69": (0, 4, 7, 9, 14),
    "9": (0, 4, 7, 10, 14),
    "13": (0, 4, 10, 14, 21),
    "7b9": (0, 4, 7, 10, 13),
    "add9": (0, 4, 7, 14),
    "sus4": (0, 5, 7),
    "sus2": (0, 2, 7),
    "+": (0, 4, 8),
    "maj7#11": (0, 4, 7, 11, 18),
}
_LOWER = {
    "": (0, 3, 7),
    "7": (0, 3, 7, 10),
    "9": (0, 3, 7, 10, 14),
    "11": (0, 3, 7, 10, 17),
    "6": (0, 3, 7, 9),
    "add9": (0, 3, 7, 14),
    "maj7": (0, 3, 7, 11),
    "o": (0, 3, 6),
    "o7": (0, 3, 6, 9),
    "h7": (0, 3, 6, 10),
}
_SYMBOL = re.compile(r"^([b#]?)([ivIV]+)([^/]*)(?:/([357T]))?$")
_SLASH = {"3": 1, "5": 2, "7": 3}


@dataclass(frozen=True)
class Chord:
    """A chord at an absolute pitch class. `intervals` are semitones above the root."""

    symbol: str
    root: int
    intervals: tuple[int, ...]
    bass: int

    @property
    def pcs(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys((self.root + i) % 12 for i in self.intervals))

    @property
    def third(self) -> int:
        return (self.root + self.intervals[1]) % 12

    @property
    def fifth(self) -> int:
        fifths = [i for i in self.intervals if i in (6, 7, 8)]
        return (self.root + (fifths[0] if fifths else 7)) % 12


@lru_cache(maxsize=2048)
def parse_chord(symbol: str, tonic: int) -> Chord:
    match = _SYMBOL.match(symbol)
    if match is None:
        raise ValueError(f"Bad chord symbol {symbol!r}")
    accidental, numeral, quality, slash = match.groups()
    offset = _NUMERALS[numeral.lower()] + {"b": -1, "#": 1, "": 0}[accidental]
    intervals = (_UPPER if numeral.isupper() else _LOWER)[quality]
    root = (tonic + offset) % 12
    bass = root
    if slash == "T":
        bass = tonic
    elif slash:
        index = _SLASH[slash]
        bass = (root + (intervals[index] if index < len(intervals) else 10)) % 12
    return Chord(symbol, root, intervals, bass)


def scale_pcs(tonic: int, scale: str) -> tuple[int, ...]:
    return tuple((tonic + s) % 12 for s in SCALES[scale])


def colour_chord(chord: Chord, tonic: int, scale: str, colour: str) -> Chord:
    """Adds diatonic sevenths/ninths to plain triads, the way lofi, synthwave or ambient voicings do."""
    if colour == "triad" or chord.intervals not in ((0, 4, 7), (0, 3, 7)):
        return chord
    pcs = scale_pcs(tonic, scale)
    ninth = (14,) if (chord.root + 2) % 12 in pcs else ()
    if colour == "add9":
        return Chord(chord.symbol, chord.root, chord.intervals + ninth, chord.bass)
    seventh = next((i for i in (10, 11) if (chord.root + i) % 12 in pcs), None)
    # A leading-tone triad (V in minor) wants its dominant seventh, never a major one.
    if chord.intervals == (0, 4, 7) and (chord.root - tonic) % 12 == 7:
        seventh = 10
    extra: tuple[int, ...] = (seventh,) if seventh is not None else ()
    if colour == "ninth":
        extra += ninth
    return Chord(chord.symbol, chord.root, chord.intervals + extra, chord.bass)


def chord_scale(chord: Chord, tonic: int, scale: str) -> tuple[int, ...]:
    """The key's scale, with the degrees that clash with the chord replaced by its chord tones."""
    pcs = list(scale_pcs(tonic, scale))
    chord_pcs = chord.pcs
    for pc in chord_pcs:
        if pc in pcs:
            continue
        for neighbour in ((pc - 1) % 12, (pc + 1) % 12):
            if neighbour in pcs and neighbour not in chord_pcs:
                pcs[pcs.index(neighbour)] = pc
                break
        else:
            pcs.append(pc)
    return tuple(sorted(set(pcs)))


def ladder(pcs: tuple[int, ...], low: int, high: int) -> list[int]:
    return [p for p in range(low, high + 1) if p % 12 in pcs]


def nearest(pc: int, target: float, low: int = 0, high: int = 127) -> int:
    """The pitch of class `pc` closest to `target` inside [low, high]."""
    options = [p for p in range(low, high + 1) if p % 12 == pc % 12]
    return min(options, key=lambda p: abs(p - target)) if options else round(target)


def _essential(chord: Chord, voices: int) -> set[int]:
    """Pitch classes a voicing may not drop: third and sevenths/colours first, then root and fifth."""
    pcs = list(chord.pcs)
    if len(pcs) <= voices:
        return set(pcs)
    keep = [pcs[1], *pcs[3:]]
    keep += [pc for pc in pcs if pc not in keep]
    return set(keep[:voices])


def voice_chord(
    chord: Chord, previous: tuple[int, ...] | None, low: int, high: int, voices: int, centre: float
) -> tuple[int, ...]:
    """Picks the voicing that moves least from `previous` while staying open, complete and centred."""
    pitches = ladder(chord.pcs, low, high)
    need = _essential(chord, voices)
    best: tuple[float, tuple[int, ...]] | None = None
    for combo in combinations(pitches, voices):
        if not need <= {p % 12 for p in combo}:
            continue
        gaps = [b - a for a, b in zip(combo, combo[1:], strict=False)]
        cost = 0.35 * abs(sum(combo) / voices - centre) + 0.02 * (combo[-1] - combo[0])
        for i, gap in enumerate(gaps):
            if gap <= 1:
                cost += 5.0
            if gap <= 2 and i == 0:
                cost += 1.5
            if gap > 12:
                cost += 2.0
            if combo[i] < 52 and gap < 5:
                cost += 4.0  # Low thirds are muddy.
        if previous is not None and len(previous) == voices:
            moves = [b - a for a, b in zip(previous, combo, strict=True)]
            cost += 0.5 * sum(abs(m) for m in moves) + 0.4 * max(abs(m) for m in moves)
            cost += 1.0 * _parallels(previous, combo)
        if best is None or cost < best[0]:
            best = (cost, combo)
    if best is None:
        return tuple(sorted(nearest(pc, centre, low, high) for pc in chord.pcs[:voices]))
    return best[1]


def _parallels(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    """Counts parallel fifths and octaves between two voicings."""
    count = 0
    for i, j in combinations(range(len(a)), 2):
        gap = (a[j] - a[i]) % 12
        if gap in (0, 7) and (b[j] - b[i]) % 12 == gap and a[i] != b[i]:
            count += 1
    return count
