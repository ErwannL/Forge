"""Melody writing: a motif is stated, sequenced, varied and closed by a cadence.

Pitches are chosen by dynamic programming over the chord scale, so that strong beats land on chord tones,
dissonances resolve by step, leaps are rare, and the contour still follows the motif.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .score import ChordSpan, Note
from .theory import chord_scale, ladder, nearest, scale_pcs

Cell = tuple[tuple[float, float], ...]

#: One-bar rhythms as (onset, duration) in quarter notes, grouped by feel.
RHYTHMS: dict[str, tuple[Cell, ...]] = {
    "march": (
        ((0, 1.5), (1.5, 0.5), (2, 2)),
        ((0, 1), (1, 0.5), (1.5, 0.5), (2, 2)),
        ((0, 0.75), (0.75, 0.25), (1, 1), (2, 1.5), (3.5, 0.5)),
        ((0, 1.5), (1.5, 0.5), (2, 1), (3, 1)),
        ((0, 2), (2, 1), (3, 0.5), (3.5, 0.5)),
    ),
    "sync": (
        ((0, 0.75), (0.75, 0.75), (1.5, 0.5), (2, 1), (3, 0.5), (3.5, 0.5)),
        ((0, 0.5), (0.5, 0.5), (1, 0.5), (1.5, 1), (2.5, 0.5), (3, 1)),
        ((0, 1), (1, 0.5), (1.5, 1), (2.5, 0.5), (3, 0.5), (3.5, 0.5)),
        ((0, 0.75), (0.75, 0.25), (1, 0.5), (1.5, 1), (2.5, 1), (3.5, 0.5)),
    ),
    "anthem": (
        ((0, 1.5), (1.5, 1.5), (3, 1)),
        ((0, 0.75), (0.75, 0.75), (1.5, 1.5), (3, 1)),
        ((0, 1.5), (1.5, 0.5), (2, 1), (3, 0.5), (3.5, 0.5)),
        ((0, 1), (1, 0.5), (1.5, 1.5), (3, 1)),
    ),
    "sparse": (
        ((0.5, 0.5), (1, 0.5), (1.5, 1.5)),
        ((0, 1), (1.5, 0.5), (2, 1.5)),
        ((0.5, 0.5), (1, 0.75), (1.75, 0.25), (2, 1), (3, 0.5)),
        ((0, 0.75), (0.75, 0.75), (1.5, 1.5)),
    ),
    "swing": (
        ((0, 0.5), (0.5, 0.5), (1, 0.5), (1.5, 1), (3, 0.5), (3.5, 0.5)),
        ((0.5, 0.5), (1, 0.5), (1.5, 0.5), (2, 1), (3.5, 0.5)),
        ((0, 1), (1, 0.5), (1.5, 1), (2.5, 0.5), (3, 1)),
        ((0, 0.5), (0.5, 0.5), (1, 0.5), (1.5, 0.5), (2, 0.5), (2.5, 1)),
        ((0, 1.5), (1.5, 0.5), (2, 0.5), (2.5, 0.5), (3, 0.5), (3.5, 0.5)),
    ),
    "long": (
        ((0, 3), (3, 1)),
        ((0, 2), (2, 2)),
        ((0, 1), (1, 3)),
        ((1, 1), (2, 2)),
    ),
    "lyric": (
        ((0, 1.5), (1.5, 0.5), (2, 1), (3, 1)),
        ((0, 1), (1, 1), (2, 1.5), (3.5, 0.5)),
        ((0, 2), (2, 0.5), (2.5, 0.5), (3, 1)),
        ((0, 0.5), (0.5, 0.5), (1, 1), (2, 2)),
        ((0.5, 0.5), (1, 0.5), (1.5, 0.5), (2, 1.5), (3.5, 0.5)),
    ),
    "riff": (
        ((0, 0.5), (0.75, 0.5), (1.5, 0.5), (2, 0.75), (2.75, 0.5), (3.5, 0.5)),
        ((0, 0.75), (0.75, 0.75), (1.5, 0.5), (2, 1.5)),
        ((0, 0.5), (0.5, 0.25), (0.75, 0.75), (1.5, 1), (3, 0.5), (3.5, 0.5)),
    ),
    # Bars of three quarter notes, felt as two dotted quarters.
    "jig": (
        ((0, 0.5), (0.5, 0.5), (1, 0.5), (1.5, 1), (2.5, 0.5)),
        ((0, 1), (1, 0.5), (1.5, 0.5), (2, 0.5), (2.5, 0.5)),
        ((0, 0.75), (0.75, 0.25), (1, 0.5), (1.5, 0.5), (2, 0.5), (2.5, 0.5)),
        ((0, 1), (1, 0.5), (1.5, 1), (2.5, 0.5)),
    ),
    "waltz": (
        ((0, 1), (1, 1), (2, 1)),
        ((0, 2), (2, 1)),
        ((0, 1.5), (1.5, 0.5), (2, 1)),
        ((0, 1), (1, 0.5), (1.5, 0.5), (2, 1)),
    ),
}

#: Contours in scale steps from the first note; motifs take one and stretch it to their note count.
CONTOURS = (
    (0, 1, 2, 4, 3, 2),
    (0, 2, 1, 0, -1, 0),
    (0, -1, 0, 2, 4, 3),
    (0, 2, 4, 3, 2, 1),
    (0, 1, 2, 1, -1, 0),
    (0, 3, 2, 1, 2, 0),
    (0, 4, 3, 2, 1, 2),
    (0, -2, -1, 0, 1, 2),
    (0, 1, -1, 0, 2, 1),
)
#: Height of each bar of a phrase in scale steps; closed phrases climb higher before they settle.
PHRASE_LINES = {
    False: ((0, 1, 2, 0), (0, -1, 1, 1), (0, 2, 1, 0)),
    True: ((0, 2, 3, 0), (0, 1, 4, 1), (0, -1, 3, 0)),
}
SENTENCES = (("a", "a", "b"), ("a", "b", "a"), ("a", "a", "a"))


@dataclass(frozen=True)
class Motif:
    """Two rhythm cells with their contours, and how the phrase alternates them before its cadence."""

    a: Cell
    b: Cell
    contour_a: tuple[int, ...]
    contour_b: tuple[int, ...]
    sentence: tuple[str, str, str]


def _contour(rng: np.random.Generator, count: int) -> tuple[int, ...]:
    shape = CONTOURS[int(rng.integers(len(CONTOURS)))]
    return tuple(shape[i % len(shape)] for i in range(count))


def make_motif(rng: np.random.Generator, feel: str) -> Motif:
    cells = RHYTHMS[feel]
    first, second = rng.choice(len(cells), size=2, replace=False)
    a, b = cells[int(first)], cells[int(second)]
    sentence = SENTENCES[int(rng.integers(len(SENTENCES)))]
    return Motif(a, b, _contour(rng, len(a)), _contour(rng, len(b)), (sentence[0], sentence[1], sentence[2]))


def develop_motif(rng: np.random.Generator, motif: Motif, feel: str) -> Motif:
    """A related theme for the contrasting section: the inverted contour over a new answer rhythm."""
    cells = [c for c in RHYTHMS[feel] if c != motif.a] or list(RHYTHMS[feel])
    a = cells[int(rng.integers(len(cells)))]
    inverted = tuple(-s for s in motif.contour_a)
    return Motif(
        a,
        motif.a,
        tuple(inverted[i % len(inverted)] for i in range(len(a))),
        motif.contour_a,
        ("a", "a", "b"),
    )


@dataclass(frozen=True)
class _Slot:
    start: float
    dur: float
    weight: float
    target: float
    step: int | None
    cadence: bool


def _metric_weight(position: float, beats: float) -> float:
    if position == 0:
        return 3.0
    if beats == 3 and position == 1.5:
        return 2.0
    if position == beats / 2:
        return 2.0
    return 1.0 if position == int(position) else 0.4


def _cadence_cell(motif: Motif, beats: float, closed: bool) -> Cell:
    """The phrase ending: a short lead-in taken from the motif, then a held note and room to breathe."""
    if closed:
        return ((0, beats - 0.5),) if beats == 3 else ((0, 1), (1, 2.25))
    lead = tuple(n for n in motif.a if n[0] < 1.0 and n[0] + n[1] <= 1.0)
    return (*lead, (1.0 if lead else 0.0, beats - (1.75 if lead else 0.75)))


def write_phrase(
    rng: np.random.Generator,
    motif: Motif,
    spans: list[ChordSpan],
    *,
    beats: float,
    bars: int,
    tonic: int,
    scale: str,
    low: int,
    high: int,
    lift: int,
    closed: bool,
    pentatonic: bool = False,
) -> list[Note]:
    """Writes one phrase starting at beat 0 over `spans` (also relative to the phrase start).

    `lift` raises the whole line by scale steps; `closed` phrases end on the tonic triad's stable tones.
    """
    line = PHRASE_LINES[closed][int(rng.integers(3))]
    slots: list[_Slot] = []
    for bar in range(bars):
        last = bar == bars - 1 and bars > 1
        kind = motif.sentence[bar % 3] if not last else "c"
        cell = motif.a if kind == "a" else motif.b
        contour = motif.contour_a if kind == "a" else motif.contour_b
        if last:
            cell, contour = _cadence_cell(motif, beats, closed), motif.contour_a
        base = line[bar % 4] + lift
        previous = None
        for i, (onset, dur) in enumerate(cell):
            step = contour[i % len(contour)]
            slots.append(
                _Slot(
                    bar * beats + onset,
                    dur,
                    _metric_weight(onset, beats) + 0.8 * dur,
                    base + (step if not last else 1 - i),
                    None if previous is None or last else step - previous,
                    last and i == len(cell) - 1,
                )
            )
            previous = step
    pitches = _solve(rng, slots, spans, tonic, scale, low, high, closed, pentatonic)
    notes: list[Note] = []
    for i, (slot, pitch) in enumerate(zip(slots, pitches, strict=True)):
        # Singers and wind players separate repeated notes and breathe at the end of phrases.
        repeated = i + 1 < len(pitches) and pitches[i + 1] == pitch
        dur = slot.dur * (0.85 if repeated else 0.97)
        accent = 10 if slot.weight >= 3 else 4 if slot.weight >= 2 else 0
        arch = 8 * np.sin(np.pi * min(1.0, slot.start / (beats * bars) * 1.2))
        notes.append(Note(slot.start, dur, pitch, int(78 + accent + arch)))
    return notes


def _solve(
    rng: np.random.Generator,
    slots: list[_Slot],
    spans: list[ChordSpan],
    tonic: int,
    scale: str,
    low: int,
    high: int,
    closed: bool,
    pentatonic: bool,
) -> list[int]:
    home = scale_pcs(tonic, scale)
    # The melody starts around the tonic nearest to the middle of the register, with room to climb above it.
    middle = (low + high) / 2 - 1
    tonics = [p for p in range(low, high - 6) if p % 12 == tonic] or [nearest(tonic, middle)]
    root = min(tonics, key=lambda p: (abs(p - middle), -p))
    avoid = {home[3], home[6] if home[2] == (tonic + 4) % 12 else home[5]} if pentatonic else set()
    candidates: list[list[int]] = []
    local: list[list[float]] = []
    degrees: list[dict[int, int]] = []
    tones: list[tuple[int, ...]] = []
    for slot in slots:
        span = next((s for s in spans if slot.start < s.end - 1e-6), spans[-1])
        rungs = ladder(chord_scale(span.chord, tonic, scale), low - 7, high + 7)
        anchor = min(range(len(rungs)), key=lambda i: abs(rungs[i] - root))
        index = {p: i - anchor for i, p in enumerate(rungs) if low <= p <= high}
        chord_pcs = span.chord.pcs
        costs = []
        for pitch, degree in index.items():
            pc = pitch % 12
            cost = 0.9 * abs(degree - slot.target) + float(rng.random()) * 0.3
            if pc not in chord_pcs:
                cost += 0.8 * slot.weight
                if (pc - 1) % 12 in chord_pcs:
                    cost += 0.8 * slot.weight  # A semitone above a chord tone grates when held.
                elif (pc + 1) % 12 in chord_pcs:
                    cost += 0.35 * slot.weight
                if pc in avoid:
                    cost += 2.0
            elif pc not in (*chord_pcs[:3],):
                cost += 0.25 * slot.weight
            if slot.cadence:
                goal = (home[0], home[2]) if closed else (home[1], home[4], home[6])
                cost += 0.0 if pc in goal else 3.0
                cost += 0.0 if pc in chord_pcs else 6.0
            costs.append(cost)
        candidates.append(list(index))
        local.append(costs)
        degrees.append(index)
        tones.append(chord_pcs)

    best = [local[0]]
    back: list[list[int]] = []
    for n in range(1, len(slots)):
        row: list[float] = []
        links: list[int] = []
        for j, pitch in enumerate(candidates[n]):
            options = []
            for i, before in enumerate(candidates[n - 1]):
                move = degrees[n][pitch] - degrees[n - 1][before]
                cost = best[-1][i]
                step = slots[n].step
                if step is not None:
                    cost += 1.1 * abs(move - step)
                    if move == 0:
                        cost += 3.0 if step != 0 else 0.8
                elif move == 0:
                    cost += 1.0
                cost += (
                    0.35 * max(0, abs(move) - 1)
                    + 1.2 * max(0, abs(move) - 4)
                    + (4.0 if abs(pitch - before) in (6, 11) else 0.0)
                )
                if before % 12 not in tones[n - 1] and abs(move) > 1:
                    cost += 3.0
                options.append(cost)
            choice = int(np.argmin(options))
            row.append(options[choice] + local[n][j])
            links.append(choice)
        best.append(row)
        back.append(links)
    j = int(np.argmin(best[-1]))
    path = [candidates[-1][j]]
    for n in range(len(slots) - 1, 0, -1):
        j = back[n - 1][j]
        path.append(candidates[n - 1][j])
    return path[::-1]


def ornament(
    rng: np.random.Generator, notes: list[Note], spans: list[ChordSpan], tonic: int, scale: str, amount: float
) -> list[Note]:
    """Varies a restated phrase: passing notes fill thirds and long notes get a turn before moving on."""
    out: list[Note] = []
    for i, note in enumerate(notes):
        following = notes[i + 1] if i + 1 < len(notes) else None
        if following is not None and note.dur >= 0.9 and rng.random() < amount:
            span = next((s for s in spans if note.start + note.dur - 0.5 < s.end - 1e-6), spans[-1])
            rungs = ladder(chord_scale(span.chord, tonic, scale), note.pitch - 5, note.pitch + 5)
            between = [
                p
                for p in rungs
                if min(note.pitch, following.pitch) < p < max(note.pitch, following.pitch)
                and abs(p - following.pitch) <= 2
            ]
            above = [p for p in rungs if p > note.pitch]
            extra = between[0] if between else above[0] if above and note.pitch == following.pitch else None
            contiguous = following.start - (note.start + note.dur) < 0.3
            if extra is not None and contiguous:
                cut = following.start - 0.5
                out.append(Note(note.start, cut - note.start, note.pitch, note.vel))
                out.append(Note(cut, 0.48, extra, note.vel - 10))
                continue
        out.append(note)
    return out


def counter_line(
    melody: list[Note],
    spans: list[ChordSpan],
    *,
    tonic: int,
    scale: str,
    low: int,
    high: int,
) -> list[Note]:
    """A slow second voice: chord tones that move by step, against the melody and never doubling it."""
    out: list[Note] = []
    previous = (low + high) // 2
    previous_top: int | None = None
    for span in spans:
        length = span.end - span.start
        halves = 2 if length >= 3 else 1
        chord_pcs = span.chord.pcs
        for half in range(halves):
            start = span.start + half * length / halves
            top = next((n.pitch for n in melody if n.start <= start < n.start + n.dur + 0.5), None)
            passing = [
                pc
                for pc in chord_scale(span.chord, tonic, scale)
                if pc in chord_pcs or not {(pc - 1) % 12, (pc + 1) % 12} & set(chord_pcs)
            ]
            options = ladder(chord_pcs if half == 0 else tuple(passing), low, high)
            if not options:
                continue

            on_chord = half == 0
            costs = [
                _counter_cost(
                    p, previous, top, previous_top, (low + high) / 2, on_chord or p % 12 in chord_pcs
                )
                for p in options
            ]
            choice = options[int(np.argmin(costs))]
            out.append(Note(start, length / halves * 0.98, choice, 66))
            previous, previous_top = choice, top
    return out


def _counter_cost(
    pitch: int, before: int, top: int | None, previous_top: int | None, centre: float, chord_tone: bool
) -> float:
    value = abs(pitch - before) * 0.8 + (2.0 if pitch == before else 0.0) + 0.12 * abs(pitch - centre)
    if not chord_tone:
        value += 0.0 if abs(pitch - before) <= 2 else 6.0
    if top is not None:
        gap = abs(top - pitch) % 12
        value += {0: 3.0, 1: 8.0, 2: 4.0, 6: 3.0, 10: 2.0, 11: 5.0}.get(gap, 0.0)
        # Contrary motion keeps the two lines independent.
        if previous_top is not None and (top - previous_top) * (pitch - before) > 0:
            value += 1.0
    return value
