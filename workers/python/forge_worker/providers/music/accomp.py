"""Accompaniment: bass lines, chord figures, arpeggios and ostinatos, all driven by the chord spans."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .score import ChordSpan, Note, Section
from .theory import Chord, chord_scale, ladder, nearest, voice_chord

#: (onset, duration, function, velocity). R root, F fifth, O octave, T third, A approach to the next chord.
BassCell = tuple[tuple[float, float, str, int], ...]

BASS: dict[str, tuple[BassCell, BassCell]] = {
    # Each pattern has a plain bar and a busier variation used on every fourth bar and at high energy.
    "long": (((0, 4, "R", 84),), ((0, 2, "R", 86), (2, 2, "R", 78))),
    "cinema": (
        ((0, 2.5, "R", 92), (2.5, 0.5, "R", 74), (3, 1, "F", 82)),
        ((0, 1.5, "R", 96), (1.5, 0.5, "R", 78), (2, 1, "O", 88), (3, 1, "A", 84)),
    ),
    "jig": (
        ((0, 1, "R", 92), (1.5, 1, "F", 80)),
        ((0, 1, "R", 94), (1.5, 0.5, "F", 80), (2, 0.5, "O", 78), (2.5, 0.5, "A", 84)),
    ),
    "lofi": (
        ((0, 1.6, "R", 94), (1.75, 0.6, "R", 78), (2.5, 1.2, "F", 84)),
        ((0, 1.6, "R", 94), (1.75, 0.6, "O", 74), (2.5, 0.9, "F", 86), (3.5, 0.45, "A", 80)),
    ),
    "chip": (
        (
            (0, 0.45, "R", 100), (0.5, 0.45, "O", 88), (1, 0.45, "R", 92), (1.5, 0.45, "O", 88),
            (2, 0.45, "R", 96), (2.5, 0.45, "O", 88), (3, 0.45, "F", 92), (3.5, 0.45, "O", 88),
        ),
        (
            (0, 0.45, "R", 100), (0.5, 0.45, "O", 88), (1, 0.45, "R", 92), (1.5, 0.45, "O", 88),
            (2, 0.45, "F", 96), (2.5, 0.45, "O", 88), (3, 0.45, "T", 94), (3.5, 0.45, "A", 94),
        ),
    ),
    "retro": (
        tuple((i * 0.5, 0.42, "R", 100 if i % 2 == 0 else 86) for i in range(8)),
        tuple((i * 0.5, 0.42, "RRORRRFA"[i], 100 if i % 2 == 0 else 88) for i in range(8)),
    ),
    "dnb": (
        ((0, 1.4, "R", 100), (1.5, 0.9, "R", 88), (2.5, 1.4, "F", 94)),
        ((0, 1.4, "R", 100), (1.5, 0.45, "O", 86), (2, 0.45, "R", 84), (2.5, 0.9, "T", 94),
         (3.5, 0.45, "A", 92)),
    ),
    "pop": (
        ((0, 1.4, "R", 94), (1.5, 0.45, "R", 82), (2, 1.4, "R", 88), (3.5, 0.45, "F", 80)),
        ((0, 1.4, "R", 96), (1.5, 0.45, "O", 84), (2, 0.95, "F", 88), (3, 0.45, "T", 84),
         (3.5, 0.45, "A", 86)),
    ),
    "march": (
        ((0, 0.9, "R", 92), (2, 0.9, "F", 84)),
        ((0, 0.9, "R", 94), (2, 0.9, "F", 84), (3, 0.9, "A", 82)),
    ),
}  # fmt: skip


def bass_line(
    rng: np.random.Generator,
    pattern: str,
    spans: list[ChordSpan],
    section: Section,
    beats: float,
    low: int,
    high: int,
    tonic: int,
    scale: str,
) -> list[Note]:
    """Notes for one section. `spans` covers the whole song so that approach notes know what comes next."""
    if pattern == "walk":
        return _walking(rng, spans, section, beats, low, high, tonic, scale)
    notes: list[Note] = []
    plain, busy = BASS[pattern]
    for bar in range(section.bars):
        start = (section.first_bar + bar) * beats
        cell = busy if bar % 4 == 3 or (section.energy > 0.8 and bar % 2 == 1) else plain
        for onset, dur, function, vel in cell:
            if onset >= beats:
                continue
            at = start + onset
            index = _span_index(spans, at)
            span = spans[index]
            following = spans[(index + 1) % len(spans)]
            dur = min(dur, start + beats - at)
            if function == "A" and following.chord.bass == span.chord.bass:
                function = "F"
            pitch = _bass_pitch(function, span.chord, following.chord, low, high, tonic, scale)
            notes.append(Note(at, dur, pitch, vel))
        # Two chords in the bar: the second one always gets its root.
        for span in spans:
            if start < span.start < start + beats and span.start == start + beats / 2:
                notes = [n for n in notes if not n.start <= span.start < n.start + n.dur or n.start < start]
                notes = [n for n in notes if abs(n.start - span.start) > 0.3 or n.start < start]
                root = nearest(span.chord.bass, low + 7, low, high)
                notes.append(Note(span.start, min(1.0, beats / 2), root, 88))
        if not any(abs(n.start - start) < 1e-6 for n in notes):
            root = nearest(spans[_span_index(spans, start)].chord.bass, low + 7, low, high)
            notes.append(Note(start, beats / 2 * 0.95, root, 92))
    return sorted(notes, key=lambda n: n.start)


def _span_index(spans: list[ChordSpan], beat: float) -> int:
    return next((i for i, s in enumerate(spans) if beat < s.end - 1e-6), len(spans) - 1)


def _bass_pitch(
    function: str, chord: Chord, following: Chord, low: int, high: int, tonic: int, scale: str
) -> int:
    root = nearest(chord.bass, low + 7, low, low + 14)
    if function == "R":
        return root
    if function == "O":
        return root + 12 if root + 12 <= high else root - 12 if root - 12 >= low else root
    if function == "F":
        above = nearest(chord.fifth, root + 5, low, high)
        return above
    if function == "T":
        return nearest(chord.third, root + 4, low, high)
    goal = nearest(following.bass, low + 7, low, low + 14)
    steps = [p for p in ladder(chord_scale(chord, tonic, scale), low, high) if 0 < abs(p - goal) <= 2]
    return min(steps, key=lambda p: abs(p - root)) if steps else max(low, goal - 1)


def _walking(
    rng: np.random.Generator,
    spans: list[ChordSpan],
    section: Section,
    beats: float,
    low: int,
    high: int,
    tonic: int,
    scale: str,
) -> list[Note]:
    """Four to the bar: root, scale or chord tones in one direction, chromatic or diatonic approach."""
    notes: list[Note] = []
    first, end = section.first_bar * beats, (section.first_bar + section.bars) * beats
    current: float = low + 8
    two_feel = section.energy < 0.45
    for index, span in enumerate(spans):
        if span.start < first - 1e-6 or span.start >= end - 1e-6:
            continue
        following = spans[(index + 1) % len(spans)].chord
        root = nearest(span.chord.bass, current, low, high)
        count = int(round(span.end - span.start))
        goal = nearest(following.bass, root, low, high)
        if two_feel:
            fifth = nearest(span.chord.fifth, root, low, high)
            notes.append(Note(span.start, min(1.9, count), root, 88))
            if count >= 4:
                notes.append(Note(span.start + 2, 1.9, fifth, 80))
            current = root
            continue
        line = [root]
        rungs = ladder(chord_scale(span.chord, tonic, scale), low, high)
        while len(line) < count - 1:
            aim = root + (goal - root) * len(line) / count
            direction = 1 if goal > root else -1 if goal < root else (1 if root < low + 10 else -1)
            options = [p for p in rungs if p != line[-1] and abs(p - line[-1]) <= 5 and p not in line]
            options = options or [p for p in rungs if p != line[-1]]
            strong = len(line) == 2
            line.append(
                min(
                    options,
                    key=lambda p: (
                        abs(p - aim - 2 * direction)
                        + (0 if p % 12 in span.chord.pcs else 2.5 if strong else 0.8)
                        + 1.2 * float(rng.random())
                    ),
                )
            )
        if count >= 2:
            approaches = [p for p in (goal - 1, goal + 1, goal + 2, goal - 2) if low <= p <= high]
            line.append(min(approaches, key=lambda p: abs(p - line[-1]) + 2 * (p == line[-1])))
        for i, pitch in enumerate(line):
            vel = 90 if i % 2 == 0 else 98
            notes.append(Note(span.start + i, 0.92, pitch, vel))
            if rng.random() < 0.08 * section.energy * 2:
                notes.append(Note(span.start + i + 0.5, 0.3, pitch, 54))
        current = line[-1]
    return notes


# --- Chord figures ----------------------------------------------------------------------------------------

#: (onset, duration, velocity) of whole-chord hits in a bar.
HITS: dict[str, tuple[tuple[tuple[float, float, int], ...], ...]] = {
    "pulse8": (tuple((i * 0.5, 0.46, 78 if i % 2 == 0 else 62) for i in range(8)),),
    "charleston": (
        ((0, 0.7, 74), (1.5, 0.35, 82)),
        ((1.5, 0.4, 80), (3.5, 0.4, 76)),
        ((0.5, 0.4, 72), (2, 0.8, 70)),
        ((1, 0.3, 72), (2.5, 0.4, 82)),
        ((0, 1.6, 68), (2.5, 0.35, 80)),
    ),
    "lofi": (
        ((0, 1.7, 80), (1.75, 0.6, 62), (2.5, 1.4, 72)),
        ((0, 2.4, 80), (2.5, 1.4, 68)),
        ((0, 1.4, 78), (1.5, 2.3, 70)),
    ),
    "jig": (((0.5, 0.35, 66), (1, 0.35, 74), (2, 0.35, 66), (2.5, 0.35, 74)),),
    "offbeat": (((0.5, 0.4, 76), (1.5, 0.4, 72), (2.5, 0.4, 76), (3.5, 0.4, 72)),),
    "brass": (
        ((0, 1.4, 92), (1.5, 0.4, 80), (2, 1.8, 90)),
        ((0, 1.4, 92), (1.5, 0.4, 80), (2, 0.9, 88), (3, 0.9, 94)),
    ),
    "retro": (((0, 1.4, 84), (1.5, 0.9, 78), (2.5, 1.4, 80)), ((0, 1.4, 84), (1.5, 2.4, 80))),
    "strum": (
        ((0, 0.9, 82), (1, 0.45, 64), (1.5, 0.45, 72), (2.5, 0.45, 72), (3, 0.45, 78), (3.5, 0.45, 62)),
    ),
}  # fmt: skip

#: Index sequences over a sorted chord ladder, with the step length in quarter notes.
ARPS: dict[str, tuple[float, tuple[tuple[int, ...], ...]]] = {
    "ostinato": (0.25, ((0, 2, 1, 2, 0, 2, 1, 2), (0, 1, 2, 1, 3, 1, 2, 1), (0, 0, 2, 0, 1, 0, 2, 0))),
    "ostinato8": (0.5, ((0, 0, 1, 0, 2, 0, 1, 0), (0, 1, 0, 2, 0, 1, 0, 2), (0, 2, 1, 2, 0, 2, 1, 2))),
    "up16": (0.25, ((0, 1, 2, 3, 4, 3, 2, 1), (0, 2, 1, 3, 2, 4, 3, 1), (0, 1, 2, 4, 3, 2, 1, 2))),
    "up8": (0.5, ((0, 1, 2, 3, 4, 3, 2, 1), (0, 2, 3, 4, 3, 2, 3, 1), (0, 2, 1, 3, 2, 4, 3, 2))),
    "chip": (0.125, ((0, 1, 2, 3), (0, 1, 2, 1), (3, 2, 1, 0))),
    "compound": (0.5, ((0, 2, 3, 4, 3, 2), (0, 1, 2, 3, 2, 1), (0, 2, 4, 3, 2, 1))),
    "slow": (1.0, ((0, 2, 4, 3), (4, 2, 3, 1), (0, 3, 2, 4))),
}


@dataclass(frozen=True)
class Voicing:
    span: ChordSpan
    pitches: tuple[int, ...]


def voicings(spans: list[ChordSpan], low: int, high: int, voices: int) -> list[Voicing]:
    """Voice-led chords for the whole song; identical symbols close together reuse their voicing."""
    out: list[Voicing] = []
    previous: tuple[int, ...] | None = None
    centre = (low + high) / 2
    for span in spans:
        previous = voice_chord(span.chord, previous, low, high, voices, centre)
        out.append(Voicing(span, previous))
    return out


def sustain(chords: list[Voicing], section_end: float) -> list[Note]:
    """Held chords; tones shared with the next chord are tied instead of struck again."""
    notes: list[Note] = []
    held: dict[int, Note] = {}
    for item in chords:
        current: dict[int, Note] = {}
        for pitch in item.pitches:
            tied = held.get(pitch)
            length = min(item.span.end, section_end) - item.span.start
            if tied is not None and tied.dur < 7.5:
                tied.dur += length
                current[pitch] = tied
            else:
                note = Note(item.span.start, length, pitch, 72)
                notes.append(note)
                current[pitch] = note
        held = current
    return notes


def hits(
    rng: np.random.Generator, pattern: str, chords: list[Voicing], section: Section, beats: float
) -> list[Note]:
    notes: list[Note] = []
    options = HITS[pattern]
    base = int(rng.integers(len(options)))
    for bar in range(section.bars):
        start = (section.first_bar + bar) * beats
        # Two-bar pattern, with a different answer; jazz comping changes all the time.
        choice = base + bar % 2 if pattern != "charleston" else int(rng.integers(len(options)))
        struck: set[float] = set()
        for onset, dur, vel in options[choice % len(options)]:
            if onset < beats:
                item = chords[_voicing_index(chords, start + onset)]
                length = min(dur, start + beats - (start + onset), max(0.25, item.span.end - start - onset))
                struck.add(start + onset)
                notes += [Note(start + onset, length, p, vel) for p in item.pitches]
        if pattern != "charleston" and pattern != "jig":
            for item in chords:
                inside = start < item.span.start < start + beats
                if inside and not any(abs(item.span.start - s) < 0.3 for s in struck):
                    length = min(1.0, item.span.end - item.span.start)
                    notes += [Note(item.span.start, length, p, 72) for p in item.pitches]
    return notes


def _voicing_index(chords: list[Voicing], beat: float) -> int:
    return next((i for i, c in enumerate(chords) if beat < c.span.end - 1e-6), len(chords) - 1)


def arpeggio(
    rng: np.random.Generator,
    pattern: str,
    chords: list[Voicing],
    section: Section,
    beats: float,
    low: int,
    high: int,
    *,
    gate: float = 0.9,
) -> list[Note]:
    step, shapes = ARPS[pattern]
    shape = shapes[int(rng.integers(len(shapes)))]
    notes: list[Note] = []
    count = int(round(section.bars * beats / step))
    begin = section.first_bar * beats
    per_beat = int(round(1 / step)) if step < 1 else 1
    if beats == 3:
        per_beat = max(1, int(round(1.5 / step)))
    for i in range(count):
        at = begin + i * step
        item = chords[_voicing_index(chords, at)]
        rungs = ladder(item.span.chord.pcs, item.pitches[0], high) or list(item.pitches)
        while len(rungs) < 5 and rungs[-1] + 12 <= high + 12:
            rungs.append(rungs[-min(3, len(rungs))] + 12)
        since = int(round((at - item.span.start) / step))
        pitch = rungs[min(shape[since % len(shape)], len(rungs) - 1)]
        accent = 14 if i % per_beat == 0 else 0
        notes.append(Note(at, step * gate, max(low, pitch), 66 + accent))
    return notes


def broken_piano(chords: list[Voicing], section: Section, beats: float, low: int, high: int) -> list[Note]:
    """Left hand of a ballad: root, fifth, octave, tenth, held by the pedal until the chord changes."""
    notes: list[Note] = []
    begin, end = section.first_bar * beats, (section.first_bar + section.bars) * beats
    for item in chords:
        if not begin - 1e-6 <= item.span.start < end - 1e-6:
            continue
        chord = item.span.chord
        root = nearest(chord.bass, low + 6, low, low + 12)
        fifth = nearest(chord.fifth, root + 7, root + 1, high)
        third = nearest(chord.third, root + 16, root + 12, high + 4)
        colour = nearest(chord.pcs[-1], root + 14, root + 11, high + 4)
        figure: tuple[int, ...] = (root, fifth, root + 12, third, colour, third, root + 12, fifth)
        if section.energy < 0.35:
            figure = (root, fifth, third)
        spacing = 0.5 if section.energy >= 0.35 else 1.0
        length = item.span.end - item.span.start
        for i in range(int(length / spacing)):
            if spacing == 1.0 and i >= len(figure):
                break
            at = item.span.start + i * spacing
            vel = 72 if i == 0 else 52 + (4 if i % 2 == 0 else 0)
            notes.append(Note(at, item.span.end - at, figure[i % len(figure)], vel))
    return _dedupe(notes)


def sparkle(
    rng: np.random.Generator,
    chords: list[Voicing],
    section: Section,
    beats: float,
    low: int,
    high: int,
    density: float,
) -> list[Note]:
    """Isolated high chord tones (bells, celesta, harp) placed off the strong beats."""
    notes: list[Note] = []
    begin = section.first_bar * beats
    at = begin + float(rng.choice([0.5, 1.0, 1.5]))
    end = begin + section.bars * beats
    previous = (low + high) / 2
    while at < end - 0.25:
        rungs = ladder(chords[_voicing_index(chords, at)].span.chord.pcs, low, high)
        pitch = min(rungs, key=lambda p: abs(p - previous - float(rng.normal(0, 6))))
        notes.append(Note(at, 1.5, pitch, int(rng.integers(48, 76))))
        if rng.random() < 0.4:
            later = min(rungs, key=lambda p: abs(p - pitch - 4) + 9 * (p == pitch))
            notes.append(Note(at + 0.5, 1.5, later, int(rng.integers(42, 60))))
        previous = pitch
        at += float(rng.choice([1.5, 2.0, 2.5, 3.0])) / max(0.25, density)
        at = round(at * 2) / 2
    return notes


def _dedupe(notes: list[Note]) -> list[Note]:
    """Shortens notes struck again at the same pitch, so that note-offs never cut the next note."""
    last: dict[int, Note] = {}
    for note in sorted(notes, key=lambda n: n.start):
        before = last.get(note.pitch)
        if before is not None and before.start + before.dur > note.start:
            before.dur = max(0.05, note.start - before.start - 0.02)
        last[note.pitch] = note
    return notes
