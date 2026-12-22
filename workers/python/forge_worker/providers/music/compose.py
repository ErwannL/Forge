"""Turns a style and the user settings into a complete arranged score."""

from __future__ import annotations

from dataclasses import dataclass
from zlib import crc32

import numpy as np

from . import accomp, drums, melody
from .catalogue import STYLES
from .form import RITARDANDO, fit_frame, plan_sections
from .harmony import plan_chords
from .score import ChordSpan, Note, Section, Song, Track
from .styles import Layer, Style
from .theory import KEYS, ladder, nearest, scale_pcs

#: mood -> (tempo factor, energy shift)
MOODS: dict[str, tuple[float, float]] = {
    "auto": (1.0, 0.0),
    "heroic": (1.03, 0.08),
    "happy": (1.08, 0.04),
    "calm": (0.9, -0.1),
    "melancholic": (0.88, -0.06),
    "mysterious": (0.93, -0.05),
    "tense": (1.06, 0.08),
}
_STRUMMED = frozenset({24, 25, 26, 27, 46})
_BOWED_OR_BLOWN = frozenset({17, 21, 31, 41, 51})


@dataclass(frozen=True)
class Brief:
    style: str
    mood: str
    duration: float
    tempo: int
    key: str
    scale: str
    intensity: int
    loop: bool
    melody: bool
    seed: int


def _rng(brief: Brief, topic: str) -> np.random.Generator:
    """Independent streams, so that changing one layer does not reshuffle the others."""
    return np.random.default_rng([brief.seed, crc32(brief.style.encode()), crc32(topic.encode())])


def compose(brief: Brief) -> Song:
    style = STYLES[brief.style]
    pace, lift = MOODS[brief.mood]
    scale = style.scales[brief.mood] if brief.scale == "auto" else brief.scale
    frame = fit_frame(style, brief.duration, brief.tempo, brief.loop, pace)
    boost = style.energy + lift + (brief.intensity - 60) / 220
    sections = plan_sections(frame.bars, brief.loop, boost)
    tonic = int(_rng(brief, "key").integers(12)) if brief.key == "auto" else KEYS.index(brief.key)
    beats = float(style.beats)
    spans = plan_chords(
        _rng(brief, "harmony"),
        sections,
        family=style.family,
        scale=scale,
        tonic=tonic,
        colour=style.colour,
        beats=beats,
        loop=brief.loop,
    )
    tempo_map = [(0.0, frame.bpm)]
    if style.ritardando and not brief.loop and frame.bars >= 6:
        for i, factor in enumerate(RITARDANDO):
            tempo_map.append(((frame.bars - 2 + i) * beats, frame.bpm * factor))
    song = Song(
        bpm=frame.bpm,
        beats_per_bar=beats,
        bars=frame.bars,
        key=tonic,
        scale=scale,
        loop=brief.loop,
        sections=sections,
        spans=spans,
        tracks=[],
        tempo_map=tempo_map,
        final_hold=max(0.0, frame.tail - 2.5) * frame.bpm / 60,
    )
    themes = _Themes(brief, style, song)
    for layer in style.layers:
        if layer.stem == "melody" and not brief.melody:
            continue
        sound = layer.sounds[int(_rng(brief, "sound" + layer.name).integers(len(layer.sounds)))]
        track = Track(
            name=layer.name,
            stem=layer.stem,
            program=sound.program,
            bank=sound.bank,
            patch=sound.patch,
            drums=layer.role == "drums",
            pan=layer.pan,
            reverb=layer.reverb,
        )
        for section in sections:
            if section.letter not in layer.on:
                continue
            notes = _write_layer(_rng(brief, layer.name), layer, style, song, section, themes)
            track.notes += [n for n in notes if _admitted(layer, section, n.start, beats)]
        if layer.role == "drums":
            track.notes = [
                n
                for n in drums.write_drums(
                    _rng(brief, "drums"),
                    style.groove,
                    sections,
                    beats,
                    loop=brief.loop,
                    crashes=style.crashes,
                )
                if _drums_admitted(layer, sections, n.start, beats)
            ]
        if not track.notes:
            continue
        if not brief.loop and layer.role not in ("drums", "lead", "double", "solo"):
            _hold_final_chord(track, song, layer)
        _shape_velocity(track, song, layer)
        _perform(_rng(brief, "touch" + layer.name), track, layer, style, song)
        song.tracks.append(track)
    if style.transitions:
        effects = _transitions(song, style)
        if effects.notes:
            song.tracks.append(effects)
    kicks = {drums.LANES["kick"]}
    for track in song.tracks:
        if track.drums:
            song.kicks = sorted({n.start for n in track.notes if n.pitch in kicks and n.vel > 50})
    return song


def _admitted(layer: Layer, section: Section, start: float, beats: float) -> bool:
    """Layers enter progressively: the second half of a section is a little fuller than the first."""
    middle = (section.first_bar + section.bars / 2) * beats
    grow = 0.12 if section.letter in "IA" and start >= middle - 1e-6 else 0.0
    return section.energy + grow >= layer.floor


def _drums_admitted(layer: Layer, sections: list[Section], start: float, beats: float) -> bool:
    current = next(s for s in reversed(sections) if start >= s.first_bar * beats - 1e-6)
    return _admitted(layer, current, start, beats)


class _Themes:
    """Melodic material of the song, cached so that a returning section brings back its tune."""

    def __init__(self, brief: Brief, style: Style, song: Song) -> None:
        self._brief = brief
        self._style = style
        self._song = song
        rng = _rng(brief, "motif")
        self._main = melody.make_motif(rng, style.feel)
        self._second = melody.develop_motif(rng, self._main, style.feel)
        slow = "waltz" if style.beats == 3 else "long"
        self._bridge = melody.make_motif(rng, slow)
        self._cache: dict[tuple[str, int, int, int, int], list[Note]] = {}

    def lead(self, section: Section, low: int, high: int) -> list[Note]:
        """The tune of one section, in absolute time."""
        style, song = self._style, self._song
        beats = song.beats_per_bar
        letter = "A" if section.letter in "IO" else section.letter
        motif = {"A": self._main, "B": self._second, "C": self._bridge}[letter]
        lift = {"A": 0, "B": 2, "C": 1}[letter]
        notes: list[Note] = []
        for phrase, first in enumerate(range(0, section.bars, 4)):
            bars = min(4, section.bars - first)
            begin = (section.first_bar + first) * beats
            end = begin + bars * beats
            closed = first + bars >= section.bars or phrase % 2 == 1
            key = (letter, phrase % 2, bars, low, high)
            # Sections of the same letter share chords except at song ends, so the final phrase is rewritten.
            final = not song.loop and section is song.sections[-1] and first + bars >= section.bars
            tune = None if final else self._cache.get(key)
            if tune is None:
                tune = melody.write_phrase(
                    _rng(self._brief, f"phrase{letter}{phrase % 2}"),
                    motif,
                    [
                        ChordSpan(s.start - begin, s.end - begin, s.chord)
                        for s in song.spans
                        if begin - 1e-6 <= s.start < end - 1e-6
                    ],
                    beats=beats,
                    bars=bars,
                    tonic=song.key,
                    scale=song.scale,
                    low=low,
                    high=high,
                    lift=lift,
                    closed=closed,
                    pentatonic=style.pentatonic,
                )
                if not final:
                    self._cache[key] = tune
            placed = [Note(n.start + begin, n.dur, n.pitch, n.vel) for n in tune]
            if section.take or phrase >= 2:
                amount = min(0.6, 0.25 + 0.15 * section.take)
                rng = _rng(self._brief, f"ornament{section.first_bar}{phrase}")
                placed = melody.ornament(rng, placed, song.spans, song.key, song.scale, amount)
            if final:
                placed = self._land(placed, low, high)
            notes += placed
        if section.letter == "I":
            # The introduction only hints at the tune, once the accompaniment is settled.
            hint = (section.first_bar + section.bars / 2) * beats
            notes = [n for n in notes if n.start >= hint]
        return notes

    def solo(self, rng: np.random.Generator, section: Section, low: int, high: int) -> list[Note]:
        """An improvised chorus: a new idea every two bars."""
        song, beats = self._song, self._song.beats_per_bar
        notes: list[Note] = []
        for first in range(0, section.bars, 2):
            bars = min(2, section.bars - first)
            begin = (section.first_bar + first) * beats
            spans = [
                ChordSpan(s.start - begin, s.end - begin, s.chord)
                for s in song.spans
                if begin - 1e-6 <= s.start < begin + bars * beats - 1e-6
            ]
            idea = melody.make_motif(rng, "swing")
            tune = melody.write_phrase(
                rng, idea, spans, beats=beats, bars=bars, tonic=song.key, scale=song.scale,
                low=low, high=high, lift=int(rng.integers(0, 5)), closed=first % 4 == 2,
            )  # fmt: skip
            notes += [Note(n.start + begin, n.dur, n.pitch, n.vel) for n in tune]
        return notes

    def _land(self, notes: list[Note], low: int, high: int) -> list[Note]:
        """Final bar: one long tonic instead of the usual phrase ending."""
        song = self._song
        start = (song.bars - 1) * song.beats_per_bar
        kept = [n for n in notes if n.start < start - 1e-6]
        near = kept[-1].pitch if kept else (low + high) / 2
        kept.append(
            Note(start, song.beats_per_bar + 1 + song.final_hold, nearest(song.key, near, low, high), 88)
        )
        return kept


def _write_layer(
    rng: np.random.Generator, layer: Layer, style: Style, song: Song, section: Section, themes: _Themes
) -> list[Note]:
    beats = song.beats_per_bar
    begin, end = section.first_bar * beats, (section.first_bar + section.bars) * beats
    spans = [s for s in song.spans if begin - 1e-6 <= s.start < end - 1e-6]
    low, high = layer.low, layer.high
    match layer.role:
        case "lead":
            return themes.lead(section, low, high)
        case "solo":
            return themes.solo(rng, section, low, high)
        case "double":
            return _double(themes.lead(section, *_lead_range(style, section)), layer, song)
        case "counter":
            tune = themes.lead(section, *_lead_range(style, section))
            return melody.counter_line(tune, spans, tonic=song.key, scale=song.scale, low=low, high=high)
        case "bass":
            return accomp.bass_line(
                rng, layer.pattern, song.spans, section, beats, low, high, song.key, song.scale
            )
        case "pad":
            return accomp.sustain(accomp.voicings(spans, low, high, layer.voices), end)
        case "comp":
            chords = accomp.voicings(spans, low, high, layer.voices)
            return accomp.hits(rng, layer.pattern, chords, section, beats)
        case "arp":
            chords = accomp.voicings(spans, low, high, 3)
            gate = 0.75 if layer.pattern.startswith("ostinato") else 1.6 if not layer.sounds[0].patch else 0.9
            return accomp.arpeggio(rng, layer.pattern, chords, section, beats, low, high, gate=gate)
        case "broken":
            chords = accomp.voicings(spans, low + 12, high, 3)
            return accomp.broken_piano(chords, section, beats, low, high)
        case "sparkle":
            chords = accomp.voicings(spans, 55, 76, 3)
            return accomp.sparkle(rng, chords, section, beats, low, high, 0.6 + section.energy)
        case "timpani":
            return _timpani(spans, section, beats, low, high)
        case "taiko":
            return _taiko(section, beats, low, high)
        case "drone":
            return _drone(song, section, low, high)
        case "cluster":
            return _cluster(rng, song, section, low, high)
    return []


def _lead_range(style: Style, section: Section) -> tuple[int, int]:
    leads = [x for x in style.layers if x.role == "lead"]
    current = next((x for x in leads if section.letter in x.on), leads[0])
    return current.low, current.high


def _double(tune: list[Note], layer: Layer, song: Song) -> list[Note]:
    """Doubles the tune in another octave, or in diatonic thirds/sixths below when `pattern` is "thirds"."""
    if layer.pattern == "thirds":
        out = []
        for note in tune:
            span = song.span_at(note.start)
            rungs = [p for p in ladder(scale_pcs(song.key, song.scale), layer.low, note.pitch - 3)]
            inside = [p for p in rungs if p % 12 in span.chord.pcs and note.pitch - p <= 9]
            near = [p for p in rungs if note.pitch - p <= 4]
            choice = inside or near
            if choice:
                out.append(Note(note.start, note.dur, choice[-1], note.vel - 8))
        return out
    shifts = (0, -12, 12, -24, 24)

    def misfit(shift: int) -> int:
        return sum(1 for n in tune if not layer.low <= n.pitch + shift <= layer.high)

    shift = min(shifts, key=misfit)
    return [Note(n.start, n.dur, n.pitch + shift, n.vel - 6) for n in tune]


def _timpani(spans: list[ChordSpan], section: Section, beats: float, low: int, high: int) -> list[Note]:
    notes: list[Note] = []
    for bar in range(section.bars):
        start = (section.first_bar + bar) * beats
        chord = next(s for s in spans if start < s.end - 1e-6).chord
        root, fifth = nearest(chord.root, low + 5, low, high), nearest(chord.fifth, low + 5, low, high)
        notes.append(Note(start, 1.5, root, 96 if bar % 4 == 0 else 80))
        if bar % 2 == 1:
            notes += [Note(start + beats - 1, 0.5, fifth, 76), Note(start + beats - 0.5, 0.5, root, 84)]
        if bar == section.bars - 1 and section.energy > 0.6:
            notes = [n for n in notes if n.start < start + beats - 1.01]
            roll = 8
            notes += [
                Note(start + beats - 1 + i / roll, 0.2, root, 50 + 6 * i) for i in range(roll)
            ]  # Roll into the next section.
    return notes


_TAIKO = ("9..5..7.5.7.8.5.", "9..5..7.9..5.788")
_FRAME = ("9..4.57..4.5", "9..4.57.67.6")


def _taiko(section: Section, beats: float, low: int, high: int) -> list[Note]:
    notes: list[Note] = []
    grids = _FRAME if beats == 3 else _TAIKO
    for bar in range(section.bars):
        grid = grids[1 if bar % 4 == 3 else 0]
        for i, mark in enumerate(grid):
            if mark == ".":
                continue
            value = int(mark)
            if section.energy < 0.6 and value < 6:
                continue
            pitch = low if value >= 8 else (low + high) // 2 if value >= 7 else high
            notes.append(Note((section.first_bar + bar) * beats + i * 0.25, 0.8, pitch, 20 + value * 11))
    return notes


def _drone(song: Song, section: Section, low: int, high: int) -> list[Note]:
    root = nearest(song.key, low + 7, low, high)
    beats = song.beats_per_bar
    notes = []
    for bar in range(0, section.bars, 4):
        length = min(4, section.bars - bar) * beats
        start = (section.first_bar + bar) * beats
        notes.append(Note(start, length, root, 80))
        if section.letter != "I":
            notes.append(Note(start, length, root + 7 if bar % 8 == 0 else root + 6, 58))
    return notes


def _cluster(rng: np.random.Generator, song: Song, section: Section, low: int, high: int) -> list[Note]:
    """Adjacent semitones that swell and vanish: the classic dread gesture."""
    beats = song.beats_per_bar
    notes: list[Note] = []
    for bar in range(1, section.bars, 4):
        base = nearest(song.key + 1, float(rng.integers(low, high - 2)), low, high - 3)
        start = (section.first_bar + bar) * beats
        for i, interval in enumerate((0, 1, 2)):
            length = 2 * beats - i * 0.5
            notes.append(Note(start + i * 0.5, length, base + interval, 60))
    return notes


def _hold_final_chord(track: Track, song: Song, layer: Layer) -> None:
    """Replaces the figure of the last bar by a held chord (or root) that rings into the tail."""
    start = (song.bars - 1) * song.beats_per_bar
    if not any(n.start >= start - 1e-6 for n in track.notes) or song.bars < 3:
        return
    tail = [n for n in track.notes if n.start >= start - 1e-6]
    track.notes = [n for n in track.notes if n.start < start - 1e-6]
    if layer.role in ("timpani", "taiko"):
        track.notes += [Note(start, 3, tail[0].pitch, 110)]
        return
    length = song.beats_per_bar + song.final_hold + (0.5 if layer.role == "comp" else 1.0)
    if layer.role in ("bass", "drone"):
        track.notes.append(Note(start, length, tail[0].pitch, 90))
        return
    chord = song.spans[-1].chord
    fitted = sorted({nearest(pc, tail[0].pitch, layer.low, layer.high + 12) for pc in chord.pcs[:3]})
    count = 1 if layer.role in ("counter", "sparkle") else 3
    for i, pitch in enumerate(fitted[:count]):
        spread = 0.12 * i if layer.role in ("arp", "broken") else 0.0
        track.notes.append(Note(start + spread, length - spread, pitch, 78))


def _shape_velocity(track: Track, song: Song, layer: Layer) -> None:
    """Section energy drives dynamics, both in velocities and in the expression curve."""
    beats = song.beats_per_bar
    for section in song.sections:
        begin, end = section.first_bar * beats, (section.first_bar + section.bars) * beats
        gain = 0.78 + 0.32 * section.energy
        for note in track.notes:
            if begin - 1e-6 <= note.start < end - 1e-6:
                rise = 0.06 * (note.start - begin) / (end - begin) if section.letter in "IA" else 0.0
                note.vel = int(np.clip(note.vel * (gain + rise) + layer.touch, 12, 124))
        base = 54 + 46 * section.energy
        steps = int((end - begin) * 2)
        for i in range(steps):
            beat = begin + i / 2
            phase = (i / 2) / (4 * beats) % 1.0
            swell = 16 * np.sin(np.pi * phase) if layer.role == "pad" else 9 * np.sin(np.pi * phase)
            if layer.role == "cluster":
                local = ((i / 2) - beats) % (4 * beats) / (2 * beats)
                swell = 45 * np.sin(np.pi * local) - 25 if local < 1 else -30
            track.expression.append((beat, int(np.clip(base + swell, 15, 124))))
    if layer.role in ("lead", "double", "counter") and track.bank in _BOWED_OR_BLOWN:
        _breathe(track)


def _breathe(track: Track) -> None:
    """Long wind and string notes swell after the attack and relax before the next one."""
    curve = track.expression
    for note in track.notes:
        if note.dur < 1.4:
            continue
        for i, (beat, value) in enumerate(curve):
            position = (beat - note.start) / note.dur
            if 0 <= position < 1:
                bend = 14 * np.sin(np.pi * min(1.0, position * 1.15)) - 6
                curve[i] = (beat, int(np.clip(value + bend, 15, 126)))


def warp_swing(beat: float, unit: float, ratio: float) -> float:
    """Moves off-beats: `ratio` 0.5 is straight, 0.667 a triplet shuffle. Continuous and monotonic."""
    if ratio == 0.5:
        return beat
    pair = 2 * unit
    index, phase = divmod(beat, pair)
    if phase < unit:
        phase *= 2 * ratio
    else:
        phase = pair * ratio + (phase - unit) * 2 * (1 - ratio)
    return index * pair + phase


def _perform(rng: np.random.Generator, track: Track, layer: Layer, style: Style, song: Song) -> None:
    """Swing, strums, and small random deviations in time and velocity."""
    per_second = song.bpm / 60
    amount = style.humanize * per_second
    lag = {"bass": 0.35, "lead": 0.5, "solo": 0.8}.get(layer.role, 0.0) * amount
    tightness = 0.45 if track.drums or layer.role == "bass" else 1.0
    chords: dict[float, list[Note]] = {}
    for note in track.notes:
        chords.setdefault(round(note.start, 3), []).append(note)
    strum = 0.0
    if layer.role in ("comp", "arp") and not track.patch and track.program in _STRUMMED:
        strum = 0.011 * per_second
    elif layer.role == "comp" and style.humanize > 0.005:
        strum = 0.004 * per_second
    total = song.total_beats
    out: list[Note] = []
    for start, group in sorted(chords.items()):
        jitter = float(np.clip(rng.normal(0, amount * tightness), -2 * amount, 2 * amount)) + lag
        for i, note in enumerate(sorted(group, key=lambda n: n.pitch)):
            begin = warp_swing(note.start, *style.swing)
            end = warp_swing(note.start + note.dur, *style.swing)
            begin = begin + jitter + i * strum
            if start < 1e-6 or not song.loop:
                begin = max(0.0, begin)
            if song.loop:
                begin = min(begin, total - 0.01)
            vel = note.vel + float(rng.normal(0, 3.5 if style.humanize else 0))
            out.append(Note(begin, max(0.06, end - begin), note.pitch, int(np.clip(vel, 8, 127))))
    track.notes = out


#: Pitches of the transition track, understood by the effects synth.
FX_RISER, FX_IMPACT = 60, 36


def _transitions(song: Song, style: Style) -> Track:
    """Risers into the high-energy sections and an impact on their downbeat."""
    track = Track("Transitions", "texture", 119, 0, "fx-" + style.transitions, reverb=0.4)
    beats = song.beats_per_bar
    sections = song.sections
    for i, section in enumerate(sections):
        before = sections[i - 1] if i else sections[-1] if song.loop else None
        if section.letter != "B" or before is None or section.energy < 0.6:
            continue
        start = section.first_bar * beats
        length = min(2, before.bars) * beats
        track.notes += [
            Note(start - length, length, FX_RISER, 70 + int(30 * section.energy)),
            Note(start, 4, FX_IMPACT, 80 + int(30 * section.energy)),
        ]
    return track
