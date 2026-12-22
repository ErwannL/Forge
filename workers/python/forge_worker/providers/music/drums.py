"""Drum grooves written as step grids, with fills, ghost notes and section accents."""

from __future__ import annotations

import numpy as np

from .score import Note, Section

LANES = {
    "kick": 36, "snare": 38, "rim": 37, "clap": 39, "hat": 42, "pedal": 44, "open": 46, "ride": 51,
    "bell": 53, "crash": 49, "splash": 55, "low": 41, "mid": 45, "high": 48, "shaker": 70, "tamb": 54,
}  # fmt: skip
Grid = dict[str, str]

#: Four intensity levels per groove. A digit is a velocity (9 loudest); 16 steps make a bar of four quarter
#: notes, 12 steps a bar of three; longer strings span several bars.
GROOVES: dict[str, tuple[Grid, Grid, Grid, Grid]] = {
    "epic": (
        {},
        {"kick": "8...............", "snare": "............2.33"},
        {"kick": "9.......7.....6.", "snare": "2.3.3.2.3.2.3.44", "crash": "................"},
        {"kick": "9.....7.8...7...", "snare": "3.333.3.6.333444", "low": "....5.......5.6."},
    ),
    "tavern": (
        {"tamb": "....3.....3."},
        {"kick": "7.....5.....", "tamb": "....4.....4."},
        {"kick": "8.....6...4.", "tamb": "3.2.5.3.2.5.", "shaker": "4.2.3.4.2.3."},
        {"kick": "9.....7...6.", "tamb": "5.3.7.5.3.7.", "shaker": "5.3.4.5.3.4.", "clap": "......6....."},
    ),
    "lofi": (
        {"hat": "5...4...5...4...", "rim": "....5.......5..."},
        {"kick": "8......5..7.....", "snare": "....7.......7...", "hat": "5.4.5.3.5.4.5.3."},
        {
            "kick": "9......5..8.....9..4...5..8.....",
            "snare": "....8..1....8.1.....8..1.1..8..2",
            "hat": "6.4.6.4.6.436.4.6.4.6.4.6.4.6.44",
        },
        {
            "kick": "9......6..8..4..9..5...6..8.....",
            "snare": "....9..2.1..9.1.....9..2.1..9.22",
            "hat": "6.436.4.6.436.4.6.4.6.436.4.6.44",
            "open": "..............4...............5.",
        },
    ),
    "chip": (
        {"hat": "5...5...5...5..."},
        {"kick": "9.......8.......", "hat": "5.3.5.3.5.3.5.3.", "snare": "....7.......7..."},
        {
            "kick": "9.....7.8.....7.9.....7.8.7.....",
            "snare": "....8.......8.......8.......8..5",
            "hat": "6.3.6.3.6.3.6.3.6.3.6.3.6.3.6.33",
        },
        {
            "kick": "9..7..7.9.....7.9..7..7.9.7...7.",
            "snare": "....9.......9..4....9..4....9.55",
            "hat": "7.3.7.337.3.7.337.3.7.337.3.7.33",
            "open": "..6...6...6...6...6...6...6...6.",
        },
    ),
    "ambient": (
        {},
        {"shaker": "3...2...3...2..."},
        {"kick": "6...............", "shaker": "4.2.3.2.4.2.3.2."},
        {"kick": "7.........5.....", "shaker": "4.2.3.2.4.2.3.2.", "rim": "............4..."},
    ),
    "retro": (
        {"hat": "4...4...4...4..."},
        {"kick": "9.......9.......", "hat": "5.3.5.3.5.3.5.3."},
        {"kick": "9.......9.....6.", "snare": "....9.......9...", "hat": "6.4.6.4.6.4.6.4."},
        {
            "kick": "9.....6.9.......9.....6.9...6...",
            "snare": "....9.......9.......9.......9..6",
            "hat": "6446644664466446",
            "open": "..5...5...5...5.",
        },
    ),
    "swing": (
        {"pedal": "....5.......5...", "ride": "5.......5......."},
        {"ride": "6...6.4.6...6.4.", "pedal": "....6.......6..."},
        {
            "ride": "6...7.4.6...7.4.",
            "pedal": "....6.......6...",
            "kick": "3...2...3...2...",
            "snare": "......2.......3...2.............",
        },
        {
            "ride": "7...8.5.7...8.5.",
            "pedal": "....7.......7...",
            "kick": "4...3...4..63...4...3.5.4...3...",
            "snare": "..2...4.....2.4...4.....2...4.2.",
        },
    ),
    "horror": (
        {},
        {"kick": "6..5...........6..5............."},
        {"kick": "7..6............7..6......5.....", "low": "............................4.5."},
        {"kick": "8..7......6.....8..7......7.7...", "low": "..........5.6.............5.6.77"},
    ),
    "dnb": (
        {"hat": "5.3.5.3.5.3.5.3."},
        {"kick": "8...............", "snare": "........7.......", "hat": "5.3.5.3.5.3.5.3."},
        {
            "kick": "9.........8.....9.........8.....",
            "snare": "....9.......9.......9..2.1..9..3",
            "hat": "6.4.6.4.6.4.6.4.6.4.6.4.6.436.4.",
        },
        {
            "kick": "9.........9.....9..5......9.....",
            "snare": "....9..3.2..9..2....9..3.2..9.34",
            "hat": "7.4.7.4.7.437.4.7.4.7.437.4.7.44",
            "ride": "6...6...6...6...6...6...6...6...",
        },
    ),
    "march": (
        {},
        {"shaker": "4.2.4.2.4.2.4.2.", "tamb": "............4..."},
        {"kick": "7.......6.......", "snare": "4..24.2.4..24.33", "tamb": "....5.......5..."},
        {
            "kick": "8.....5.7.......",
            "snare": "5.335.3.5.335.445.335.335.3.5555",
            "tamb": "....6.......6...",
        },
    ),
    "pop": (
        {"shaker": "3.2.3.2.3.2.3.2."},
        {"kick": "8.......8.......", "shaker": "5.3.4.3.5.3.4.3.", "rim": "....5.......5..."},
        {"kick": "9...8...9...8...", "clap": "....7.......7...", "shaker": "5.3.5.3.5.3.5.3."},
        {
            "kick": "9...9...9...9.6.",
            "snare": "....8.......8...",
            "clap": "....7.......7...",
            "hat": "5.4.5.4.5.4.5.4.",
            "open": "..5...5...5...5.",
        },
    ),
}

#: Fills for the end of a section, over the last half bar (or whole compound bar).
_FILLS = (
    {"snare": "6.5.6.78"},
    {"high": "7.6.....", "mid": "....7.6.", "low": "......78", "snare": "5......."},
    {"snare": "7.56....", "mid": "....78..", "low": "......89"},
    {"snare": "4.4.5567", "kick": "8...8..."},
    {"snare": "8..7..8.", "kick": "..7..7.8"},
)
_FILLS_COMPOUND = (
    {"low": "7.....7.6.7.", "tamb": "5.5.5.6.6.6."},
    {"kick": "8.....6.6.8.", "clap": "......7...7."},
)


#: Genres whose identity is the beat reach the full groove earlier.
_FORWARD = {"lofi": 0.12, "retro": 0.1, "chip": 0.1, "dnb": 0.08, "pop": 0.06, "tavern": 0.05, "swing": 0.1}


def level_for(energy: float) -> int:
    return 0 if energy < 0.32 else 1 if energy < 0.52 else 2 if energy < 0.78 else 3


def _place(grid: Grid, bar_start: float, offset: int, steps: int, step: float) -> list[Note]:
    notes = []
    for lane, row in grid.items():
        for i in range(steps):
            mark = row[(offset + i) % len(row)]
            if mark.isdigit():
                notes.append(Note(bar_start + i * step, step * 0.9, LANES[lane], 15 + int(mark) * 12))
    return notes


def write_drums(
    rng: np.random.Generator, groove: str, sections: list[Section], beats: float, *, loop: bool, crashes: bool
) -> list[Note]:
    steps = int(beats * 4)
    notes: list[Note] = []
    played = False
    for number, section in enumerate(sections):
        level = level_for(section.energy + _FORWARD.get(groove, 0.0))
        grid = GROOVES[groove][level]
        following = sections[number + 1] if number + 1 < len(sections) else None
        if crashes and level >= 2 and played:
            notes.append(Note(section.first_bar * beats, 2, LANES["crash"], 92 + 6 * level))
        for bar in range(section.bars):
            start = (section.first_bar + bar) * beats
            bar_notes = _place(grid, start, bar * steps, steps, 0.25)
            last = bar == section.bars - 1
            if last and following is None and not loop:
                # The groove stops on the downbeat of the final bar.
                bar_notes = [n for n in bar_notes if n.start == start and n.pitch != LANES["open"]]
                if bar_notes and crashes:
                    bar_notes.append(Note(start, 4, LANES["crash"], 100))
            elif last and level >= 1 and groove not in ("ambient", "horror"):
                bank = _FILLS_COMPOUND if beats == 3 else _FILLS
                fill = bank[int(rng.integers(len(bank)))]
                size = steps if beats == 3 else 8
                fill_start = start + beats - size * 0.25
                keep = {LANES["hat"], LANES["ride"], LANES["pedal"], LANES["shaker"]}
                bar_notes = [n for n in bar_notes if n.start < fill_start - 1e-6 or n.pitch in keep]
                scale = (0.6, 0.75, 0.9, 1.0)[level]
                for note in _place(fill, fill_start, 0, size, 0.25):
                    bar_notes.append(Note(note.start, note.dur, note.pitch, int(note.vel * scale)))
            elif level >= 2 and bar % 4 == 3 and rng.random() < 0.6 and beats == 4:
                # A small turn at the end of each four-bar phrase.
                lane = LANES["snare"] if groove != "swing" else LANES["high"]
                bar_notes += [Note(start + 3.5, 0.2, lane, 62), Note(start + 3.75, 0.2, lane, 74)]
            notes += bar_notes
        played = played or bool(grid)
    unique: dict[tuple[float, int], Note] = {}
    for note in notes:
        key = (round(note.start, 4), note.pitch)
        if key not in unique or unique[key].vel < note.vel:
            unique[key] = note
    return sorted(unique.values(), key=lambda n: (n.start, n.pitch))
