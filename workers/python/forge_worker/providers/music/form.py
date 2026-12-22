"""Song form: bar count and tempo that fit the requested duration, and the plan of sections."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .score import Section
from .styles import Style

#: Tempo factors of the last two bars when the piece slows down to its final chord.
RITARDANDO = (0.95, 0.86)
_MIN_TEMPO, _MAX_TEMPO = 40, 200


@dataclass(frozen=True)
class Frame:
    bpm: float
    bars: int
    #: Seconds left after the last bar for the ring-out (0 for loops).
    tail: float


def fit_frame(style: Style, duration: float, tempo: int, loop: bool, pace: float) -> Frame:
    """Chooses the tempo and the number of bars; automatic tempo makes whole phrases fill the duration."""
    # Dry styles end sooner: the tail only has to hold the last chord's release and reverb.
    tail = 0.0 if loop else min(3.0, 0.1 * duration + 0.5, 0.9 + 0.6 * style.space[0])
    body = duration - tail
    slow, target, fast = style.tempo
    aim = min(fast, max(slow, target * pace))

    def beats(bars: int) -> float:
        extra = 0.0
        if style.ritardando and not loop and bars >= 6:
            extra = sum(1 / f - 1 for f in RITARDANDO) * style.beats
        return bars * style.beats + extra

    if tempo:
        bpm = float(min(_MAX_TEMPO, max(_MIN_TEMPO, tempo)))
        bar_count = body * bpm / 60 / style.beats
        bars = max(1, round(bar_count) if loop else math.floor(bar_count + 0.05))
        if loop and bars > 3:
            bars = max(2, 2 * round(bar_count / 2))
        while bars > 1 and not loop and beats(bars) * 60 / bpm > duration - 1.0:
            bars -= 1
        return Frame(bpm, bars, 0.0 if loop else duration - beats(bars) * 60 / bpm)

    best: tuple[float, float, int] | None = None
    for bars in range(1, int(body * fast * 1.2 / 60 / style.beats) + 2):
        bpm = beats(bars) * 60 / body
        cost = abs(math.log(bpm / aim))
        cost += 0.0 if bars % 8 == 0 else 0.03 if bars % 4 == 0 else 0.15 if bars % 2 == 0 else 0.4
        cost += 12.0 * max(0.0, math.log(bpm / fast), math.log(slow / bpm))
        if best is None or cost < best[0]:
            best = (cost, bpm, bars)
    assert best is not None
    return Frame(best[1], best[2], tail)


_SONG_SHAPES: dict[int, tuple[tuple[str, int], ...]] = {
    0: (("A", 0),),
    1: (("A", 4),),
    2: (("A", 4), ("B", 4)),
    3: (("A", 4), ("B", 8)),
    4: (("I", 4), ("A", 4), ("B", 8)),
    5: (("I", 4), ("A", 8), ("B", 8)),
    6: (("I", 4), ("A", 8), ("B", 8), ("O", 4)),
    7: (("I", 4), ("A", 8), ("B", 4), ("C", 4), ("B", 8)),
    8: (("I", 4), ("A", 8), ("B", 8), ("C", 4), ("B", 8)),
    9: (("I", 4), ("A", 8), ("B", 8), ("C", 4), ("B", 8), ("O", 4)),
}
_LOOP_SHAPES: dict[int, tuple[tuple[str, int], ...]] = {
    0: (("A", 0),),
    1: (("A", 4),),
    2: (("A", 4), ("B", 4)),
    3: (("A", 4), ("B", 8)),
    4: (("A", 8), ("B", 8)),
    5: (("A", 8), ("B", 8), ("C", 4)),
    6: (("A", 8), ("B", 8), ("C", 8)),
    7: (("A", 8), ("B", 8), ("C", 4), ("B", 8)),
    8: (("A", 8), ("B", 8), ("C", 8), ("B", 8)),
}


def _shape(units: int, loop: bool) -> list[tuple[str, int]]:
    shapes = _LOOP_SHAPES if loop else _SONG_SHAPES
    if units in shapes:
        return list(shapes[units])
    head: list[tuple[str, int]] = [] if loop else [("I", 4)]
    foot = [("C", 8), ("B", 8)] + ([] if loop else [("O", 4)])
    rest = units - sum(bars for _, bars in head + foot) // 4
    if rest % 2:
        if loop:
            foot.insert(0, ("C", 4))
            foot[1] = ("A", 8)
        else:
            head = [("I", 8)]
        rest -= 1
    cycle = "ABABC"
    return head + [(cycle[i % 5], 8) for i in range(rest // 2)] + foot


_ENERGY = {"I": 0.26, "A": 0.44, "B": 0.74, "C": 0.36, "O": 0.46}
_GROWTH = {"I": 0.0, "A": 0.1, "B": 0.08, "C": 0.05, "O": 0.0}


def plan_sections(bars: int, loop: bool, boost: float) -> list[Section]:
    """`boost` shifts every section's energy (style, mood and intensity)."""
    shape = _shape(bars // 4, loop)
    extra = bars - sum(count for _, count in shape)
    shape[-1] = (shape[-1][0], shape[-1][1] + extra)
    takes: dict[str, int] = {}
    sections: list[Section] = []
    first = 0
    for letter, count in shape:
        take = takes.get(letter, 0)
        takes[letter] = take + 1
        energy = _ENERGY[letter] + _GROWTH[letter] * min(take, 2) + boost
        if len(shape) <= 2 and letter == "A":
            energy += 0.12  # Short cues go straight to the point.
        sections.append(Section(letter, take, first, count, min(1.0, max(0.05, energy))))
        first += count
    return sections
