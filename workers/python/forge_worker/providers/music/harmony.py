"""Chord progressions: four-bar phrases by mode and section, and their expansion into timed chords."""

from __future__ import annotations

import numpy as np

from .score import ChordSpan, Section
from .theory import colour_chord, parse_chord

#: (antecedent, consequent). One token per bar; a comma splits the bar in two.
Phrase = tuple[str, str]
Bank = dict[str, tuple[Phrase, ...]]

_MINOR: Bank = {
    "A": (
        ("i bVI bIII bVII", "i bVI iv V"),
        ("i bVII bVI bVII", "i bVII bVI V"),
        ("i iv bVII bIII", "bVI iv V i"),
        ("i bIII bVII iv", "i bIII iv,V i"),
        ("i i/7 bVI bVII", "iv i/3 V i"),
    ),
    "B": (
        ("bVI bVII i i/3", "bVI bVII i V"),
        ("bVI bVII bIII i", "bVI bVII V V"),
        ("bIII bVII i bVI", "bIII bVII iv V"),
        ("iv bVII bIII bVI", "iv bVII V i"),
    ),
    "C": (
        ("iv iv i i", "bVI bVI V V"),
        ("bVI iv bIII bVII", "bVI iv V V"),
        ("iv i/3 bVI bIII", "iv bVI V V"),
    ),
}
_MAJOR: Bank = {
    "A": (
        ("I V vi IV", "I V IV,V I"),
        ("I vi IV V", "I vi ii,V I"),
        ("I iii IV V", "vi IV V I"),
        ("I V/3 vi IV", "I/3 IV V I"),
        ("I IV I/3 V", "I IV ii,V I"),
    ),
    "B": (
        ("IV V iii vi", "IV V I V"),
        ("vi IV I V", "vi IV V V"),
        ("IV I/3 V vi", "IV I/3 ii V"),
        ("IV V vi I/3", "ii V I I"),
    ),
    "C": (
        ("ii vi IV I/3", "ii iv V V"),
        ("vi iii IV I", "ii vi IV V"),
        ("bVI bVII I I", "bVI bVII V V"),
    ),
}
_DORIAN: Bank = {
    "A": (
        ("i IV i bVII", "i IV bVII i"),
        ("i bVII IV i", "i bIII bVII i"),
        ("i i bVII IV", "bIII IV bVII i"),
    ),
    "B": (
        ("bIII bVII IV i", "bIII bVII IV IV"),
        ("bVII IV i i", "bVII IV bIII bVII"),
        ("bIII IV i bVII", "bIII IV bVII i"),
    ),
    "C": (("ii i ii bIII", "IV IV bVII bVII"), ("v i v IV", "bIII ii bVII bVII")),
}
_MIXOLYDIAN: Bank = {
    "A": (
        ("I bVII IV I", "I bVII IV,bVII I"),
        ("I I bVII IV", "I v bVII I"),
        ("I IV bVII I", "IV I bVII I"),
    ),
    "B": (
        ("bVII IV I I", "bVII IV v bVII"),
        ("IV I bVII IV", "IV I v bVII"),
        ("ii IV I bVII", "ii IV bVII I"),
    ),
    "C": (("v v IV IV", "ii ii bVII bVII"), ("vi v IV I", "vi v bVII bVII")),
}
_LYDIAN: Bank = {
    "A": (
        ("I II I iii", "I II vi II"),
        ("I II/T I II/T", "iii II vii I"),
        ("I iii II vi", "I iii II I"),
    ),
    "B": (("iii II vi II", "iii vi II II"), ("vi II I V", "vi II iii V")),
    "C": (("vii iii vi II", "V V II II"), ("V II vi iii", "V vii II II")),
}
_PHRYGIAN: Bank = {
    "A": (
        ("i bII i bvii", "i bII bvii i"),
        ("i bII bIII bII", "i bVI bII i"),
        ("i i bII bII", "bVI bvii bII i"),
    ),
    "B": (("bVI bvii i bII", "bVI bIII bII bII"), ("bIII bII i i", "iv bIII bII bII")),
    "C": (("iv iv i i", "bVI bvii bII bII"), ("bVI bVI bII bII", "iv bIII bII bII")),
}
_HARMONIC_MINOR: Bank = {
    "A": (
        ("i iv V i", "bVI iv V7 i"),
        ("i V/3 i/3 iv", "iio7 V7 i i"),
        ("i bVI iv V", "i iv V7 i"),
    ),
    "B": (("iv V bVI i/3", "iio7 iv V V"), ("bVI iv i V", "bVI iv V7 V7")),
    "C": (("iv i iv i", "bVI iio7 V V"), ("viio7 i viio7 i", "iv bVI V V")),
}
_MODES: dict[str, Bank] = {
    "minor": _MINOR,
    "major": _MAJOR,
    "dorian": _DORIAN,
    "mixolydian": _MIXOLYDIAN,
    "lydian": _LYDIAN,
    "phrygian": _PHRYGIAN,
    "harmonic-minor": _HARMONIC_MINOR,
}
_JAZZ_MAJOR: Bank = {
    "A": (
        ("Imaj7 vi7 ii9 V13", "iii7 VI7b9 ii7,V7b9 I69"),
        ("ii9 V13 Imaj7 VI7b9", "ii9 V13 Imaj9 Imaj9"),
        ("Imaj9 IVmaj7 iii7 VI7b9", "ii9 V7b9 I69,VI7 ii7,V13"),
        ("Imaj7 #io7 ii7 V13", "iii7,VI7b9 ii7,V13 I69 I69"),
    ),
    "B": (
        ("iii7 VI7 ii9 V13", "iii7 VI7 II9 V13"),
        ("IVmaj7 bVII9 iii7 VI7b9", "ii9 II9 ii9 V13"),
        ("v7 I9 IVmaj9 iv6", "iii7 VI7b9 ii9 V7b9"),
    ),
    "C": (("ivmaj7 bVII9 Imaj7 Imaj7", "bVImaj7 bIImaj7 ii9 V7b9"),),
}
_JAZZ_MINOR: Bank = {
    "A": (
        ("i7 iv9 iih7 V7b9", "i7 bVImaj7 iih7,V7b9 i6"),
        ("iv9 bVII13 bIIImaj7 bVImaj7", "iih7 V7b9 i9 i9"),
        ("i9 i9 iv9 iv9", "bVI9 V7b9 i6 iih7,V7b9"),
    ),
    "B": (
        ("iv9 bVII13 bIIImaj9 bIIImaj9", "iih7 V7b9 i7 V7b9"),
        ("bIIImaj7 bVI9 iih7 V7b9", "iv9 i9 bVI9 V7b9"),
    ),
    "C": (("iih7 V7b9 iih7 V7b9", "iv9 bVII9 bVImaj7 V7b9"),),
}
#: Chromatic mediants, tritones and unresolved dominants.
_HORROR: Bank = {
    "A": (
        ("i bvi i bvi", "i bII V+ i"),
        ("i #ivo7 i bII", "i bvi iio7 i"),
        ("i iii bvi i", "iio7 bII V+ i"),
    ),
    "B": (("i bvi bii #ivo7", "iv bII iio7 V+"), ("bvi iv bII V+", "bvi iii bII V+")),
    "C": (("#ivo7 i #ivo7 bvi", "bII bII V+ V+"),),
}


def bank_for(family: str, scale: str) -> Bank:
    minor = scale not in ("major", "lydian", "mixolydian")
    if family == "jazz":
        return _JAZZ_MINOR if minor else _JAZZ_MAJOR
    if family == "horror" and minor:
        return _HORROR
    return _MODES[scale]


def _bars(phrase: Phrase, count: int, closing: bool) -> list[str]:
    """`count` bar tokens. Short closing sections use the end of the consequent, where the cadence is."""
    first, second = phrase[0].split(), phrase[1].split()
    if count <= 4:
        return second[-count:] if closing else first[:count]
    whole = first + second
    tokens = [whole[i % 8] for i in range(count)]
    if closing and count % 8:
        tokens[-2:] = second[-2:]
    return tokens


def plan_chords(
    rng: np.random.Generator,
    sections: list[Section],
    *,
    family: str,
    scale: str,
    tonic: int,
    colour: str,
    beats: float,
    loop: bool,
) -> list[ChordSpan]:
    """Same letter, same progression: listeners recognise a section by its harmony."""
    bank = bank_for(family, scale)
    chosen = {letter: options[int(rng.integers(len(options)))] for letter, options in bank.items()}
    major_tonic = scale in ("major", "lydian", "mixolydian")
    home = "I" if major_tonic else "i"
    if family == "jazz":
        home = "I69" if major_tonic else "i6"
    spans: list[ChordSpan] = []
    for number, section in enumerate(sections):
        phrase = chosen["A" if section.letter in "IO" else section.letter]
        following = sections[number + 1].letter if number + 1 < len(sections) else "A" if loop else ""
        closing = section.letter in "BO" or section.bars > 4
        tokens = _bars(phrase, section.bars, closing)
        if not following:
            tokens[-1] = home  # The piece ends at home.
            if section.bars >= 3 and family != "horror":
                tokens[-2] = {"lydian": "II", "mixolydian": "bVII", "dorian": "bVII", "phrygian": "bII"}.get(
                    scale, tokens[-2]
                )
        for bar, token in enumerate(tokens):
            parts = token.split(",")
            start = (section.first_bar + bar) * beats
            for i, part in enumerate(parts):
                chord = colour_chord(parse_chord(part, tonic), tonic, scale, colour)
                spans.append(
                    ChordSpan(start + i * beats / len(parts), start + (i + 1) * beats / len(parts), chord)
                )
    return spans
