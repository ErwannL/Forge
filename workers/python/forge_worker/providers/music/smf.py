"""Standard MIDI File (format 1) writer."""

from __future__ import annotations

import struct
from collections.abc import Sequence

from .score import Note, Song, Track
from .theory import KEYS, MINOR_FAMILY

PPQ = 960
_DRUM_CHANNEL = 9
_SHARPS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: -5, 8: -4, 3: -3, 10: -2, 5: -1}


def _vlq(value: int) -> bytes:
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def _chunk(events: list[tuple[int, int, bytes]], end: int) -> bytes:
    """Events are (tick, order, data); `order` sorts simultaneous events (note-offs before note-ons)."""
    data = bytearray()
    now = 0
    for tick, _, payload in sorted(events, key=lambda e: (e[0], e[1])):
        data += _vlq(tick - now) + payload
        now = tick
    data += _vlq(max(0, end - now)) + b"\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(data)) + bytes(data)


def _meta(kind: int, payload: bytes) -> bytes:
    return b"\xff" + bytes([kind]) + _vlq(len(payload)) + payload


def _clean(notes: list[Note]) -> list[tuple[int, int, int, int]]:
    """(start, end, pitch, velocity) in ticks, without overlaps on the same pitch."""
    out: list[tuple[int, int, int, int]] = []
    last: dict[int, int] = {}
    for note in sorted(notes, key=lambda n: (n.start, n.pitch)):
        start = max(0, round(note.start * PPQ))
        end = max(start + 20, round((note.start + note.dur) * PPQ))
        pitch = min(127, max(0, note.pitch))
        index = last.get(pitch)
        if index is not None and out[index][1] > start:
            before = out[index]
            out[index] = (before[0], max(before[0] + 1, start - 1), pitch, before[3])
        last[pitch] = len(out)
        out.append((start, end, pitch, min(127, max(1, note.vel))))
    return out


def _track_events(track: Track, channel: int, *, for_soundfont: bool) -> list[tuple[int, int, bytes]]:
    control, program = 0xB0 | channel, 0xC0 | channel
    # MuseScore's "Expr." banks map CC2 to timbre and level; others only know GM presets and CC11.
    bank = track.bank if for_soundfont else 0
    dynamic = 2 if for_soundfont and track.bank in (17, 18, 21, 31, 41, 51) else 11
    pan = 64 if for_soundfont else int(64 + 63 * track.pan)
    reverb = 0 if for_soundfont else int(127 * min(1.0, track.reverb))
    setup = [bytes([program, track.program]), bytes([control, 7, 100]), bytes([control, 10, pan]),
             bytes([control, 91, reverb])]  # fmt: skip
    if not track.drums:
        setup.insert(0, bytes([control, 0, bank]))
    events = [(0, i, payload) for i, payload in enumerate(setup)]
    if dynamic == 2:
        events.append((0, 8, bytes([control, 11, 110])))
    if not track.drums:
        previous = -1
        for beat, value in track.expression:
            if value != previous:
                events.append((round(beat * PPQ), 9, bytes([control, dynamic, value])))
                previous = value
    for start, end, pitch, velocity in _clean(track.notes):
        events.append((start, 11, bytes([0x90 | channel, pitch, velocity])))
        events.append((end, 10, bytes([0x80 | channel, pitch, 0])))
    return events


def write_smf(song: Song, tracks: Sequence[Track], *, end_beat: float, for_soundfont: bool = False) -> bytes:
    """`for_soundfont` targets the bundled SoundFont's banks; otherwise the file is plain General MIDI."""
    end = round(end_beat * PPQ)
    numerator, denominator_power = (6, 3) if song.beats_per_bar == 3 else (4, 2)
    minor = song.scale in MINOR_FAMILY
    relative = (song.key + 3) % 12 if minor else song.key
    conductor = [
        (0, 0, _meta(0x03, f"Forge {KEYS[song.key]} {song.scale}".encode("ascii"))),
        (0, 1, _meta(0x58, bytes([numerator, denominator_power, 24, 8]))),
        (0, 2, _meta(0x59, struct.pack(">bB", _SHARPS[relative], int(minor)))),
    ]
    for beat, bpm in song.tempo_map:
        conductor.append((round(beat * PPQ), 3, _meta(0x51, round(60_000_000 / bpm).to_bytes(3, "big"))))
    names = {"I": "Intro", "A": "A", "B": "B", "C": "Bridge", "O": "Outro"}
    for section in song.sections:
        tick = round(section.first_bar * song.beats_per_bar * PPQ)
        conductor.append((tick, 4, _meta(0x06, names[section.letter].encode("ascii"))))
    chunks = [_chunk(conductor, end)]
    channels = (c for c in range(16) if c != _DRUM_CHANNEL)
    for track in tracks:
        channel = _DRUM_CHANNEL if track.drums else next(channels)
        events = _track_events(track, channel, for_soundfont=for_soundfont)
        events.append((0, -1, _meta(0x03, track.name.encode("ascii"))))
        chunks.append(_chunk(events, end))
    return b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), PPQ) + b"".join(chunks)
