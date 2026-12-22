"""Renders tracks with FluidSynth, one dry stereo file per instrument."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from .dsp import SR, Stereo
from .process import find_soundfont, find_tool, run_all
from .score import Song, Track
from .smf import write_smf


def render_tracks(
    song: Song, tracks: list[Track], frames: int, work: Path, check: Callable[[], None]
) -> Iterator[tuple[Track, Stereo]]:
    """Yields (track, (2, frames) audio) one at a time. FluidSynth's own effects stay off."""
    if not tracks:
        return
    fluidsynth, soundfont = find_tool("fluidsynth"), find_soundfont()
    seconds = frames / SR
    end_beat = song.total_beats + max(0.0, seconds - song.seconds(song.total_beats)) * song.bpm / 60
    commands: list[list[str]] = []
    outputs: list[Path] = []
    for i, track in enumerate(tracks):
        midi, raw = work / f"part-{i}.mid", work / f"part-{i}.raw"
        midi.write_bytes(write_smf(song, [track], end_beat=end_beat, for_soundfont=True))
        outputs.append(raw)
        commands.append(
            [
                fluidsynth,
                "-n",
                "-i",
                "-q",
                "-R",
                "0",
                "-C",
                "0",
                "-g",
                "0.6",
                "-r",
                str(SR),
                "-o",
                "synth.dynamic-sample-loading=1",
                "-o",
                "synth.polyphony=192",
                "-T",
                "raw",
                "-O",
                "float",
                "-E",
                "little",
                "-F",
                str(raw),
                str(soundfont),
                str(midi),
            ]  # fmt: skip
        )
    run_all(commands, check)
    for track, raw in zip(tracks, outputs, strict=True):
        audio = np.fromfile(raw, dtype="<f4").reshape(-1, 2).T.astype(np.float64)
        raw.unlink()
        stem = np.zeros((2, frames))
        count = min(frames, audio.shape[1])
        stem[:, :count] = audio[:, :count]
        yield track, stem
