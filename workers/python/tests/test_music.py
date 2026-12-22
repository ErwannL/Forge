"""Algorithmic composer: score properties for every style, and measurements of the rendered audio."""

from __future__ import annotations

import io
import struct
import time
import wave
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from forge_worker.providers.base import JobCancelled, JobContext, ProviderError
from forge_worker.providers.music import MusicProvider, dsp, process
from forge_worker.providers.music.catalogue import STYLES
from forge_worker.providers.music.compose import Brief, compose, warp_swing
from forge_worker.providers.music.score import Song
from forge_worker.providers.music.smf import PPQ, write_smf
from forge_worker.providers.music.theory import SCALES, colour_chord, parse_chord, scale_pcs, voice_chord

try:
    process.find_tool("fluidsynth")
    process.find_tool("ffmpeg")
    process.find_soundfont()
    CAN_RENDER = True
except ProviderError:
    CAN_RENDER = False
needs_audio_tools = pytest.mark.skipif(not CAN_RENDER, reason="fluidsynth, ffmpeg or SoundFont missing")


def brief(**changes: Any) -> Brief:
    values: dict[str, Any] = {
        "style": "chiptune", "mood": "auto", "duration": 45.0, "tempo": 0, "key": "auto", "scale": "auto",
        "intensity": 60, "loop": False, "melody": True, "seed": 1,
    }  # fmt: skip
    return Brief(**{**values, **changes})


def context(tmp_path: Path, **params: Any) -> JobContext:
    tmp_path.mkdir(exist_ok=True)
    return JobContext("job", params, [], tmp_path, time.monotonic() + 120)


def read_wav(source: Path | io.BytesIO) -> dsp.Stereo:
    with wave.open(str(source) if isinstance(source, Path) else source) as file:
        assert (file.getnchannels(), file.getsampwidth(), file.getframerate()) == (2, 2, 48_000)
        data = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
    return np.asarray(data.reshape(-1, 2).T / 32768.0)


def lead_notes(song: Song, style: str) -> list[Any]:
    names = {layer.name for layer in STYLES[style].layers if layer.role == "lead"}
    return [n for track in song.tracks if track.name in names for n in track.notes]


@pytest.mark.parametrize("style", list(STYLES))
def test_every_style_composes_a_coherent_song(style: str) -> None:
    song = compose(brief(style=style, duration=60.0))
    assert 57 <= song.seconds(song.total_beats) <= 59.2  # The rest is the final ring-out.
    assert {"A", "B"} <= {section.letter for section in song.sections}
    assert sum(section.bars for section in song.sections) == song.bars
    assert len(song.tracks) >= 5
    for track in song.tracks:
        assert all(0 <= n.pitch <= 127 and 1 <= n.vel <= 127 and n.dur > 0 for n in track.notes)

    lead = lead_notes(song, style)
    held = sum(n.dur for n in lead)
    consonant = sum(n.dur for n in lead if n.pitch % 12 in song.span_at(n.start + 0.1).chord.pcs)
    assert consonant / held > 0.6
    moves = [abs(b.pitch - a.pitch) for a, b in zip(lead, lead[1:], strict=False)]
    assert np.mean(np.array(moves) <= 5) > 0.7  # Mostly steps and small leaps.
    assert lead[-1].pitch % 12 == song.key  # The tune ends at home.


def test_the_verse_comes_back_and_the_chorus_is_fuller() -> None:
    song = compose(brief(duration=120.0))
    verses = [s for s in song.sections if s.letter == "A"]
    chorus = next(s for s in song.sections if s.letter == "B")
    lead = lead_notes(song, "chiptune")

    def tune(first_bar: int) -> set[tuple[float, int]]:
        begin = first_bar * song.beats_per_bar
        return {(round(n.start - begin, 2), n.pitch) for n in lead if begin <= n.start < begin + 16}

    first, second = tune(verses[0].first_bar), tune(verses[1].first_bar)
    assert len(first & second) / len(first) > 0.7
    assert chorus.energy > verses[0].energy


def test_seed_changes_the_piece_and_is_reproducible() -> None:
    a, b, c = (compose(brief(style="piano", seed=seed)) for seed in (5, 5, 6))
    assert [t.notes for t in a.tracks] == [t.notes for t in b.tracks]
    assert [t.notes for t in a.tracks] != [t.notes for t in c.tracks]


@pytest.mark.parametrize("tempo", [0, 1, 97, 200])
@pytest.mark.parametrize("duration", [10.0, 180.0])
def test_extreme_durations_and_tempos(tempo: int, duration: float) -> None:
    for loop in (False, True):
        song = compose(brief(style="orchestral-epic", tempo=tempo, duration=duration, loop=loop))
        assert song.tracks
        if tempo:
            assert song.bpm == max(40, tempo)
        if not loop:
            assert duration - 9 < song.seconds(song.total_beats) <= duration - 0.9
        elif not tempo:
            assert song.seconds(song.total_beats) == pytest.approx(duration, abs=0.01)


def test_requested_key_scale_and_melody_are_respected() -> None:
    song = compose(brief(style="adventure", key="Eb", scale="lydian", melody=False))
    assert (song.key, song.scale) == (3, "lydian")
    assert all(track.stem != "melody" for track in song.tracks)
    allowed = set(scale_pcs(3, "lydian"))
    assert song.spans[-1].chord.root == 3
    pads = [n for t in song.tracks if t.name == "Strings" for n in t.notes]
    assert np.mean([n.pitch % 12 in allowed for n in pads]) > 0.9


def test_harmony_helpers() -> None:
    assert parse_chord("bVI", 0).pcs == (8, 0, 3)
    assert parse_chord("V/3", 0).bass == 11
    assert parse_chord("i/7", 0).bass == 10
    assert colour_chord(parse_chord("V", 0), 0, "harmonic-minor", "seventh").pcs == (7, 11, 2, 5)
    with pytest.raises(ValueError, match="Bad chord"):
        parse_chord("H7", 0)
    first = voice_chord(parse_chord("I", 0), None, 50, 74, 4, 62)
    second = voice_chord(parse_chord("IV", 0), first, 50, 74, 4, 62)
    assert max(abs(a - b) for a, b in zip(first, second, strict=True)) <= 4
    assert all(len(steps) == 7 for steps in SCALES.values())


def test_swing_delays_only_the_off_beats() -> None:
    assert warp_swing(1.0, 0.5, 2 / 3) == 1.0
    assert warp_swing(1.5, 0.5, 2 / 3) == pytest.approx(1 + 2 / 3)


def test_midi_file_structure() -> None:
    song = compose(brief())
    data = write_smf(song, song.tracks, end_beat=song.total_beats)
    kind, size, form, count, division = struct.unpack(">4sIHHH", data[:14])
    assert (kind, size, form, count, division) == (b"MThd", 6, 1, len(song.tracks) + 1, PPQ)
    position = 14
    for _ in range(count):
        tag, length = struct.unpack(">4sI", data[position : position + 8])
        assert tag == b"MTrk"
        assert data[position + 8 + length - 3 : position + 8 + length] == b"\xff\x2f\x00"
        position += 8 + length
    assert position == len(data)


def test_loudness_meter_and_limiter() -> None:
    t = np.arange(dsp.SR * 3) / dsp.SR
    tone = np.stack([np.sin(2 * np.pi * 997 * t)] * 2)
    # BS.1770 reference: a full-scale 997 Hz sine in one channel reads -3.01 LUFS, in both 0 LUFS.
    assert dsp.integrated_loudness(tone) == pytest.approx(0.0, abs=0.1)
    assert dsp.integrated_loudness(np.zeros((2, 48_000))) == -120.0
    limited = dsp.Limiter(tone).render(4.0, 0.5)
    assert dsp.true_peak_db(limited) <= 20 * np.log10(0.5) + 0.05


@pytest.mark.parametrize(
    "params", [{"style": "polka"}, {"durationSeconds": 9}, {"tempo": 201}, {"loop": 1}, {"lyrics": "la"}]
)
def test_bad_parameters(tmp_path: Path, params: dict[str, Any]) -> None:
    with pytest.raises(ProviderError) as error:
        MusicProvider().run(context(tmp_path, **params))
    assert error.value.code == "invalid_input"


def test_missing_tools_are_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(process.SOUNDFONT_ENV, str(tmp_path / "missing.sf2"))
    with pytest.raises(ProviderError, match=process.SOUNDFONT_ENV) as error:
        process.find_soundfont()
    assert error.value.code == "worker_error"
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ProviderError, match="not installed"):
        MusicProvider().run(context(tmp_path / "out"))


def test_subprocesses_are_killed_on_cancel(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    ctx.cancel_event.set()
    started = time.monotonic()
    with pytest.raises(JobCancelled):
        process.run_all([["/bin/sleep", "20"]], ctx.check)
    assert time.monotonic() - started < 5


@needs_audio_tools
def test_song_render_is_mastered(tmp_path: Path) -> None:
    outputs = MusicProvider().run(context(tmp_path, style="fantasy-tavern", durationSeconds=12, intensity=80))
    assert [o.path.suffix for o in outputs] == [".wav", ".mp3", ".mid"]
    audio = read_wav(outputs[0].path)
    assert audio.shape[1] == 12 * dsp.SR
    assert dsp.integrated_loudness(audio) == pytest.approx(-14, abs=0.5)
    assert dsp.true_peak_db(audio) <= -1.0
    seconds = audio[:, : 10 * dsp.SR].reshape(2, 20, -1)
    assert np.sqrt(np.mean(seconds**2, axis=(0, 2))).min() > 0.01  # No dead air.
    assert np.abs(audio[:, -200:]).max() < 0.01
    assert 200_000 < outputs[1].path.stat().st_size * 8 / 12 < 300_000


@needs_audio_tools
def test_loop_is_seamless_reproducible_and_matches_its_stems(tmp_path: Path) -> None:
    params = {"style": "chiptune", "durationSeconds": 10, "loop": True, "stems": True}
    outputs = MusicProvider().run(context(tmp_path / "a", **params))
    again = MusicProvider().run(context(tmp_path / "b", **params))
    assert [o.path.read_bytes() for o in outputs] == [o.path.read_bytes() for o in again]

    audio = read_wav(outputs[0].path)
    assert audio.shape[1] == 10 * dsp.SR
    around = np.concatenate([audio[:, -dsp.SR :], audio[:, : dsp.SR]], axis=1)
    jumps = np.abs(np.diff(around, axis=1)).max(axis=0)
    assert jumps[dsp.SR - 1] <= np.percentile(jumps, 99.5)

    with zipfile.ZipFile(outputs[-1].path) as archive:
        names = archive.namelist()
        stems = [read_wav(io.BytesIO(archive.read(name))) for name in names]
    assert len(names) >= 4
    assert all(stem.shape == audio.shape for stem in stems)
    # Before bus compression and EQ, the stems still add up to the same music.
    assert np.corrcoef(np.sum(stems, axis=0).ravel(), audio.ravel())[0, 1] > 0.85
