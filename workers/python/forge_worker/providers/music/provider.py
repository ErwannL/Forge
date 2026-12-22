"""`forge/music`: algorithmic composer and mixer. NOT an AI model."""

from __future__ import annotations

import shutil
import wave
import zipfile
from pathlib import Path
from typing import ClassVar

import numpy as np

from ..base import JobContext, Provider, ProviderError, ProviderOutput
from ..params import SEED, BoolParam, EnumParam, IntParam, Param
from .catalogue import STYLES
from .compose import MOODS, Brief, compose
from .dsp import SR, Stereo, dither16
from .mix import Bus, mix_song
from .process import find_soundfont, find_tool, run_all
from .smf import write_smf
from .theory import KEYS, SCALES

#: Archives stay below the API's default output limit (100 MiB); longer pieces get several.
_ZIP_LIMIT = 95 * 1024 * 1024


class MusicProvider(Provider):
    model_id = "forge/music"
    version = "1.0.0"
    kind = "algorithmic"
    params: ClassVar[tuple[Param, ...]] = (
        EnumParam("style", "orchestral-epic", tuple(STYLES)),
        EnumParam("mood", "auto", tuple(MOODS)),
        IntParam("durationSeconds", 45, 10, 180),
        BoolParam("loop", False),
        IntParam("intensity", 60, 0, 100),
        BoolParam("melody", True),
        IntParam("tempo", 0, 0, 200),
        EnumParam("key", "auto", ("auto", *KEYS)),
        EnumParam("scale", "auto", ("auto", *SCALES)),
        BoolParam("stems", False),
        SEED,
    )

    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        params = self.validate_params(ctx.params)
        self.check_inputs(ctx)
        ffmpeg = find_tool("ffmpeg")
        find_tool("fluidsynth")
        find_soundfont()
        ctx.check()
        brief = Brief(
            style=params["style"],
            mood=params["mood"],
            duration=float(params["durationSeconds"]),
            tempo=params["tempo"],
            key=params["key"],
            scale=params["scale"],
            intensity=params["intensity"],
            loop=params["loop"],
            melody=params["melody"],
            seed=params["seed"],
        )
        song = compose(brief)
        ctx.set_stage("processing")
        ctx.check()
        body = song.seconds(song.total_beats)
        frames = round((body if brief.loop else brief.duration) * SR)
        work = ctx.output_dir / "work"
        work.mkdir()
        mixdown = mix_song(
            song,
            STYLES[brief.style],
            frames,
            brief.seed,
            brief.intensity,
            work,
            ctx.check,
            separate=params["stems"],
        )
        if not np.isfinite(mixdown.master).all() or mixdown.loudness < -60:
            raise ProviderError("model_error", "The rendered music is silent", retryable=False)
        ctx.check()

        rng = np.random.default_rng([brief.seed, 16])
        name = f"{brief.style}-{round(song.bpm)}bpm" + ("-loop" if brief.loop else "")
        wav, mp3, midi = (ctx.output_dir / f"{name}.{ext}" for ext in ("wav", "mp3", "mid"))
        _write_wav(wav, rng, mixdown.master)
        run_all(
            [
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(wav),
                    "-codec:a",
                    "libmp3lame",
                    "-b:a",
                    "256k",
                    str(mp3),
                ]
            ],
            ctx.check,
        )
        midi.write_bytes(write_smf(song, song.tracks, end_beat=song.total_beats))
        outputs = [ProviderOutput(path, path.name) for path in (wav, mp3, midi)]
        if params["stems"]:
            outputs += _write_stems(ctx, rng, name, mixdown.stems, work)
        shutil.rmtree(work)
        return outputs


def _write_wav(path: Path, rng: np.random.Generator, audio: Stereo | Bus) -> None:
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(SR)
        out.writeframes(dither16(rng, audio).astype("<i2").tobytes())


def _write_stems(
    ctx: JobContext, rng: np.random.Generator, name: str, stems: dict[str, Bus], work: Path
) -> list[ProviderOutput]:
    """One archive when it fits, otherwise several numbered ones."""
    groups: list[list[Path]] = [[]]
    size = 0
    for stem, audio in stems.items():
        ctx.check()
        path = work / f"{name}-{stem}.wav"
        _write_wav(path, rng, audio)
        bytes_ = path.stat().st_size
        if groups[-1] and size + bytes_ > _ZIP_LIMIT:
            groups.append([])
            size = 0
        groups[-1].append(path)
        size += bytes_
    outputs = []
    for number, group in enumerate(groups, start=1):
        suffix = f"-{number}" if len(groups) > 1 else ""
        archive = ctx.output_dir / f"{name}-stems{suffix}.zip"
        # PCM barely compresses: a fast level is enough.
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as out:
            for path in group:
                ctx.check()
                info = zipfile.ZipInfo(path.name)  # Fixed date: same seed, same bytes.
                info.compress_type = zipfile.ZIP_DEFLATED
                out.writestr(info, path.read_bytes())
        outputs.append(ProviderOutput(archive, archive.name))
    return outputs
