"""Procedural sound effects. Physical modelling and synthesis on CPU, NOT an AI model."""

from __future__ import annotations

import zipfile
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..base import JobContext, Provider, ProviderError, ProviderOutput
from ..params import SEED, BoolParam, EnumParam, IntParam, TextParam
from .dsp import LOOP_QUANTUM, SR, Arr
from .library import SOUNDS, Sound
from .mastering import clean, finish_ends, match_loudness, to_level, trim, write_wav
from .prompts import match_prompt
from .space import SPACES, apply_space
from .synth import Synth

AUTO = "auto"
#: Pitch offsets in semitones that keep consecutive variations apart.
DETUNE = (0.0, -0.9, 0.9, -0.45, 1.3, -1.3, 0.5, -0.15)


@dataclass(frozen=True)
class Settings:
    """User parameters once the description has been interpreted."""

    name: str
    sound: Sound
    space: str
    intensity: float
    size: float
    pitch: float
    seconds: float
    loop: bool


class SfxProvider(Provider):
    model_id = "forge/sfx"
    version = "1.0.1"
    kind = "algorithmic"
    params = (
        EnumParam("category", AUTO, (AUTO, *SOUNDS)),
        TextParam("prompt", "explosion dans une grotte", 200),
        IntParam("variations", 4, 1, 8),
        IntParam("intensity", 60, 0, 100),
        IntParam("size", 50, 0, 100),
        IntParam("pitch", 0, -12, 12),
        EnumParam("space", AUTO, (AUTO, "dry", *SPACES)),
        IntParam("reverb", 50, 0, 100),
        IntParam("durationMs", 0, 0, 20_000),
        BoolParam("loop", True),
        IntParam("variety", 50, 0, 100),
        IntParam("brightness", 0, -12, 12),
        IntParam("stereoWidth", 100, 0, 150),
        SEED,
    )

    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        params = self.validate_params(ctx.params)
        self.check_inputs(ctx)
        settings = _resolve(params)
        ctx.set_stage("processing")
        takes = []
        for index in range(params["variations"]):
            takes.append(_render(settings, params, index))
            ctx.check()
        ctx.set_stage("finalizing")
        outputs = []
        for index, take in enumerate(match_loudness(takes, settings.loop)):
            filename = f"{settings.name}-{index + 1:02d}.wav"
            path = ctx.output_dir / filename
            write_wav(path, take, settings.loop)
            outputs.append(ProviderOutput(path=path, filename=filename))
        if len(outputs) > 1:
            outputs.append(_archive(ctx, settings.name, outputs))
        return outputs


def _resolve(params: dict[str, Any]) -> Settings:
    name, space = params["category"], params["space"]
    intensity, size, pitch = params["intensity"], params["size"], params["pitch"]
    if name == AUTO:
        match = match_prompt(params["prompt"])
        if match is None:
            raise ProviderError(
                "invalid_input",
                "Aucun mot-clé reconnu dans la description. Essayez par exemple « explosion », "
                "« pas dans la neige », « sword clash » ou « coin », ou choisissez une catégorie.",
                retryable=False,
            )
        name = match.category
        intensity = int(np.clip(intensity + match.intensity, 0, 100))
        size = int(np.clip(size + match.size, 0, 100))
        pitch += match.pitch
        if space == AUTO and match.space:
            space = match.space
    sound = SOUNDS[name]
    return Settings(
        name=name,
        sound=sound,
        space=sound.space if space == AUTO else space,
        intensity=intensity / 100,
        size=(size - 50) / 50,
        pitch=float(pitch),
        # Shorter requests than 50 ms cannot carry any recognisable sound.
        seconds=max(params["durationMs"], 50) / 1000 if params["durationMs"] else 0.0,
        loop=sound.loop and params["loop"],
    )


def _render(settings: Settings, params: dict[str, Any], index: int) -> Arr:
    """Renders, places in space and masters one variation."""
    sound = settings.sound
    variety = params["variety"] / 50
    detune = 0.0 if sound.tonal else DETUNE[index] * variety
    # A larger object sounds lower and rings longer.
    freq = 2.0 ** ((settings.pitch + detune) / 12 - 0.75 * settings.size)
    stretch = 2.0 ** (0.4 * settings.size)
    if settings.seconds and not sound.loop:
        stretch = float(np.clip(settings.seconds / sound.seconds, 0.3, 4.0))
    seconds = (settings.seconds or sound.seconds) if sound.loop else sound.seconds * stretch
    n = int(np.ceil(seconds * SR))
    if sound.loop:
        n = max(20, round(n / LOOP_QUANTUM)) * LOOP_QUANTUM
    seed = [params["seed"], zlib.crc32(settings.name.encode()), index]
    synth = Synth(
        rng=np.random.default_rng(seed),
        n=n,
        loop=sound.loop,
        intensity=settings.intensity,
        freq=freq,
        time=stretch,
        variety=variety,
        index=index + params["seed"],
    )
    x = sound.render(synth)
    x = x / (float(np.max(np.abs(x))) + 1e-9)
    # Continuous sounds are always synthesised as circles, then opened if no loop is wanted.
    send = (sound.send or 0.3) * params["reverb"] / 50
    x = apply_space(x, settings.space, send, sound.loop)
    x = clean(x, sound.loop, params["stereoWidth"] / 100, float(params["brightness"]))
    if not sound.loop:
        x = trim(x)
        if settings.seconds:
            size = int(settings.seconds * SR)
            x = np.pad(x[:, :size], ((0, 0), (0, max(0, size - x.shape[1]))))
    target = sound.loudness + 8 * (settings.intensity - 0.5)
    x = to_level(x, target, sound.loop)
    if settings.loop:
        return x
    if sound.loop:
        edge = min(int(1.2 * SR), x.shape[1] // 4)
        x[:, :edge] *= np.sin(np.linspace(0, np.pi / 2, edge)) ** 2
        return finish_ends(x, edge / SR)
    return finish_ends(x, 0.04 if not settings.seconds else 0.12 * settings.seconds)


def _archive(ctx: JobContext, name: str, outputs: list[ProviderOutput]) -> ProviderOutput:
    path = ctx.output_dir / f"{name}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for output in outputs:
            # A fixed date keeps the archive identical for identical settings.
            info = zipfile.ZipInfo(output.filename, (2024, 1, 1, 0, 0, 0))
            archive.writestr(info, output.path.read_bytes())
    return ProviderOutput(path=path, filename=path.name)
