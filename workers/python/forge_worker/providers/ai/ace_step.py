"""ACE-Step 1.5 XL, text and lyrics to music, through the diffusers AceStepPipeline.

Checked against diffusers 0.43.0 and the model cards on 2026-12-22. Not yet run on a real GPU.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..base import JobContext, Provider, ProviderError, ProviderOutput
from ..params import SEED, BoolParam, EnumParam, IntParam, TextParam
from . import audio
from .runtime import (
    MODELS,
    import_heavy,
    inference,
    pick_dtype,
    place_diffusers,
    require_cuda,
    run_diffusers,
)

_REQUIREMENTS = "ace-step"
#: quality option -> repository, pinned revision, steps, guidance (from each model card).
_VARIANTS: dict[str, tuple[str, str, int, float]] = {
    "fast": ("ACE-Step/acestep-v15-xl-turbo-diffusers", "200ba991ae448051e14b0183157e35c2d27c9fb0", 8, 1.0),
    "high": ("ACE-Step/acestep-v15-xl-sft-diffusers", "4bf7b60a63b27144f539f980927eeb89f5f912b0", 50, 7.0),
}
#: The project states that the XL models need at least 20 GB without offload.
_FULL_VRAM_GIB = 19.0
#: Lowest tempo the model was trained on; 0 leaves the choice to the model.
_MIN_BPM = 30
_LUFS = -14.0

LANGUAGES = ("fr", "en", "es", "de", "it", "pt", "nl", "pl", "ru", "ja", "ko", "zh")
_TONICS = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
KEYS = ("auto", *(f"{tonic} {mode}" for mode in ("major", "minor") for tonic in _TONICS))


def _load(repo: str, revision: str) -> Any:
    torch = require_cuda(_REQUIREMENTS)
    diffusers = import_heavy("diffusers", _REQUIREMENTS)
    pipe = diffusers.AceStepPipeline.from_pretrained(repo, revision=revision, torch_dtype=pick_dtype(torch))
    pipe.vae.enable_tiling()
    return place_diffusers(pipe, full_vram_gib=_FULL_VRAM_GIB)


class AceStepProvider(Provider):
    model_id = "ace-step/ace-step-1.5"
    version = "1.5.0"
    kind = "ai"
    params = (
        TextParam("prompt", "", 600),
        BoolParam("instrumental", True),
        TextParam("lyrics", "", 4000),
        EnumParam("language", "fr", LANGUAGES),
        IntParam("duration", 60, 10, 300),
        EnumParam("quality", "fast", tuple(_VARIANTS)),
        IntParam("bpm", 0, 0, 300),
        EnumParam("key", "auto", KEYS),
        EnumParam("timeSignature", "auto", ("auto", "2", "3", "4", "6")),
        SEED,
    )

    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        params = self.validate_params(ctx.params)
        self.check_inputs(ctx)
        prompt, lyrics = params["prompt"].strip(), params["lyrics"].strip()
        if not prompt:
            raise ProviderError("invalid_input", "Describe the music to generate", retryable=False)
        if not params["instrumental"] and not lyrics:
            raise ProviderError("invalid_input", "A sung track needs lyrics", retryable=False)
        if 0 < params["bpm"] < _MIN_BPM:
            raise ProviderError("invalid_input", f"bpm must be 0 or at least {_MIN_BPM}", retryable=False)

        torch = require_cuda(_REQUIREMENTS)
        repo, revision, steps, guidance = _VARIANTS[params["quality"]]
        with inference(self.model_id):
            pipe = MODELS.get(repo, lambda: _load(repo, revision))
            ctx.check()
            ctx.set_stage("processing")
            result = run_diffusers(
                ctx,
                pipe,
                prompt=prompt,
                lyrics="[Instrumental]" if params["instrumental"] else lyrics,
                vocal_language="unknown" if params["instrumental"] else params["language"],
                audio_duration=float(params["duration"]),
                num_inference_steps=steps,
                guidance_scale=guidance,
                shift=3.0,
                bpm=params["bpm"] or None,
                keyscale=None if params["key"] == "auto" else params["key"],
                timesignature=None if params["timeSignature"] == "auto" else params["timeSignature"],
                generator=torch.Generator("cuda").manual_seed(params["seed"]),
                output_type="np",
            )
        ctx.check()
        # (batch, channels, samples) -> (samples, channels)
        track = np.asarray(result.audios[0], dtype=np.float64).T
        if not np.isfinite(track).all() or not np.abs(track).max(initial=0.0) > 1e-4:
            raise ProviderError(
                "model_error", "The model produced a silent or invalid track", retryable=False
            )
        rate = int(pipe.sample_rate)
        path = ctx.output_dir / "music.wav"
        audio.write_wav(path, audio.normalize(track, rate, lufs=_LUFS), rate)
        return [ProviderOutput(path=path, filename="music.wav")]
