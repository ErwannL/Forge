"""Z-Image-Turbo, prompt to image, through the diffusers ZImagePipeline, with game-asset finishing.

Checked against diffusers 0.43.0 and the model card on 2026-12-22. Not yet run on a real GPU.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from PIL import Image

from ..base import JobContext, Provider, ProviderError, ProviderOutput
from ..cutout import remove_background
from ..params import SEED, BoolParam, EnumParam, IntParam, TextParam
from ..pixelate import PixelateProvider
from .runtime import (
    MODELS,
    import_heavy,
    inference,
    pick_dtype,
    place_diffusers,
    require_cuda,
    run_diffusers,
)

_REQUIREMENTS = "z-image"
_REPO = "Tongyi-MAI/Z-Image-Turbo"
_REVISION = "f332072aa78be7aecdf3ee76d5c247082da564a6"
#: Weights (6B transformer and its text encoder) exceed 16 GB together: smaller cards swap the parts.
_FULL_VRAM_GIB = 23.0
#: The card's setting: 9 scheduler steps give 8 network evaluations. Turbo is used without guidance.
_STEPS = 9

_SIZES = {"square": (1024, 1024), "portrait": (832, 1216), "landscape": (1216, 832)}
_BACKDROP = "isolated on a plain flat uniform light gray background, no cast shadow, no scenery, no text"
#: Prompt suffixes. Turbo ignores negative prompts, so constraints are stated positively here.
STYLES = {
    "sprite": f"2D video game sprite, one single full-body subject, centered, clear silhouette, {_BACKDROP}",
    "icon": f"video game inventory icon, one single object, centered, bold readable shape, {_BACKDROP}",
    "characterSheet": (
        "character design sheet, the same character shown in front view, side view and back view, "
        f"neutral pose, consistent costume and proportions, {_BACKDROP}"
    ),
    "concept": "video game concept art, strong composition, atmospheric lighting, detailed environment",
    "tile": (
        "seamless tileable game texture, flat top-down view, even lighting, uniform detail density, "
        "filling the whole frame, no border, no text"
    ),
    "free": "",
}


def _load() -> Any:
    torch = require_cuda(_REQUIREMENTS)
    diffusers = import_heavy("diffusers", _REQUIREMENTS)
    pipe = diffusers.ZImagePipeline.from_pretrained(_REPO, revision=_REVISION, torch_dtype=pick_dtype(torch))
    return place_diffusers(pipe, full_vram_gib=_FULL_VRAM_GIB)


class ZImageProvider(Provider):
    model_id = "tongyi/z-image-turbo"
    version = "1.0.0"
    kind = "ai"
    params = (
        TextParam("prompt", "", 1200),
        EnumParam("style", "sprite", tuple(STYLES)),
        EnumParam("format", "square", tuple(_SIZES)),
        IntParam("variants", 1, 1, 4),
        BoolParam("removeBackground", True),
        BoolParam("pixelArt", False),
        IntParam("spriteSize", 64, 16, 256),
        IntParam("paletteColors", 16, 2, 64),
        SEED,
    )

    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        params = self.validate_params(ctx.params)
        self.check_inputs(ctx)
        subject = params["prompt"].strip()
        if not subject:
            raise ProviderError("invalid_input", "Describe the image to generate", retryable=False)
        prompt = ", ".join(part for part in (subject.rstrip(" .,"), STYLES[params["style"]]) if part)
        width, height = _SIZES[params["format"]]

        torch = require_cuda(_REQUIREMENTS)
        images: list[ProviderOutput] = []
        pixels: list[ProviderOutput] = []
        with inference(self.model_id):
            pipe = MODELS.get(_REPO, _load)
            ctx.check()
            ctx.set_stage("processing")
            for index in range(params["variants"]):
                seed = (params["seed"] + index) % (SEED.max + 1)
                image = run_diffusers(
                    ctx,
                    pipe,
                    prompt=prompt,
                    width=width,
                    height=height,
                    num_inference_steps=_STEPS,
                    guidance_scale=0.0,
                    generator=torch.Generator("cuda").manual_seed(seed),
                ).images[0]
                images.append(_finish(ctx, image, params, f"image-{index + 1}"))
                ctx.check()
                if params["pixelArt"]:
                    pixels.append(_pixelate(ctx, images[-1].path, params, f"pixel-art-{index + 1}"))
                    ctx.check()
        return pixels + images


def _finish(ctx: JobContext, image: Image.Image, params: dict[str, Any], stem: str) -> ProviderOutput:
    if params["removeBackground"] and params["style"] not in ("concept", "tile"):
        image = remove_background(image, tolerance=24)
    path = ctx.output_dir / f"{stem}.png"
    image.save(path, format="PNG", optimize=True)
    return ProviderOutput(path=path, filename=f"{stem}.png")


def _pixelate(ctx: JobContext, source: Path, params: dict[str, Any], stem: str) -> ProviderOutput:
    folder = ctx.output_dir / stem
    folder.mkdir()
    settings = {name: params[name] for name in ("spriteSize", "paletteColors")}
    # The cut-out was already decided above: a texture or a scene must keep its borders.
    job = replace(ctx, params={**settings, "background": "keep"}, inputs=[source], output_dir=folder)
    return ProviderOutput(path=PixelateProvider().run(job)[0].path, filename=f"{stem}.png")
