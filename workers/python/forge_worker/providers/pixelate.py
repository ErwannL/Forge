"""Deterministic pixel-art conversion. Algorithmic CPU processing, NOT an AI model."""

from __future__ import annotations

from typing import Any

from PIL import Image, ImageChops, UnidentifiedImageError

from .base import JobContext, Provider, ProviderError, ProviderOutput

_INT_BOUNDS = {"pixelSize": (2, 64), "paletteColors": (2, 256), "outputScale": (1, 8)}
_DEFAULTS: dict[str, Any] = {
    "pixelSize": 8,
    "paletteColors": 16,
    "outputScale": 1,
    "dither": False,
    "transparentBackground": False,
}


class PixelateProvider(Provider):
    model_id = "forge/pixelate"
    version = "1.0.0"
    kind = "algorithmic"

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        unknown = set(params) - set(_DEFAULTS)
        if unknown:
            raise ProviderError("invalid_input", f"Unknown parameters: {sorted(unknown)}", retryable=False)
        merged = {**_DEFAULTS, **params}
        for name, (lo, hi) in _INT_BOUNDS.items():
            value = merged[name]
            if not isinstance(value, int) or isinstance(value, bool) or not lo <= value <= hi:
                raise ProviderError(
                    "invalid_input", f"{name} must be an integer in [{lo}, {hi}]", retryable=False
                )
        for name in ("dither", "transparentBackground"):
            if not isinstance(merged[name], bool):
                raise ProviderError("invalid_input", f"{name} must be a boolean", retryable=False)
        return merged

    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        params = self.validate_params(ctx.params)
        if len(ctx.inputs) != 1:
            raise ProviderError("invalid_input", "Exactly one input image is required", retryable=False)
        ctx.set_stage("processing")
        try:
            with Image.open(ctx.inputs[0]) as src:
                src.load()
                image = src.convert("RGBA")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise ProviderError("invalid_input", f"Unreadable image: {exc}", retryable=False) from exc
        ctx.check()

        px = params["pixelSize"]
        small_size = (max(1, image.width // px), max(1, image.height // px))
        # BOX resampling averages each source block: the classic pixelation look.
        small = image.resize(small_size, Image.Resampling.BOX)
        alpha = small.getchannel("A").point(lambda a: 255 if a >= 128 else 0)
        ctx.check()

        dither = Image.Dither.FLOYDSTEINBERG if params["dither"] else Image.Dither.NONE
        quantized = small.convert("RGB").quantize(
            colors=params["paletteColors"], method=Image.Quantize.MEDIANCUT, dither=dither
        )
        result = quantized.convert("RGBA")
        result.putalpha(alpha)

        if params["transparentBackground"]:
            result.putalpha(ImageChops.multiply(alpha, _differs_from_corner(result.convert("RGB"))))
        ctx.check()

        scale = params["outputScale"]
        if scale > 1:
            result = result.resize((result.width * scale, result.height * scale), Image.Resampling.NEAREST)

        out = ctx.output_dir / "pixel-art.png"
        result.save(out, format="PNG", optimize=True)
        return [ProviderOutput(path=out, filename="pixel-art.png")]


def _differs_from_corner(rgb: Image.Image) -> Image.Image:
    """Mask that is 255 where a pixel differs from the top-left pixel's color, 0 elsewhere."""
    corner = rgb.getpixel((0, 0))
    diff = ImageChops.difference(rgb, Image.new("RGB", rgb.size, corner))
    r, g, b = diff.split()
    return ImageChops.lighter(ImageChops.lighter(r, g), b).point(lambda v: 255 if v else 0)
