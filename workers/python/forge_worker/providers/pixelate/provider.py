"""Provider wiring: parameters, processing order and output."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ..base import JobContext, Provider, ProviderOutput
from ..cutout import (
    Floats,
    Mask,
    has_plain_background,
    has_transparency,
    oklab_to_srgb,
    remove_background,
    srgb_to_oklab,
)
from ..imaging import load_rgba
from ..params import BoolParam, EnumParam, IntParam
from . import cleanup, downscale, quantize
from .palettes import FIXED_PALETTES, fixed_palette, into_gamut, ramp_shift

#: Larger inputs are reduced first; a sprite never needs more.
_MAX_SIDE = 2048
#: Contrast and saturation added at the neutral setting: small sprites need more punch than photos.
_BASE_BOOST = 0.15
_INK = np.array([[14, 10, 20]], dtype=np.uint8)


class PixelateProvider(Provider):
    model_id = "forge/pixelate"
    version = "2.0.0"
    kind = "algorithmic"
    min_inputs = 1
    max_inputs = 1
    params = (
        IntParam("spriteSize", 64, 16, 256),
        EnumParam("palette", "auto", ("auto", *FIXED_PALETTES)),
        IntParam("paletteColors", 16, 2, 64),
        EnumParam("background", "auto", ("auto", "keep", "remove")),
        EnumParam("outline", "selective", ("none", "selective", "black")),
        IntParam("dither", 0, 0, 100),
        IntParam("contrast", 0, -100, 100),
        IntParam("saturation", 0, -100, 100),
        IntParam("outputScale", 1, 1, 16),
        IntParam("detail", 60, 0, 100),
        IntParam("smoothing", 50, 0, 100),
        IntParam("hueShift", 40, 0, 100),
        BoolParam("cleanup", True),
        BoolParam("nativeGrid", True),
    )

    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        params = self.validate_params(ctx.params)
        self.check_inputs(ctx)
        ctx.set_stage("processing")
        image = load_rgba(ctx.inputs[0])
        ctx.check()

        native = self._recover_grid(image, params)
        if native is not None:
            image = native
        elif max(image.size) > _MAX_SIDE:
            image.thumbnail((_MAX_SIDE, _MAX_SIDE), Image.Resampling.BOX, reducing_gap=2.0)
        ctx.check()
        mode = params["background"]
        if native is not None:
            image = image if mode == "keep" else cleanup.drop_flat_background(image)
        elif mode == "remove" or (mode == "auto" and has_plain_background(image)):
            image = remove_background(image)
        cut = has_transparency(image)
        if cut:
            box = image.getchannel("A").point(lambda a: 255 if a >= 128 else 0).getbbox()
            image = image.crop(box) if box else image
        ctx.check()

        # Recovered pixel art already has the outline its author wanted.
        outlines = ("black",) if native is not None else ("black", "selective")
        margin = 1 if cut and params["outline"] in outlines else 0
        cells, solid = self._cells(ctx, image, params, native is not None, margin)
        ctx.check()
        rgba = self._colour(cells, solid, params, margin, native is not None)
        ctx.check()

        ctx.set_stage("finalizing")
        sprite = Image.fromarray(rgba, "RGBA")
        scale = params["outputScale"]
        if scale > 1:
            sprite = sprite.resize((sprite.width * scale, sprite.height * scale), Image.Resampling.NEAREST)
        out = ctx.output_dir / "pixel-art.png"
        sprite.save(out, format="PNG", optimize=True)
        return [ProviderOutput(path=out, filename="pixel-art.png")]

    @staticmethod
    def _recover_grid(image: Image.Image, params: dict[str, Any]) -> Image.Image | None:
        """The original sprite when the input is enlarged (or not enlarged) pixel art."""
        if not params["nativeGrid"]:
            return None
        pixels = np.asarray(image, dtype=np.uint8)
        grid = downscale.native_grid(pixels) if max(image.size) <= 2 * _MAX_SIDE else None
        if grid is not None:
            sprite = Image.fromarray(downscale.sample_grid(pixels, grid), "RGBA")
        elif max(image.size) <= params["spriteSize"]:
            sprite = image
        else:
            return None
        # Resizing real pixel art ruins it: a slightly larger native size is kept.
        return sprite if max(sprite.size) <= 1.5 * params["spriteSize"] else None

    @staticmethod
    def _cells(
        ctx: JobContext, image: Image.Image, params: dict[str, Any], native: bool, margin: int
    ) -> tuple[Floats, Mask]:
        if native:
            pixels = np.asarray(image, dtype=np.uint8)
            return srgb_to_oklab(pixels[..., :3]), pixels[..., 3] >= 128
        size = downscale.fit_size(image.size, params["spriteSize"] - 2 * margin)
        lab, alpha, step = downscale.to_cells(image, size)
        ctx.check()
        lab = downscale.flatten(lab, alpha, params["smoothing"] / 100, step)
        ctx.check()
        lab, alpha = downscale.align(lab, alpha, step)
        cells, coverage = downscale.condense(lab, alpha, step, params["detail"] / 100)
        return cells, cleanup.silhouette(coverage)

    @staticmethod
    def _colour(
        cells: Floats, solid: Mask, params: dict[str, Any], margin: int, native: bool
    ) -> NDArray[np.uint8]:
        rgba = np.zeros((cells.shape[0] + 2 * margin, cells.shape[1] + 2 * margin, 4), dtype=np.uint8)
        if not solid.any():
            return rgba
        boost = 0.0 if native else _BASE_BOOST
        contrast, saturation = params["contrast"] / 100 + boost, params["saturation"] / 100 + boost
        if not native:
            cells = quantize.sharpen(cells, solid, params["detail"] / 100)
        cells = quantize.grade(cells, solid, contrast, saturation)
        count = params["paletteColors"]
        name = params["palette"]
        if name == "auto":
            # A black outline needs its own colour: one slot of the palette is kept for it.
            ink = bool(margin) and params["outline"] == "black"
            palette = quantize.extract_palette(cells, solid, count - ink)
        else:
            palette = fixed_palette(name)
            cells = quantize.adapt_to_palette(cells, solid, palette)
            palette = quantize.reduce_palette(cells, solid, palette, count)
        if margin:
            cells = np.pad(cells, ((1, 1), (1, 1), (0, 0)), mode="edge")
            solid = np.pad(solid, 1)

        if params["dither"] and len(palette) > 1:
            labels = quantize.dither(cells, palette, params["dither"] / 100)
        else:
            tidy = params["cleanup"] and not native
            labels = quantize.assign(cells, solid, palette, 1.0 if tidy else 0.0)
            if tidy:
                labels = cleanup.remove_strays(labels, solid, palette)
                labels = cleanup.straighten(labels, solid, palette)
        if name == "auto":
            palette = into_gamut(palette if native else ramp_shift(palette, params["hueShift"] / 100))
            if ink:
                palette = np.vstack([palette, srgb_to_oklab(_INK)])
        if margin:
            labels, solid = cleanup.add_outline(labels, solid, palette, params["outline"] == "selective")
        rgba[solid, :3] = oklab_to_srgb(palette)[labels[solid]]
        rgba[solid, 3] = 255
        return rgba
