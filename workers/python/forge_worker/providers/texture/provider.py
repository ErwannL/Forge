"""Provider for `forge/texture`: parameters, orchestration and output files."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from ..base import JobContext, Provider, ProviderError, ProviderOutput
from ..params import SEED, BoolParam, EnumParam, IntParam
from . import from_image, manmade, masonry, organic
from .field import Arr, Canvas
from .glb import write_glb
from .maps import grade, normals, occlusion, pixel_tile, stylize
from .preview import render, tiled_preview
from .surface import Surface

MATERIALS: dict[str, Callable[[Canvas], Surface]] = {
    "stone-wall": masonry.stone_wall,
    "bricks": masonry.bricks,
    "cobblestone": masonry.cobblestone,
    "paving": masonry.paving,
    "rock": masonry.rock,
    "concrete": masonry.concrete,
    "marble": masonry.marble,
    "ceramic-tiles": masonry.ceramic,
    "roof-tiles": masonry.roof_tiles,
    "wood-planks": organic.wood_planks,
    "bark": organic.bark,
    "grass": organic.grass,
    "dirt": organic.dirt,
    "gravel": organic.gravel,
    "sand": organic.sand,
    "snow": organic.snow,
    "ice": organic.ice,
    "lava": organic.lava,
    "fabric": organic.fabric,
    "leather": organic.leather,
    "metal-plates": manmade.metal_plates,
    "diamond-plate": manmade.diamond_plate,
    "rusted-metal": manmade.rusted_metal,
    "sci-fi-panels": manmade.scifi_panels,
}

TINTS = {
    "none": "808080",
    "red": "a83228",
    "orange": "c8702a",
    "yellow": "d0ab3c",
    "green": "4f8a3a",
    "teal": "2f8a86",
    "blue": "3a62ac",
    "purple": "7848a0",
    "pink": "c86a92",
    "brown": "76502f",
    "black": "2b2b2e",
    "white": "dcdad4",
}

#: finish -> (mean roughness, metallic); None keeps the material's own metalness
FINISHES: dict[str, tuple[float, float | None]] = {
    "matte": (0.92, None),
    "satin": (0.5, None),
    "glossy": (0.16, None),
    "metal": (0.34, 1.0),
}


class TextureProvider(Provider):
    model_id = "forge/texture"
    version = "1.0.0"
    kind = "algorithmic"
    min_inputs = 0
    max_inputs = 1
    params = (
        EnumParam("source", "auto", ("auto", "procedural", "image")),
        EnumParam("material", "stone-wall", tuple(MATERIALS)),
        EnumParam("resolution", "1024", ("256", "512", "1024", "2048")),
        IntParam("scale", 100, 40, 300),
        IntParam("wear", 40, 0, 100),
        IntParam("relief", 100, 0, 250),
        IntParam("stylize", 0, 0, 100),
        EnumParam("pixelTile", "off", ("off", "16", "32", "64", "128")),
        IntParam("pixelColors", 16, 4, 64),
        EnumParam("tint", "none", tuple(TINTS)),
        IntParam("tintStrength", 70, 0, 100),
        IntParam("hue", 0, -180, 180),
        IntParam("saturation", 100, 0, 200),
        IntParam("brightness", 100, 40, 160),
        EnumParam("finish", "auto", ("auto", *FINISHES)),
        EnumParam("seamMethod", "layout", ("layout", "patches")),
        IntParam("flattenLight", 80, 0, 100),
        BoolParam("invertRelief", False),
        EnumParam("normalFormat", "opengl", ("opengl", "directx")),
        SEED,
    )

    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        p = self.validate_params(ctx.params)
        self.check_inputs(ctx)
        if p["source"] == "image" and not ctx.inputs:
            raise ProviderError("invalid_input", "This mode needs an input image", retryable=False)
        use_image = bool(ctx.inputs) and p["source"] != "procedural"
        ctx.check()
        ctx.set_stage("processing")
        size, density = int(p["resolution"]), p["scale"] / 100
        if use_image:
            surface = from_image.image_surface(
                ctx.inputs[0],
                size,
                density,
                p["seamMethod"],
                p["flattenLight"],
                p["seed"],
                p["invertRelief"],
                ctx.check,
            )
            name = "image"
        else:
            name = p["material"]
            surface = MATERIALS[name](Canvas(size, p["seed"], density, p["wear"] / 100))
        ctx.check()
        surface, tile = _finish(surface, p)
        ctx.check()
        return _export(ctx, p, name, surface, tile)


def _finish(s: Surface, p: dict[str, Any]) -> tuple[Surface, Image.Image | None]:
    """User adjustments, in the order an artist would apply them."""
    strength = p["tintStrength"] if p["tint"] != "none" else 0
    s = stylize(s, p["stylize"] / 100)
    s.color = grade(s.color, TINTS[p["tint"]], strength, p["hue"], p["saturation"], p["brightness"])
    if s.emissive is not None:
        s.emissive = grade(s.emissive, TINTS[p["tint"]], strength, p["hue"], p["saturation"], 100)
    if p["finish"] != "auto":
        roughness, metallic = FINISHES[p["finish"]]
        s.rough = np.clip(roughness + (s.rough - s.rough.mean()) * 0.7, 0.04, 1)
        if metallic is not None:
            s.metal = np.full_like(s.rough, metallic)
    tile = None
    if p["pixelTile"] != "off":
        s, tile = pixel_tile(s, int(p["pixelTile"]), p["pixelColors"])
    s.depth *= p["relief"] / 100
    return s, tile


def _bytes(a: Arr) -> Arr:
    return np.asarray(np.clip(a, 0, 1) * 255 + 0.5, np.uint8)


def _png(img: Image.Image) -> bytes:
    buffer = BytesIO()
    img.save(buffer, "PNG", compress_level=5)
    return buffer.getvalue()


def _export(
    ctx: JobContext, p: dict[str, Any], name: str, s: Surface, tile: Image.Image | None
) -> list[ProviderOutput]:
    relief = (s.height * s.depth).astype(np.float32)
    metal = np.zeros_like(relief) if s.metal is None else np.asarray(s.metal, np.float32)
    ao = occlusion(relief)
    ctx.check()
    normal = normals(relief) * 0.5 + 0.5
    if tile is None:
        preview = render(s.color, relief, s.rough, metal, ao, s.emissive, ctx.check)
    else:
        preview = tiled_preview(tile)
    ctx.check()

    base_img = Image.fromarray(_bytes(s.color), "RGB")
    normal_gl = Image.fromarray(_bytes(normal), "RGB")
    normal_img = normal_gl
    if p["normalFormat"] == "directx":
        red, green, blue = normal_gl.split()
        normal_img = Image.merge("RGB", (red, ImageOps.invert(green), blue))
    orm = Image.fromarray(_bytes(np.stack([ao, s.rough, metal], -1)), "RGB")
    emissive = None if s.emissive is None else Image.fromarray(_bytes(s.emissive), "RGB")
    low, high = float(relief.min()), float(relief.max())
    height16 = ((relief - low) / max(high - low, 1e-9) * 65535 + 0.5).astype(np.uint16)

    out = ctx.output_dir
    preview.save(out / "preview.png", "PNG")
    write_glb(
        out / f"{name}.glb", name, relief, base_img, normal_gl, orm, emissive, hard_pixels=tile is not None
    )
    ctx.check()
    ao_img, rough_img, metal_img = orm.split()
    files = {
        f"{name}_basecolor.png": _png(base_img),
        f"{name}_normal_{p['normalFormat']}.png": _png(normal_img),
        f"{name}_roughness.png": _png(rough_img),
        f"{name}_metallic.png": _png(metal_img),
        f"{name}_ao.png": _png(ao_img),
        f"{name}_height.png": _png(Image.fromarray(height16)),
        f"{name}_orm.png": _png(orm),
    }
    if emissive is not None:
        files[f"{name}_emissive.png"] = _png(emissive)
    singles = [f"{name}_basecolor.png", f"{name}_normal_{p['normalFormat']}.png"]
    if tile is not None:
        singles[0] = f"{name}_tile_{tile.width}px.png"
        files[singles[0]] = _png(tile)
    ctx.check()
    readme = {
        "name": name,
        "resolution": s.color.shape[0],
        "normalFormat": p["normalFormat"],
        "heightRangeInTileUnits": round(high - low, 6),
        "colorSpace": {"basecolor, emissive": "sRGB", "others": "linear"},
        "ormChannels": {"r": "ambient occlusion", "g": "roughness", "b": "metallic"},
        "parameters": p,
    }
    files["material.json"] = json.dumps(readme, indent=2).encode()
    _write_zip(out / f"{name}-pbr-maps.zip", files)
    for file in singles:
        (out / file).write_bytes(files[file])
    order = ["preview.png", f"{name}.glb", f"{name}-pbr-maps.zip", *singles]
    return [ProviderOutput(path=out / file, filename=file) for file in order]


def _write_zip(path: Path, files: dict[str, bytes]) -> None:
    """Fixed timestamps keep the archive reproducible."""
    with zipfile.ZipFile(path, "w") as archive:
        for file, data in files.items():
            info = zipfile.ZipInfo(file, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED if file.endswith(".png") else zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
