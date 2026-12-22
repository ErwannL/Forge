"""Writes the animated preview, the sprite sheet and its JSON atlas."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .prepare import U8

MAX_SHEET_SIDE = 8192
MAX_SHEET_PIXELS = 36_000_000
#: Pixel art previews are enlarged to about this size, sheets keep the requested scale.
PREVIEW_SIDE = 256
_BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 + 1 / 32


@dataclass(frozen=True)
class Clip:
    name: str
    loop: bool
    frames: list[U8]
    durations: list[int]


def enlarge(frame: U8, scale: int, pixel: bool) -> U8:
    if scale == 1:
        return frame
    if pixel:
        return frame.repeat(scale, 0).repeat(scale, 1)
    image = Image.fromarray(frame).convert("RGBa")
    size = (frame.shape[1] * scale, frame.shape[0] * scale)
    return np.asarray(image.resize(size, Image.Resampling.LANCZOS).convert("RGBA"), dtype=np.uint8)


def grid_shape(clips: list[Clip], width: int, height: int, layout: str) -> tuple[int, int]:
    """(columns, rows). A pack gets one row per animation; too long a row wraps into a grid."""
    count = sum(len(c.frames) for c in clips)
    if len(clips) > 1 and count > len(clips) and len(clips[0].frames) * width <= MAX_SHEET_SIDE:
        return len(clips[0].frames), len(clips)
    if layout == "row" and count * width <= MAX_SHEET_SIDE:
        return count, 1
    columns = min(count, max(1, math.ceil(math.sqrt(count * height / width))))
    return columns, math.ceil(count / columns)


def fit_scale(clips: list[Clip], wanted: int, layout: str) -> int:
    """Largest scale up to `wanted` whose sheet stays loadable by game engines."""
    height, width = clips[0].frames[0].shape[:2]
    for scale in range(wanted, 1, -1):
        columns, rows = grid_shape(clips, width * scale, height * scale, layout)
        w, h = columns * width * scale, rows * height * scale
        if max(w, h) <= MAX_SHEET_SIDE and w * h <= MAX_SHEET_PIXELS:
            return scale
    return 1


def write_sheet(
    clips: list[Clip],
    path: Path,
    atlas: Path,
    *,
    scale: int,
    pixel: bool,
    layout: str,
    pivot: tuple[float, float],
) -> None:
    """PNG sheet and atlas in the "JSON hash" format shared by Aseprite, TexturePacker, Phaser and Pixi."""
    height, width = (int(v) * scale for v in clips[0].frames[0].shape[:2])
    columns, rows = grid_shape(clips, width, height, layout)
    sheet = Image.new("RGBA", (columns * width, rows * height))
    frames: dict[str, Any] = {}
    tags: list[dict[str, Any]] = []
    animations: dict[str, list[str]] = {}
    n = 0
    for clip in clips:
        first = n
        for i, (frame, duration) in enumerate(zip(clip.frames, clip.durations, strict=True)):
            x, y = n % columns * width, n // columns * height
            sheet.paste(Image.fromarray(enlarge(frame, scale, pixel)), (x, y))
            name = f"{clip.name}_{i:02d}"
            animations.setdefault(clip.name, []).append(name)
            frames[name] = {
                "frame": {"x": x, "y": y, "w": width, "h": height},
                "rotated": False,
                "trimmed": False,
                "spriteSourceSize": {"x": 0, "y": 0, "w": width, "h": height},
                "sourceSize": {"w": width, "h": height},
                "pivot": {"x": round(pivot[0], 4), "y": round(pivot[1], 4)},
                "duration": duration,
            }
            n += 1
        tag: dict[str, Any] = {"name": clip.name, "from": first, "to": n - 1, "direction": "forward"}
        if not clip.loop:
            tag["repeat"] = "1"
        tags.append(tag)
    sheet.save(path, format="PNG", optimize=sheet.width * sheet.height < 4_000_000)
    meta = {
        "app": "Forge",
        "version": "1.0",
        "image": path.name,
        "format": "RGBA8888",
        "size": {"w": sheet.width, "h": sheet.height},
        "scale": "1",
        "frameTags": tags,
        "layers": [{"name": "sprite", "opacity": 255, "blendMode": "normal"}],
        "slices": [],
    }
    data = {"frames": frames, "animations": animations, "meta": meta}
    atlas.write_text(json.dumps(data, indent=1), encoding="utf-8")


def write_preview(clips: list[Clip], path: Path, *, scale: int, pixel: bool) -> None:
    frames = [f for clip in clips for f in clip.frames]
    durations = [d for clip in clips for d in clip.durations]
    if pixel and scale == 1:
        scale = max(1, min(12, PREVIEW_SIDE // max(frames[0].shape[:2])))
    elif not pixel:
        scale = 1 if max(frames[0].shape[:2]) * scale > 1024 or len(frames) > 24 else scale
    if path.suffix == ".webp":
        images = [Image.fromarray(enlarge(f, scale, pixel)) for f in frames]
        options: dict[str, Any] = {"lossless": True} if pixel else {"quality": 90, "alpha_quality": 95}
        images[0].save(
            path, save_all=True, append_images=images[1:], duration=durations, loop=0, method=2, **options
        )
        return
    # The sprite itself is opaque; only soft shadows (or antialiased edges) go through the dither.
    paletted = _to_palette([_hard_alpha(f) for f in frames])
    big = [Image.fromarray(p.repeat(scale, 0).repeat(scale, 1)) for p, _ in paletted]
    for image, (_, palette) in zip(big, paletted, strict=True):
        image.putpalette(palette)
    big[0].save(
        path,
        save_all=True,
        append_images=big[1:],
        duration=_centiseconds(durations),
        loop=0,
        disposal=2,
        transparency=255,
        background=255,
        optimize=False,
    )


def _centiseconds(durations: list[int]) -> list[int]:
    """GIF counts in 1/100 s: rounding errors are carried over instead of drifting."""
    out, clock, written = [], 0, 0
    for duration in durations:
        clock += duration
        value = max(20, round((clock - written) / 10) * 10)
        written += value
        out.append(value)
    return out


def _hard_alpha(frame: U8) -> U8:
    alpha = frame[..., 3] / 255.0
    h, w = alpha.shape
    pattern = np.tile(_BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w]
    soft = alpha < 0.5
    keep = np.where(soft, alpha > pattern, True)
    out = frame.copy()
    out[..., 3] = np.where(keep, 255, 0)
    return out


def _to_palette(frames: list[U8]) -> list[tuple[U8, bytes]]:
    """Index images sharing one palette, colour 255 being transparent. Exact when 255 colours suffice."""
    opaque = [f[f[..., 3] > 0][:, :3] for f in frames]
    everything = np.concatenate([*opaque, np.zeros((1, 3), np.uint8)])
    colours, inverse = np.unique(everything, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    if len(colours) > 255:
        strip = Image.fromarray(everything[:: max(1, len(everything) // 400_000)][None])
        reference = strip.quantize(255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        mapped = Image.fromarray(colours[None]).quantize(palette=reference, dither=Image.Dither.NONE)
        table = np.asarray(mapped)[0]
        colours = np.array(reference.getpalette()[:765], np.uint8).reshape(-1, 3)  # type: ignore[index]
        inverse = table[inverse]
    palette = np.zeros((256, 3), np.uint8)
    palette[: len(colours)] = colours
    out, at = [], 0
    for frame, pixels in zip(frames, opaque, strict=True):
        index = np.full(frame.shape[:2], 255, np.uint8)
        index[frame[..., 3] > 0] = inverse[at : at + len(pixels)]
        at += len(pixels)
        out.append((index, palette.tobytes()))
    return out
