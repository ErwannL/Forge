from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from forge_worker.providers.base import JobContext, ProviderError
from forge_worker.providers.cutout import oklab_to_srgb
from forge_worker.providers.pixelate import PixelateProvider
from forge_worker.providers.pixelate.downscale import native_grid, sample_grid
from forge_worker.providers.pixelate.palettes import FIXED_PALETTES, fixed_palette


def convert(tmp_path: Path, image: Image.Image, name: str = "in.png", **params: Any) -> Image.Image:
    source, out = tmp_path / name, tmp_path / "out"
    image.save(source)
    out.mkdir(exist_ok=True)
    ctx = JobContext("j", params, [source], out, time.monotonic() + 60)
    outputs = PixelateProvider().run(ctx)
    with Image.open(outputs[0].path) as result:
        assert result.format == "PNG"
        return result.convert("RGBA")


def colours(image: Image.Image) -> set[tuple[int, ...]]:
    pixels = np.asarray(image).reshape(-1, 4)
    return {tuple(p) for p in pixels[pixels[:, 3] > 0].tolist()}


def scene() -> Image.Image:
    """Noisy gradient picture, without a plain backdrop."""
    y, x = np.mgrid[0:240, 0:320]
    rgb = np.stack([x * 0.8, y, 255 - x * 0.7], axis=-1)
    rgb[60:180, 100:220] = (230, 60, 40)
    rgb += np.random.default_rng(0).normal(0, 10, rgb.shape)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")


def character() -> Image.Image:
    image = Image.new("RGB", (400, 400), (250, 250, 250))
    draw = ImageDraw.Draw(image)
    draw.ellipse((100, 40, 300, 240), fill=(240, 190, 150))
    draw.rectangle((130, 230, 270, 370), fill=(60, 90, 200))
    for x in (160, 225):
        draw.ellipse((x, 120, x + 14, 150), fill=(20, 20, 30))
    return image


SPRITE = np.random.default_rng(5).integers(0, 4, (14, 12))
SPRITE_RGB = np.array([[20, 20, 40], [220, 60, 50], [250, 230, 200], [60, 90, 190]], dtype=np.uint8)[SPRITE]


def test_size_palette_and_hard_alpha(tmp_path: Path) -> None:
    result = convert(tmp_path, scene(), background="keep", spriteSize=64, paletteColors=6)
    assert result.size == (64, 48)
    assert len(colours(result)) <= 6
    assert set(np.unique(np.asarray(result)[..., 3])) <= {0, 255}


def test_output_scale_is_nearest(tmp_path: Path) -> None:
    small = convert(tmp_path, scene(), background="keep", spriteSize=32)
    large = convert(tmp_path, scene(), background="keep", spriteSize=32, outputScale=4)
    assert large.tobytes() == small.resize((128, 96), Image.Resampling.NEAREST).tobytes()


def test_noise_becomes_clean_clusters(tmp_path: Path) -> None:
    pixels = np.asarray(convert(tmp_path, scene(), background="keep", spriteSize=64, paletteColors=8)).astype(
        int
    )[..., :3]
    changes = (np.abs(np.diff(pixels, axis=1)).max(axis=2) > 0).mean()
    assert changes < 0.12
    block = pixels[16:32, 30:40].reshape(-1, 3)
    assert len(np.unique(block, axis=0)) <= 2


def test_cutout_keeps_eyes_and_adds_an_outline(tmp_path: Path) -> None:
    plain = convert(tmp_path, character(), spriteSize=48, outline="none")
    black = convert(tmp_path, character(), spriteSize=48, outline="black", paletteColors=6)
    assert len(colours(black)) <= 6
    assert plain.getpixel((0, 0))[3] == 0  # type: ignore[index]
    assert max(plain.size) == max(black.size) == 48
    pixels = np.asarray(plain).astype(int)
    face = pixels[8:20]
    dark = (face[..., :3].max(axis=2) < 70) & (face[..., 3] > 0)
    assert dark[:, : face.shape[1] // 2].any() and dark[:, face.shape[1] // 2 :].any()

    ink = np.asarray(black).astype(int)
    solid = np.pad(ink[..., 3] > 0, 1)
    inner = solid[:-2, 1:-1] & solid[2:, 1:-1] & solid[1:-1, :-2] & solid[1:-1, 2:]
    rim = (ink[..., 3] > 0) & ~inner
    assert ink[rim][:, :3].max() < 40


def test_thin_strokes_survive(tmp_path: Path) -> None:
    image = Image.new("RGB", (640, 640), (120, 180, 120))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 640, 200), fill=(90, 120, 220))
    draw.line((303, 0, 303, 640), fill=(15, 10, 20), width=4)
    pixels = np.asarray(convert(tmp_path, image, spriteSize=64, background="keep")).astype(int)
    dark = pixels[..., :3].max(axis=2) < 90
    assert (dark.sum(axis=1) == 1).mean() > 0.95


@pytest.mark.parametrize("scale", [5, 16, 37])
def test_recovers_enlarged_pixel_art(tmp_path: Path, scale: int) -> None:
    sprite = Image.fromarray(SPRITE_RGB, "RGB")
    big = sprite.resize((12 * scale, 14 * scale), Image.Resampling.NEAREST)
    result = convert(tmp_path, big, background="keep")
    assert result.size == (12, 14)
    assert np.abs(np.asarray(result).astype(int)[..., :3] - SPRITE_RGB).max() <= 2


def test_recovers_a_blurry_fractional_grid() -> None:
    sprite = Image.fromarray(SPRITE_RGB, "RGB").convert("RGBA")
    big = np.asarray(sprite.resize((250, 292), Image.Resampling.NEAREST))
    grid = native_grid(big)
    assert grid is not None and grid[0] == pytest.approx(20.85, abs=0.2)
    assert sample_grid(big, grid).shape == (14, 12, 4)
    assert native_grid(np.asarray(scene().convert("RGBA"))) is None


@pytest.mark.parametrize("name", FIXED_PALETTES)
def test_fixed_palettes(tmp_path: Path, name: str) -> None:
    result = convert(
        tmp_path, scene(), background="keep", spriteSize=32, palette=name, dither=50, paletteColors=64
    )
    allowed = {tuple(c) for c in oklab_to_srgb(fixed_palette(name)).tolist()}
    assert {c[:3] for c in colours(result)} <= allowed
    assert len(colours(result)) >= 2


def test_dither_mixes_neighbouring_colours(tmp_path: Path) -> None:
    ramp = Image.fromarray(np.tile(np.linspace(0, 255, 512).astype(np.uint8), (256, 1)), "L").convert("RGB")
    settings: dict[str, Any] = {"palette": "one-bit", "background": "keep"}
    flat = np.asarray(convert(tmp_path, ramp, **settings))[..., 0]
    mixed = np.asarray(convert(tmp_path, ramp, dither=100, **settings))[..., 0]
    assert np.count_nonzero(np.diff(flat.astype(int), axis=1)) == flat.shape[0]
    levels = (mixed > 128).mean(axis=0)
    assert np.unique(levels).size >= 5


def test_deterministic(tmp_path: Path) -> None:
    first = convert(tmp_path, character(), dither=30)
    assert convert(tmp_path, character(), dither=30).tobytes() == first.tobytes()


@pytest.mark.parametrize(
    "image",
    [
        Image.new("RGB", (1, 1), "red"),
        Image.new("RGB", (900, 2), "red"),
        Image.new("RGBA", (300, 300), (0, 0, 0, 0)),
        Image.new("L", (3000, 2500), 128),
        Image.new("1", (40, 40)),
    ],
    ids=["pixel", "thin", "transparent", "huge", "bilevel"],
)
@pytest.mark.parametrize("extra", [{}, {"background": "remove", "outline": "black", "palette": "nes"}])
def test_edge_images(tmp_path: Path, image: Image.Image, extra: dict[str, Any]) -> None:
    result = convert(tmp_path, image, **extra)
    assert 1 <= max(result.size) <= 64


@pytest.mark.parametrize(
    "params",
    [
        {"spriteSize": 8},
        {"spriteSize": True},
        {"paletteColors": 999},
        {"dither": "yes"},
        {"palette": "unknown"},
        {"pixelSize": 8},
    ],
)
def test_rejects_invalid_params(params: dict[str, Any]) -> None:
    with pytest.raises(ProviderError) as exc:
        PixelateProvider().validate_params(params)
    assert exc.value.code == "invalid_input" and not exc.value.retryable


def test_rejects_non_image_input(tmp_path: Path) -> None:
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    for inputs in ([bad], []):
        with pytest.raises(ProviderError) as exc:
            PixelateProvider().run(JobContext("j", {}, inputs, tmp_path, time.monotonic() + 60))
        assert exc.value.code == "invalid_input"


def test_honours_deadline(tmp_path: Path) -> None:
    source = tmp_path / "in.png"
    scene().save(source)
    with pytest.raises(ProviderError) as exc:
        PixelateProvider().run(JobContext("j", {}, [source], tmp_path, time.monotonic() - 1))
    assert exc.value.code == "timeout"
