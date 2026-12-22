from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from forge_worker.providers.cutout import (
    has_plain_background,
    has_transparency,
    oklab_to_srgb,
    remove_background,
    srgb_to_oklab,
)


def ball(size: int = 200, noise: float = 0.0) -> tuple[Image.Image, np.ndarray]:
    """A red ball on a blue gradient with a hard edge, and its true mask."""
    y, x = np.mgrid[0:size, 0:size] / size
    rgb = np.stack([90 + 60 * y, 140 + 50 * x, 230 - 40 * y], axis=-1)
    mask = np.hypot(x - 0.5, y - 0.5) < 0.3
    rgb[mask] = np.stack([220 - 60 * y, 50 + 30 * x, 40 + 0 * x], axis=-1)[mask]
    rgb += np.random.default_rng(0).normal(0, noise, rgb.shape)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB"), mask


def alpha_of(image: Image.Image) -> np.ndarray:
    return np.asarray(image.getchannel("A"))


def test_oklab_round_trip() -> None:
    rgb = np.random.default_rng(1).integers(0, 256, (500, 3), dtype=np.uint8)
    assert np.abs(oklab_to_srgb(srgb_to_oklab(rgb)).astype(int) - rgb).max() <= 1
    assert srgb_to_oklab(np.array([255, 255, 255], dtype=np.uint8))[0] == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("noise", [0.0, 8.0])
def test_removes_a_gradient_background(noise: float) -> None:
    image, mask = ball(noise=noise)
    assert has_plain_background(image)
    result = remove_background(image)
    assert result.mode == "RGBA" and result.size == image.size
    opaque = alpha_of(result) > 127
    assert (opaque & mask).sum() / (opaque | mask).sum() > 0.97


def test_edges_are_soft_and_free_of_background_colour() -> None:
    draw = Image.new("RGB", (800, 800), (0, 200, 0))
    ImageDraw.Draw(draw).ellipse((150, 150, 650, 650), fill=(230, 40, 200))
    result = np.asarray(remove_background(draw.resize((200, 200), Image.Resampling.BOX))).astype(int)
    partial = (result[..., 3] > 40) & (result[..., 3] < 215)
    assert partial.sum() > 40
    assert (result[partial][:, 1] < 90).mean() > 0.95


def test_opens_a_handle_but_keeps_drawn_white_areas() -> None:
    image = Image.new("RGB", (300, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 60, 190, 260), fill=(200, 60, 40))
    draw.ellipse((160, 100, 270, 220), outline=(200, 60, 40), width=22)
    draw.ellipse((100, 140, 130, 170), fill="white")
    alpha = alpha_of(remove_background(image))
    assert alpha[160, 225] == 0
    assert alpha[155, 115] == 255


def test_busy_photo_keeps_the_central_subject() -> None:
    rng = np.random.default_rng(2)
    rgb = np.kron(rng.integers(0, 110, (20, 20, 3)), np.ones((10, 10, 1))).astype(np.uint8)
    image = Image.fromarray(rgb, "RGB")
    ImageDraw.Draw(image).ellipse((60, 60, 140, 150), fill=(250, 200, 60))
    assert not has_plain_background(image)
    alpha = alpha_of(remove_background(image))
    assert alpha[100, 100] == 255 and alpha[80:130, 80:120].mean() > 250
    assert (alpha[:20] > 0).mean() < 0.1


def test_existing_transparency_is_kept() -> None:
    image = Image.new("RGBA", (50, 50), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((10, 10, 30, 30), fill=(255, 255, 255, 255))
    assert has_transparency(image)
    assert remove_background(image).tobytes() == image.tobytes()
    assert not has_transparency(Image.new("RGB", (5, 5)))
    assert not has_transparency(Image.new("RGBA", (50, 50), (1, 2, 3, 255)))


@pytest.mark.parametrize("size", [(1, 1), (3, 200), (5, 5), (400, 4), (2400, 900)])
def test_degenerate_images_are_returned_whole(size: tuple[int, int]) -> None:
    result = remove_background(Image.new("RGB", size, (120, 130, 140)))
    assert result.size == size and alpha_of(result).min() == 255


def test_tolerance_bounds() -> None:
    image, _ = ball(64)
    for tolerance in (0, 100, 1000):
        assert remove_background(image, tolerance=tolerance).size == (64, 64)


def test_pale_subject_survives_on_a_flat_backdrop() -> None:
    """Glass, snow or clouds are close to a studio backdrop without being part of it."""
    image = Image.new("RGB", (256, 256), (230, 230, 235))
    ImageDraw.Draw(image).ellipse((60, 60, 196, 196), fill=(200, 224, 240))
    alpha = np.asarray(remove_background(image))[..., 3]
    assert alpha[128, 128] == 255
    assert alpha[10, 10] == 0


def test_a_pale_part_close_to_the_backdrop_stays_attached() -> None:
    image = Image.new("RGB", (512, 512), (240, 235, 225))
    draw = ImageDraw.Draw(image)
    draw.rectangle([215, 250, 297, 440], fill=(245, 232, 210))
    draw.pieslice([90, 80, 422, 420], 180, 360, fill=(214, 50, 48))
    draw.ellipse([235, 300, 249, 324], fill=(40, 30, 40))
    alpha = np.asarray(remove_background(image))[..., 3]
    assert alpha[400, 256] == 255 and alpha[400, 90] == 0


def test_a_landscape_is_left_whole() -> None:
    y = np.linspace(0, 1, 300)[:, None]
    sky = np.stack([60 + 150 * y, 90 + 110 * y, 160 + 40 * y], axis=-1).repeat(480, axis=1)
    image = Image.fromarray(sky.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for x in range(0, 480, 60):
        draw.polygon([(x + 5, 260), (x + 25, 180), (x + 45, 260)], fill=(20, 60, 40))
    assert np.asarray(remove_background(image))[..., 3].min() == 255
