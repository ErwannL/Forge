from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from forge_worker.providers.base import JobContext, ProviderError
from forge_worker.providers.sprite_animate import SpriteAnimateProvider
from forge_worker.providers.sprite_animate.anatomy import analyze
from forge_worker.providers.sprite_animate.motions import MOTIONS, PACK
from forge_worker.providers.sprite_animate.prepare import prepare

ANIMATIONS = next(p for p in SpriteAnimateProvider.params if p.name == "animation").options  # type: ignore[union-attr]


def humanoid() -> Image.Image:
    """Side view looking right, legs apart, one arm holding a stick."""
    image = Image.new("RGBA", (32, 40))
    d = ImageDraw.Draw(image)
    d.rectangle((9, 2, 20, 13), fill=(236, 190, 150))
    d.rectangle((9, 2, 20, 5), fill=(240, 190, 60))
    d.rectangle((17, 7, 18, 9), fill=(30, 30, 60))
    d.rectangle((10, 14, 19, 27), fill=(60, 150, 90))
    d.rectangle((20, 17, 25, 19), fill=(80, 170, 110))
    d.rectangle((25, 8, 26, 20), fill=(150, 100, 60))
    d.rectangle((10, 28, 13, 38), fill=(80, 70, 110))
    d.rectangle((16, 28, 19, 38), fill=(110, 100, 150))
    d.rectangle((16, 37, 21, 38), fill=(150, 90, 50))
    return image


def slime() -> Image.Image:
    image = Image.new("RGBA", (30, 24))
    d = ImageDraw.Draw(image)
    d.pieslice((1, 1, 28, 44), 180, 360, fill=(80, 200, 110))
    d.rectangle((10, 11, 11, 14), fill=(20, 50, 40))
    d.rectangle((18, 11, 19, 14), fill=(20, 50, 40))
    return image


def quadruped() -> Image.Image:
    image = Image.new("RGBA", (48, 32))
    d = ImageDraw.Draw(image)
    d.rectangle((8, 10, 36, 20), fill=(120, 125, 145))
    d.rectangle((34, 3, 45, 13), fill=(140, 145, 165))
    for x in (9, 15, 27, 33):
        d.rectangle((x, 20, x + 2, 31), fill=(90, 95, 115))
    return image


def run(
    tmp_path: Path, image: Image.Image, **params: Any
) -> tuple[list[np.ndarray[Any, Any]], dict[str, Any]]:
    """Runs a job and returns the frames cut from the sheet with the atlas, checking they agree."""
    source = tmp_path / "in.png"
    image.save(source)
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    ctx = JobContext("j", params, [source], out, time.monotonic() + 60)
    preview, sheet, atlas = SpriteAnimateProvider().run(ctx)
    data = json.loads(atlas.path.read_text())
    assert data["meta"]["image"] == sheet.filename
    with Image.open(sheet.path) as opened:
        assert opened.format == "PNG" and opened.mode == "RGBA"
        assert opened.size == (data["meta"]["size"]["w"], data["meta"]["size"]["h"])
        pixels = np.asarray(opened)
    frames = []
    for entry in data["frames"].values():
        f = entry["frame"]
        assert f["x"] + f["w"] <= pixels.shape[1] and f["y"] + f["h"] <= pixels.shape[0]
        assert entry["sourceSize"] == {"w": f["w"], "h": f["h"]}
        frames.append(pixels[f["y"] : f["y"] + f["h"], f["x"] : f["x"] + f["w"]])
    assert preview.path.exists()
    return frames, data


def colours(frame: np.ndarray[Any, Any]) -> set[tuple[int, ...]]:
    return {tuple(int(v) for v in c) for c in np.unique(frame[frame[..., 3] > 0], axis=0)}


@pytest.mark.parametrize("animation", list(MOTIONS))
@pytest.mark.parametrize("subject", [humanoid, slime, quadruped])
def test_pixel_art_stays_crisp(tmp_path: Path, animation: str, subject: Any) -> None:
    """Without effects, every frame only uses opaque pixels of the original palette, and things move."""
    image = subject()
    frames, data = run(tmp_path, image, animation=animation, effects=False, frames=6)
    assert len(frames) == 6 and len(data["frames"]) == 6
    palette = colours(np.asarray(image))
    if animation not in ("appear", "dissolve", "death"):  # these show glowing edges
        assert set().union(*(colours(f) for f in frames)) <= palette
    assert all(set(np.unique(f[..., 3])) <= {0, 255} for f in frames)
    assert len({f.tobytes() for f in frames}) >= 3
    # Nothing is cut by the frame border: the default padding stays empty.
    for f in frames:
        assert (
            not f[0, :, 3].any() and not f[:, 0, 3].any() and not f[:, -1, 3].any() and not f[-1, :, 3].any()
        )


@pytest.mark.parametrize("animation", ["idle", "walk"])
def test_feet_stay_on_the_ground(tmp_path: Path, animation: str) -> None:
    frames, _ = run(tmp_path, humanoid(), animation=animation, effects=False)
    lowest = [int(np.flatnonzero(f[..., 3].any(axis=1))[-1]) for f in frames]
    assert max(lowest) - min(lowest) <= 1
    if animation == "idle":
        # Breathing must not disturb the feet at all.
        assert all(np.array_equal(f[-6:], frames[0][-6:]) for f in frames)


def test_first_frame_of_one_shots_is_the_original(tmp_path: Path) -> None:
    frames, _ = run(tmp_path, humanoid(), animation="attack", effects=False, padding=0)
    original = np.asarray(humanoid().crop(humanoid().getbbox()))
    solid = frames[0][..., 3] > 0
    ys, xs = np.flatnonzero(solid.any(axis=1)), np.flatnonzero(solid.any(axis=0))
    crop = frames[0][ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
    assert crop.shape == original.shape
    assert (crop == original).all(axis=-1).mean() > 0.985


def test_walk_moves_the_legs_one_after_the_other(tmp_path: Path) -> None:
    frames, _ = run(tmp_path, humanoid(), animation="walk", effects=False)
    widths = [int(np.ptp(np.flatnonzero(f[-7:, :, 3].any(axis=0)))) for f in frames]
    assert max(widths) >= min(widths) + 4  # contact pose versus passing pose


def test_anatomy_detection(tmp_path: Path) -> None:
    def look(image: Image.Image, facing: str = "auto") -> Any:
        return analyze(prepare(image, "auto"), "auto", facing)

    person = look(humanoid())
    assert person.kind == "humanoid" and not person.front_view and person.forward == 1
    assert len(person.legs) == 2 and person.has_arms
    assert look(humanoid().transpose(Image.Transpose.FLIP_LEFT_RIGHT)).forward == -1
    assert look(humanoid(), "left").forward == -1
    assert look(slime()).kind == "blob"
    animal = look(quadruped())
    assert animal.kind == "quadruped" and len(animal.legs) == 4 and animal.forward == 1


def test_enlarged_pixel_art_on_a_plain_background(tmp_path: Path) -> None:
    backdrop = Image.new("RGBA", (40, 44), (120, 200, 255, 255))
    backdrop.alpha_composite(humanoid(), (4, 2))
    big = backdrop.resize((320, 352), Image.Resampling.NEAREST).convert("RGB")
    sprite = prepare(big.convert("RGBA"), "auto")
    assert sprite.pixel
    assert np.array_equal(sprite.rgba, np.asarray(humanoid().crop(humanoid().getbbox())))


def test_gif_is_transparent_looping_and_clean(tmp_path: Path) -> None:
    frames, data = run(tmp_path, humanoid(), animation="jump", fps=12, shadow=True)
    with Image.open(tmp_path / "out" / "sprite-jump.gif") as gif:
        assert gif.info["loop"] == 0 and getattr(gif, "n_frames", 1) == len(frames)
        scale = gif.width // frames[0].shape[1]
        total = 0
        for i, frame in enumerate(frames):
            gif.seek(i)
            total += gif.info["duration"]
            shown = np.asarray(gif.convert("RGBA"))[::scale, ::scale]
            opaque = frame[..., 3] == 255
            # Exact colours, and nothing left over from the previous frame.
            assert np.array_equal(shown[opaque], frame[opaque])
            assert not shown[frame[..., 3] == 0][:, 3].any()
    assert abs(total - sum(f["duration"] for f in data["frames"].values())) <= 10


def test_pack_has_one_row_and_tag_per_animation(tmp_path: Path) -> None:
    frames, data = run(tmp_path, humanoid(), animation="pack", frames=4, outputScale=2)
    tags = data["meta"]["frameTags"]
    assert [t["name"] for t in tags] == list(PACK)
    assert [(t["from"], t["to"]) for t in tags] == [(4 * i, 4 * i + 3) for i in range(len(PACK))]
    assert {t["name"] for t in tags if t.get("repeat") == "1"} == {"jump", "attack", "hurt", "death"}
    assert data["meta"]["size"] == {"w": 4 * frames[0].shape[1], "h": len(PACK) * frames[0].shape[0]}


def test_layout_scale_and_padding(tmp_path: Path) -> None:
    small, _ = run(tmp_path, slime(), frames=9, padding=0)
    big, data = run(tmp_path, slime(), frames=9, padding=3, outputScale=3, layout="grid")
    assert big[0].shape[0] == 3 * (small[0].shape[0] + 6)
    assert len({f["frame"]["y"] for f in data["frames"].values()}) > 1


def test_illustration_uses_soft_edges_and_webp(tmp_path: Path) -> None:
    image = Image.new("RGBA", (800, 1000))
    d = ImageDraw.Draw(image)
    d.ellipse((250, 40, 550, 340), fill=(250, 205, 175))
    d.rounded_rectangle((280, 330, 520, 700), 60, fill=(230, 90, 80))
    d.rounded_rectangle((290, 660, 380, 980), 40, fill=(70, 80, 140))
    d.rounded_rectangle((420, 660, 510, 980), 40, fill=(90, 100, 170))
    image = image.resize((400, 500), Image.Resampling.LANCZOS)
    frames, _ = run(tmp_path, image, animation="walk", frames=4)
    alpha = frames[1][..., 3]
    assert ((alpha > 20) & (alpha < 235)).any()
    with Image.open(tmp_path / "out" / "sprite-walk.webp") as webp:
        assert getattr(webp, "n_frames", 1) == 4


def test_deterministic_and_seeded(tmp_path: Path) -> None:
    def shot(seed: int) -> bytes:
        return b"".join(f.tobytes() for f in run(tmp_path, slime(), animation="dissolve", seed=seed)[0])

    assert shot(1) == shot(1)
    assert shot(1) != shot(2)


@pytest.mark.parametrize("size", [(1, 1), (3, 40), (300, 2), (64, 64)])
@pytest.mark.parametrize("animation", ["walk", "attack", "spin", "dissolve"])
def test_odd_images_do_not_crash(tmp_path: Path, size: tuple[int, int], animation: str) -> None:
    for rig in ("auto", "humanoid", "quadruped", "winged"):
        frames, _ = run(
            tmp_path, Image.new("RGB", size, (200, 30, 30)), animation=animation, rig=rig, frames=4
        )
        assert any(f[..., 3].any() for f in frames)


def test_rejects_bad_input(tmp_path: Path) -> None:
    with pytest.raises(ProviderError) as exc:
        run(tmp_path, Image.new("RGBA", (16, 16)))
    assert exc.value.code == "invalid_input"
    for params in ({"frames": 3}, {"animation": "moonwalk"}, {"effects": 1}, {"nope": 1}):
        with pytest.raises(ProviderError):
            SpriteAnimateProvider().validate_params(params)
    with pytest.raises(ProviderError):
        SpriteAnimateProvider().run(JobContext("j", {}, [], tmp_path, time.monotonic() + 5))


def test_every_animation_is_offered() -> None:
    assert ANIMATIONS == (*MOTIONS, "pack") and len(MOTIONS) >= 10
