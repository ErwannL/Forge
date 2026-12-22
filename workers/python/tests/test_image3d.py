"""Image to 3D: closed oriented meshes, sizes, silhouettes, textures, bad input and edge images."""

from __future__ import annotations

import json
import struct
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from forge_worker.providers.base import JobCancelled, JobContext, ProviderError
from forge_worker.providers.image3d import ImageTo3DProvider, provider, subject
from forge_worker.providers.image3d.contour import marching_squares, signed_area
from forge_worker.providers.image3d.lathe import find_tilt
from forge_worker.providers.image3d.pixels import smooth_pixel_art
from forge_worker.providers.image3d.subject import drawn_outline


@pytest.fixture(autouse=True)
def fast_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provider, "_FRAMES", 2)
    monkeypatch.setattr(provider, "_PREVIEW_SIDE", 96)
    monkeypatch.setattr(subject, "WORK_SIDE", 360)


def run(tmp_path: Path, image: Image.Image, **params: Any) -> list[Path]:
    source, out = tmp_path / "in.png", tmp_path / "out"
    image.save(source)
    out.mkdir(exist_ok=True)
    params = {"mode": "inflate", "quality": "low", "textureSize": "512", **params}
    ctx = JobContext("job", params, [source], out, time.monotonic() + 60)
    return [o.path for o in ImageTo3DProvider().run(ctx)]


class Glb:
    def __init__(self, path: Path) -> None:
        data = path.read_bytes()
        size = struct.unpack_from("<I", data, 12)[0]
        self.doc = json.loads(data[20 : 20 + size])
        self.binary = data[28 + size :]
        primitive = self.doc["meshes"][0]["primitives"][0]
        self.positions = self.read(primitive["attributes"]["POSITION"], 3)
        self.normals = self.read(primitive["attributes"]["NORMAL"], 3)
        self.uvs = self.read(primitive["attributes"]["TEXCOORD_0"], 2)
        self.triangles = self.read(primitive["indices"], 1).reshape(-1, 3).astype(np.int64)

    def read(self, index: int, width: int) -> np.ndarray[Any, Any]:
        accessor = self.doc["accessors"][index]
        kind = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[accessor["componentType"]]
        offset = self.doc["bufferViews"][accessor["bufferView"]]["byteOffset"]
        flat = np.frombuffer(self.binary, kind, accessor["count"] * width, offset)
        return flat.reshape(-1, width)

    def assert_closed(self) -> None:
        """Welded by position: every edge is used once in each direction, and the volume is positive."""
        _, weld = np.unique(self.positions, axis=0, return_inverse=True)
        faces = weld.reshape(-1)[self.triangles]
        edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        size = len(self.positions)
        forward = np.sort(edges[:, 0] * size + edges[:, 1])
        assert (np.diff(forward) > 0).all()
        assert np.array_equal(forward, np.sort(edges[:, 1] * size + edges[:, 0]))
        a, b, c = (self.positions[self.triangles[:, i]].astype(np.float64) for i in range(3))
        assert np.sum(a * np.cross(b, c)) > 0

    @property
    def extent(self) -> np.ndarray[Any, Any]:
        return np.asarray(np.ptp(self.positions, axis=0))


def disc(size: int = 240, background: tuple[int, ...] = (0, 0, 0, 0)) -> Image.Image:
    image = Image.new("RGBA", (size, size), background)
    draw = ImageDraw.Draw(image)
    draw.ellipse([size * 0.1, size * 0.1, size * 0.9, size * 0.9], fill=(200, 60, 40, 255))
    draw.ellipse([size * 0.35, size * 0.3, size * 0.45, size * 0.4], fill=(20, 20, 60, 255))
    return image


def figure() -> Image.Image:
    """Limbs, a hole, a thin blade and a detached part."""
    image = Image.new("RGBA", (300, 400))
    draw = ImageDraw.Draw(image)
    draw.ellipse([90, 20, 210, 140], fill=(240, 200, 160, 255))
    draw.rectangle([110, 130, 190, 280], fill=(60, 90, 180, 255))
    draw.line([(120, 160), (30, 230)], fill=(240, 200, 160, 255), width=22)
    draw.line([(180, 160), (280, 60)], fill=(180, 180, 190, 255), width=5)
    draw.ellipse([135, 190, 165, 220], fill=(0, 0, 0, 0))
    draw.rectangle([115, 275, 140, 380], fill=(80, 50, 30, 255))
    draw.rectangle([160, 275, 185, 380], fill=(80, 50, 30, 255))
    draw.polygon([(240, 300), (270, 330), (240, 360), (210, 330)], fill=(250, 210, 60, 255))
    return image


@pytest.mark.parametrize(
    "params",
    [
        {"mode": "inflate", "detail": 100, "smoothing": 100, "depth": 300, "back": "plain"},
        {"mode": "extrude", "bevel": 0, "smoothing": 0},
        {"mode": "extrude", "bevel": 100, "depth": 300},
        {"mode": "relief", "base": "rectangle"},
        {"mode": "relief", "base": "round", "surface": "gold"},
        {"mode": "relief", "base": "none", "depth": 10},
        {"mode": "relief", "removeBackground": False, "base": "round"},
        {"mode": "lathe", "depth": 60, "back": "mirror"},
    ],
    ids=lambda p: "-".join(str(v) for v in p.values()),
)
def test_every_mode_gives_a_closed_mesh_of_the_right_size(tmp_path: Path, params: dict[str, Any]) -> None:
    paths = run(tmp_path, figure(), sizeCm=250, **params)
    assert [p.name for p in paths] == ["model.glb", "turntable.webp", "model_obj.zip"]
    glb = Glb(paths[0])
    glb.assert_closed()
    assert glb.extent.max() == pytest.approx(2.5, rel=1e-4)
    low, high = glb.positions.min(axis=0), glb.positions.max(axis=0)
    assert low[1] == pytest.approx(0, abs=1e-6)
    assert low[0] == pytest.approx(-high[0], abs=1e-4)
    assert np.allclose(np.linalg.norm(glb.normals, axis=1), 1, atol=1e-3)
    assert glb.uvs.min() >= 0 and glb.uvs.max() <= 1
    assert 400 < len(glb.triangles) < 4000


def test_inflated_disc_is_round_and_smooth(tmp_path: Path) -> None:
    glb = Glb(run(tmp_path, disc(), detail=0, depth=100, sizeCm=200)[0])
    glb.assert_closed()
    radius = np.hypot(glb.positions[:, 0], glb.positions[:, 1] - 1)
    rim = radius[radius > 0.985]
    # No staircase: the silhouette stays within half a percent of a true circle.
    assert len(rim) > 40 and rim.max() < 1.005
    angle = np.arctan2(glb.positions[radius > 0.985, 1] - 1, glb.positions[radius > 0.985, 0])
    assert np.histogram(angle, bins=12)[0].min() > 0
    # Normals point away from the centre of an ellipsoid.
    outward = glb.positions - [0, 1, glb.positions[:, 2].mean()]
    assert (np.sum(outward * glb.normals, axis=1) > 0).all()
    assert 0.6 < glb.extent[2] / glb.extent[0] < 1.0


def test_quality_levels_and_lods_follow_the_budget(tmp_path: Path) -> None:
    paths = run(tmp_path, figure(), quality="medium", lods=True)
    assert [p.name for p in paths[3:]] == ["model_lod1.glb", "model_lod2.glb"]
    models = [Glb(paths[0]), Glb(paths[3]), Glb(paths[4])]
    for model, target in zip(models, (12_000, 4_000, 1_333), strict=True):
        model.assert_closed()
        assert 0.6 * target < len(model.triangles) < 1.5 * target


def test_extrusion_has_flat_faces_and_sharp_edges(tmp_path: Path) -> None:
    image = Image.new("RGBA", (200, 200))
    ImageDraw.Draw(image).rectangle([40, 40, 160, 160], fill=(30, 160, 90, 255))
    glb = Glb(run(tmp_path, image, mode="extrude", bevel=0, sizeCm=100)[0])
    axes = np.sort(np.abs(glb.normals), axis=1)
    assert (axes[:, 2] > 0.99).mean() > 0.95
    assert np.sum(np.abs(glb.positions[:, :2] - [0.5, 1.0]).max(axis=1) < 0.012) >= 1


def test_lathe_ignores_tilt_and_handle(tmp_path: Path) -> None:
    image = Image.new("RGBA", (400, 400))
    draw = ImageDraw.Draw(image)
    draw.rectangle([150, 60, 250, 340], fill=(90, 120, 200, 255))
    draw.arc([210, 120, 310, 240], -90, 90, fill=(90, 120, 200, 255), width=14)
    tilted = image.rotate(-18, resample=Image.Resampling.BICUBIC)
    alpha = np.asarray(tilted.getchannel("A"), dtype=np.float32) / 255
    assert find_tilt(alpha) == pytest.approx(18, abs=2)
    glb = Glb(run(tmp_path, tilted, mode="lathe", hollow=True, sizeCm=280)[0])
    glb.assert_closed()
    assert glb.extent[0] == pytest.approx(1.0, abs=0.08)
    assert glb.extent[2] == pytest.approx(glb.extent[0], rel=0.02)


def test_drawn_outline_is_erased_only_when_present() -> None:
    plain, inked = disc(), disc()
    ImageDraw.Draw(inked).ellipse([24, 24, 216, 216], outline=(25, 15, 20, 255), width=5)
    for image, expected in ((plain, False), (inked, True)):
        pixels = np.asarray(image)
        alpha = pixels[..., 3].astype(np.float32) / 255
        line = drawn_outline(pixels[..., :3], alpha, pixel_art=False)
        assert (line is not None) is expected
        if line is not None:
            assert line[120, 26] and not line[84, 96]


def test_marching_squares_is_subpixel_and_oriented() -> None:
    ys, xs = np.mgrid[0:60, 0:60]
    distance = np.hypot(xs - 29.3, ys - 30.6)
    loops = marching_squares(np.clip(20 - distance, 0, 1) * (distance > 8))
    assert len(loops) == 2
    assert signed_area(loops[0]) == pytest.approx(np.pi * 19.5**2, rel=0.01)
    assert signed_area(loops[1]) < 0


def test_same_input_gives_identical_files(tmp_path: Path) -> None:
    results = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        results.append([p.read_bytes() for p in run(tmp_path / name, figure())])
    assert results[0] == results[1]
    with zipfile.ZipFile(tmp_path / "a" / "out" / "model_obj.zip") as archive:
        assert {"model.obj", "model.mtl"} <= set(archive.namelist())


@pytest.mark.parametrize(
    ("image", "modes"),
    [
        (Image.new("RGBA", (1, 1), (255, 0, 0, 255)), ("lathe",)),
        (Image.new("RGB", (64, 64), (10, 200, 30)), ("inflate",)),
        (Image.new("RGBA", (900, 3), (10, 20, 30, 255)), ("extrude",)),
        (disc(16), ("relief",)),
        (disc(200, (255, 255, 255, 255)), ("lathe",)),
    ],
    ids=["one-pixel", "one-colour", "strip", "tiny-disc", "white-background"],
)
def test_edge_images_give_a_mesh_or_a_clear_error(
    tmp_path: Path, image: Image.Image, modes: tuple[str, ...]
) -> None:
    for mode in modes:
        try:
            paths = run(tmp_path, image, mode=mode)
        except ProviderError as exc:
            assert exc.code == "invalid_input"
        else:
            Glb(paths[0]).assert_closed()


def test_noise_and_transparent_images(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    noise = rng.integers(0, 256, (40, 40, 4), dtype=np.uint8)
    Glb(run(tmp_path, Image.fromarray(noise, "RGBA"))[0]).assert_closed()
    with pytest.raises(ProviderError) as error:
        run(tmp_path, Image.new("RGBA", (50, 50)))
    assert error.value.code == "invalid_input" and not error.value.retryable


def test_bad_parameters_and_inputs(tmp_path: Path) -> None:
    for params in ({"mode": "ai"}, {"depth": 5}, {"sizeCm": 0}, {"unknown": 1}, {"textureSize": 1024}):
        with pytest.raises(ProviderError):
            run(tmp_path, disc(), **params)
    with pytest.raises(ProviderError):
        ImageTo3DProvider().run(JobContext("job", {}, [], tmp_path, time.monotonic() + 5))
    (tmp_path / "broken.png").write_bytes(b"not an image")
    with pytest.raises(ProviderError):
        ImageTo3DProvider().run(
            JobContext("job", {}, [tmp_path / "broken.png"], tmp_path, time.monotonic() + 5)
        )


def test_cancellation_is_honoured(tmp_path: Path) -> None:
    disc().save(tmp_path / "in.png")
    ctx = JobContext("job", {}, [tmp_path / "in.png"], tmp_path, time.monotonic() + 60)
    ctx.cancel_event.set()
    with pytest.raises(JobCancelled):
        ImageTo3DProvider().run(ctx)


def house() -> Image.Image:
    image = Image.new("RGBA", (240, 240), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.polygon([(120, 15), (225, 105), (15, 105)], fill=(190, 60, 50, 255))
    draw.rectangle([30, 105, 210, 225], fill=(230, 210, 170, 255))
    return image


def depth_near(glb: Glb, share: float) -> float:
    """Depth of the model around a height given as a share of its total height."""
    y = glb.positions[:, 1]
    near = np.abs(y - y.min() - share * np.ptp(y)) < 0.03 * np.ptp(y)
    return float(np.ptp(glb.positions[near, 2]))


def test_auto_gives_straight_walls_to_a_house_and_rounds_a_ball(tmp_path: Path) -> None:
    for name in ("house", "ball"):
        (tmp_path / name).mkdir()
    built = Glb(run(tmp_path / "house", house(), mode="auto")[0])
    built.assert_closed()
    # As deep at the foot of the walls as half way up, where an inflated shape would taper to an edge.
    assert depth_near(built, 0.02) > 0.9 * depth_near(built, 0.3)
    ball = Glb(run(tmp_path / "ball", disc(), mode="auto")[0])
    assert depth_near(ball, 0.02) < 0.6 * depth_near(ball, 0.5)


def test_an_inflated_subject_stands_on_flat_feet(tmp_path: Path) -> None:
    image = Image.new("RGBA", (200, 300), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse([20, 10, 180, 170], fill=(60, 160, 70, 255))
    draw.rectangle([80, 160, 120, 290], fill=(120, 80, 50, 255))
    glb = Glb(run(tmp_path, image)[0])
    glb.assert_closed()
    sole = glb.positions[glb.positions[:, 1] < 0.02 * glb.extent[1]]
    assert np.ptp(sole[:, 2]) > 0.5 * np.ptp(sole[:, 0])


def test_pixel_art_is_redrawn_without_steps_nor_outline() -> None:
    sprite = np.zeros((20, 20, 4), dtype=np.uint8)
    ys, xs = np.mgrid[0:20, 0:20]
    distance = np.hypot(ys - 9.5, xs - 9.5)
    sprite[distance < 9] = (20, 16, 24, 255)
    sprite[distance < 7.6] = (220, 60, 50, 255)
    smooth = smooth_pixel_art(Image.fromarray(sprite), cut_out=True, tolerance=24, peel=True)
    assert smooth is not None and max(smooth.size) > 400
    pixels = np.asarray(smooth)
    inside = pixels[..., 3] > 0
    assert (pixels[inside][:, 0] > 150).all()

    assert inside[pixels.shape[0] // 2, pixels.shape[1] // 2]
    photo = Image.effect_noise((300, 300), 60).convert("RGBA")
    assert smooth_pixel_art(photo, cut_out=True, tolerance=24, peel=True) is None
