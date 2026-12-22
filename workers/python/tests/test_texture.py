from __future__ import annotations

import json
import struct
import time
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from forge_worker.providers.base import JobCancelled, JobContext, ProviderError, ProviderOutput
from forge_worker.providers.texture import TextureProvider, preview
from forge_worker.providers.texture.field import Arr, Canvas
from forge_worker.providers.texture.from_image import image_surface, tile_crop
from forge_worker.providers.texture.maps import grade, normals
from forge_worker.providers.texture.provider import MATERIALS


@pytest.fixture(autouse=True)
def small_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preview, "SIZE", 128)


def run(tmp_path: Path, inputs: list[Path] | None = None, **params: Any) -> list[ProviderOutput]:
    out = tmp_path / f"out{len(list(tmp_path.iterdir()))}"
    out.mkdir()
    ctx = JobContext("j", {"resolution": "256", **params}, inputs or [], out, time.monotonic() + 60)
    return TextureProvider().run(ctx)


def seam_ratio(image: Arr) -> float:
    """Contrast across the wrap-around borders relative to the strongest contrast inside.

    Compared with the 98th percentile of the interior lines, so real joints near the border are fine.
    """
    data = image.astype(np.float64)
    worst = 0.0
    for axis in (0, 1):
        step = np.abs(data - np.roll(data, 1, axis))
        lines = step.mean(axis=tuple(i for i in range(step.ndim) if i != axis))
        worst = max(worst, float(lines[0] / (np.quantile(lines[1:], 0.98) + 1e-3)))
    return worst


def photo(path: Path, size: tuple[int, int] = (300, 220)) -> Path:
    """Uneven brick-like picture with a strong lighting gradient."""
    w, h = size
    y, x = np.mgrid[0:h, 0:w]
    row = y // 20
    joint = (y % 20 < 3) | ((x + (row % 2) * 22) % 44 < 3)
    noise = np.random.default_rng(3).normal(0, 0.04, (h, w))
    shade = (0.55 + 0.6 * x / w) * (np.where(joint, 0.35, 0.7) + noise)
    rgb = np.clip(shade[..., None] * np.array([1.0, 0.6, 0.45]), 0, 1)
    Image.fromarray((rgb * 255).astype(np.uint8)).save(path)
    return path


@pytest.mark.parametrize("name", MATERIALS)
def test_materials_tile_and_stay_in_range(name: str) -> None:
    surface = MATERIALS[name](Canvas(256, 5, 1.0, 0.5))
    assert surface.color.shape == (256, 256, 3)
    for data in (surface.color, surface.rough, surface.metal, surface.emissive):
        if data is not None:
            assert np.isfinite(data).all()
            assert data.min() >= -0.35 and data.max() <= 1.35
    assert np.isfinite(surface.height).all()
    assert seam_ratio(surface.color) < 1.5
    assert seam_ratio(surface.height) < 1.5
    assert surface.color.std() > 0.02


@pytest.mark.parametrize("density", [0.4, 3.0])
def test_extreme_densities(density: float) -> None:
    for generate in MATERIALS.values():
        surface = generate(Canvas(128, 1, density, 1.0))
        assert np.isfinite(surface.color).all() and np.isfinite(surface.height).all()


def test_same_seed_keeps_the_layout_across_resolutions() -> None:
    small = MATERIALS["cobblestone"](Canvas(256, 2)).height
    large = MATERIALS["cobblestone"](Canvas(512, 2)).height.reshape(256, 2, 256, 2).mean((1, 3))
    assert np.corrcoef(small.ravel(), large.ravel())[0, 1] > 0.95


def test_outputs_and_archive(tmp_path: Path) -> None:
    outputs = run(tmp_path, material="lava", normalFormat="directx")
    assert [o.path.suffix for o in outputs] == [".png", ".glb", ".zip", ".png", ".png"]
    assert outputs[0].filename == "preview.png"
    assert all(o.path.is_file() for o in outputs)
    with zipfile.ZipFile(outputs[2].path) as archive:
        names = set(archive.namelist())
        height = Image.open(BytesIO(archive.read("lava_height.png")))
        meta = json.loads(archive.read("material.json"))
    for kind in ("basecolor", "normal_directx", "roughness", "metallic", "ao", "height", "orm", "emissive"):
        assert f"lava_{kind}.png" in names
    assert height.mode.startswith("I;16")
    assert meta["normalFormat"] == "directx"


def test_glb_is_well_formed(tmp_path: Path) -> None:
    data = run(tmp_path, material="ceramic-tiles")[1].path.read_bytes()
    magic, version, length = struct.unpack("<4sII", data[:12])
    assert (magic, version, length) == (b"glTF", 2, len(data))
    size, kind = struct.unpack("<I4s", data[12:20])
    assert kind == b"JSON"
    doc = json.loads(data[20 : 20 + size])
    blob = data[28 + size :]
    assert doc["buffers"][0]["byteLength"] == len(blob)
    for mesh in doc["meshes"]:
        primitive = mesh["primitives"][0]
        parts = {}
        for key, index in {**primitive["attributes"], "indices": primitive["indices"]}.items():
            accessor = doc["accessors"][index]
            view = doc["bufferViews"][accessor["bufferView"]]
            raw = blob[view["byteOffset"] : view["byteOffset"] + view["byteLength"]]
            parts[key] = np.frombuffer(raw, "<u4" if key == "indices" else "<f4")
        position, normal = parts["POSITION"].reshape(-1, 3), parts["NORMAL"].reshape(-1, 3)
        triangles = parts["indices"].reshape(-1, 3)
        assert triangles.max() < len(position)
        a, b, c = (position[triangles[:, i]] for i in range(3))
        facing = (np.cross(b - a, c - a) * normal[triangles[:, 0]]).sum(1)
        assert (facing >= -1e-7).mean() > 0.97  # front faces point outwards
    for image in doc["images"]:
        view = doc["bufferViews"][image["bufferView"]]
        raw = blob[view["byteOffset"] : view["byteOffset"] + view["byteLength"]]
        assert Image.open(BytesIO(raw)).size == (256, 256)


def test_normal_convention(tmp_path: Path) -> None:
    v, _ = np.mgrid[0:64, 0:64] / 64
    bump = 0.05 * np.exp(-(((v - 0.5) / 0.1) ** 2)).astype(np.float32)
    assert normals(bump)[24, 0, 1] > 0.1  # above the crest the surface faces the top of the image
    gl = np.asarray(Image.open(run(tmp_path, material="bricks")[4].path), np.int16)
    dx = np.asarray(Image.open(run(tmp_path, material="bricks", normalFormat="directx")[4].path), np.int16)
    assert np.abs(gl[..., 1] + dx[..., 1] - 255).max() <= 1
    assert np.array_equal(gl[..., 0], dx[..., 0])


def test_determinism_and_seed(tmp_path: Path) -> None:
    first, again, other = (run(tmp_path, material="wood-planks", seed=s) for s in (4, 4, 5))
    assert [o.path.read_bytes() for o in first] == [o.path.read_bytes() for o in again]
    assert first[3].path.read_bytes() != other[3].path.read_bytes()


def test_pixel_tile(tmp_path: Path) -> None:
    outputs = run(tmp_path, material="bricks", pixelTile="32", pixelColors=12, stylize=50)
    with Image.open(outputs[3].path) as tile:
        assert tile.size == (32, 32)
        colors = tile.convert("RGB").getcolors()
        assert colors is not None and len(colors) <= 12


def test_colour_controls() -> None:
    color = MATERIALS["concrete"](Canvas(128, 1)).color
    neutral = grade(color, "808080", 0, 0, 100, 100)
    assert np.allclose(neutral, np.clip(color, 0, 1), atol=1e-6)
    blue = grade(color, "3a62ac", 100, 0, 100, 100).mean((0, 1))
    assert blue[2] > blue[0] + 0.15
    assert grade(color, "808080", 0, 0, 100, 140).mean() > neutral.mean() + 0.06
    assert np.ptp(grade(color, "a83228", 100, 0, 0, 100).mean((0, 1))) < 0.01


@pytest.mark.parametrize("method", ["layout", "patches"])
def test_image_becomes_seamless(tmp_path: Path, method: str) -> None:
    source = photo(tmp_path / "in.png")
    surface = image_surface(source, 256, 1.0, method, 90, 1, False, lambda: None)
    assert seam_ratio(surface.color) < 1.5
    assert seam_ratio(surface.height) < 1.5
    # The left-to-right gradient of the photo (a factor of two) must be gone.
    halves = surface.color[:, :128].mean(), surface.color[:, 128:].mean()
    assert abs(halves[0] - halves[1]) < 0.12 * max(halves)


def test_layout_mode_keeps_the_pitch_of_regular_motifs() -> None:
    y, x = np.mgrid[0:240, 0:240]
    grid = ((x % 40 < 6) | (y % 40 < 6)).astype(np.float32)
    tile = tile_crop(np.repeat(grid[..., None], 3, 2), lambda: None)
    assert tile.shape[0] % 40 == 0 and tile.shape[1] % 40 == 0


def test_auto_source_and_missing_image(tmp_path: Path) -> None:
    source = photo(tmp_path / "in.png")
    assert run(tmp_path, [source])[1].filename == "image.glb"
    assert run(tmp_path, [source], source="procedural", material="sand")[1].filename == "sand.glb"
    with pytest.raises(ProviderError) as exc:
        run(tmp_path, source="image")
    assert exc.value.code == "invalid_input"


@pytest.mark.parametrize("method", ["layout", "patches"])
@pytest.mark.parametrize("size", [(1, 1), (3, 900), (40, 33)])
def test_odd_images(tmp_path: Path, method: str, size: tuple[int, int]) -> None:
    path = tmp_path / "in.png"
    Image.new("RGB", size, (90, 120, 40)).save(path)
    surface = image_surface(path, 256, 3.0, method, 100, 1, False, lambda: None)
    assert surface.color.shape == (256, 256, 3) and np.isfinite(surface.height).all()


def test_transparent_images(tmp_path: Path) -> None:
    path = tmp_path / "in.png"
    Image.new("RGBA", (50, 50), (0, 0, 0, 0)).save(path)
    assert np.isfinite(image_surface(path, 256, 1, "patches", 50, 1, False, lambda: None).color).all()
    disc = Image.new("RGBA", (90, 90), (0, 0, 0, 0))
    disc.paste((200, 40, 30, 255), (30, 20, 70, 80))
    disc.save(path)
    color = image_surface(path, 256, 1, "layout", 0, 1, False, lambda: None).color
    assert color[..., 0].min() > 0.7  # the transparent black never leaks in


@pytest.mark.parametrize(
    "params", [{"material": "cheese"}, {"scale": 5}, {"resolution": 512}, {"seed": -1}, {"evil": 1}]
)
def test_rejects_bad_params(tmp_path: Path, params: dict[str, Any]) -> None:
    with pytest.raises(ProviderError) as exc:
        run(tmp_path, **params)
    assert exc.value.code == "invalid_input"


def test_cancel_and_unreadable_image(tmp_path: Path) -> None:
    ctx = JobContext("j", {}, [], tmp_path, time.monotonic() + 60)
    ctx.cancel_event.set()
    with pytest.raises(JobCancelled):
        TextureProvider().run(ctx)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")
    with pytest.raises(ProviderError):
        run(tmp_path, [bad])
