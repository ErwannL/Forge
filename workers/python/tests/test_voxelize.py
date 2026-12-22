"""Voxel models: file validity, geometry, rig, determinism and unusual images."""

from __future__ import annotations

import io
import json
import struct
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from forge_worker.providers.base import JobContext, ProviderError
from forge_worker.providers.voxelize import VoxelizeProvider
from forge_worker.providers.voxelize import provider as provider_module
from forge_worker.providers.voxelize.anatomy import find_body
from forge_worker.providers.voxelize.grid import cells_from_native, detect_pixel_size, soften_outline
from forge_worker.providers.voxelize.mesh import build_beveled_mesh, build_mesh
from forge_worker.providers.voxelize.render import render_preview

COLORS = {
    "K": (30, 24, 40),
    "H": (120, 70, 40),
    "S": (246, 200, 160),
    "E": (40, 60, 90),
    "T": (60, 130, 220),
    "P": (90, 95, 150),
    "O": (150, 60, 40),
}
HERO = """
...KKKKKKKK...
..KHHHHHHHHK..
..KHHHHHHHHK..
..KHSSSSSSHK..
..KHSSSSSSHK..
..KSSESSESSK..
..KSSSSSSSSK..
...KSSSSSSK...
..KTTTTTTTTK..
.KTKTTTTTTKTK.
.KTKTTTTTTKTK.
.KSKTTTTTTKSK.
.KSKPPPPPPKSK.
..KKPPKKPPKK..
...KPPKKPPK...
...KPPKKPPK...
...KOOKKOOK...
...KKKKKKKK...
"""


def sprite(art: str, scale: int = 1) -> Image.Image:
    lines = art.split()
    image = Image.new("RGBA", (len(lines[0]), len(lines)))
    for y, line in enumerate(lines):
        for x, char in enumerate(line):
            if char != ".":
                image.putpixel((x, y), (*COLORS[char], 255))
    return image.resize((image.width * scale, image.height * scale), Image.Resampling.NEAREST)


def tree() -> Image.Image:
    image = Image.new("RGB", (300, 360), (240, 242, 250))
    draw = ImageDraw.Draw(image)
    draw.rectangle((130, 220, 170, 340), fill=(120, 80, 50))
    draw.ellipse((50, 30, 250, 240), fill=(60, 150, 70))
    return image


def run(tmp_path: Path, image: Image.Image, name: str = "out", **params: Any) -> dict[str, bytes]:
    source = tmp_path / f"{name}.png"
    image.save(source)
    out = tmp_path / name
    out.mkdir()
    job = JobContext("job", params, [source], out, time.monotonic() + 60)
    outputs = VoxelizeProvider().run(job)
    assert [o.path.suffix for o in outputs] == [".glb", ".png", ".zip"]
    return {o.path.suffix: o.path.read_bytes() for o in outputs}


def parse_glb(data: bytes) -> tuple[dict[str, Any], bytes]:
    magic, version, total = struct.unpack_from("<4sII", data)
    assert (magic, version, total) == (b"glTF", 2, len(data))
    size = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20 : 20 + size]), data[28 + size :]


def surface(vertices: Any, triangles: Any) -> tuple[float, Any]:
    """Signed volume and area of a triangle soup."""
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    cross = np.cross(b - a, c - a)
    return float((a * cross).sum() / 6), np.linalg.norm(cross, axis=1).sum() / 2


@pytest.fixture
def fast_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    """The preview has its own test; elsewhere a stub keeps the suite short."""
    monkeypatch.setattr(provider_module, "render_preview", lambda *_: Image.new("RGB", (8, 8)))


def test_pixel_grid_is_found_even_through_jpeg() -> None:
    image = Image.new("RGB", (16 * 9, 20 * 9), (200, 230, 210))
    image.paste(sprite(HERO, 9), (9, 9), sprite(HERO, 9))
    assert detect_pixel_size(np.asarray(image.convert("RGBA"))) == (9.0, 0, 0)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80)
    found = detect_pixel_size(np.asarray(Image.open(buffer).convert("RGBA")))
    assert found == (9.0, 0, 0)
    assert detect_pixel_size(np.asarray(tree().convert("RGBA"))) is None


def test_humanoid_is_split_and_other_shapes_are_not() -> None:
    cells, seams = soften_outline(cells_from_native(np.asarray(sprite(HERO)), 24))
    body = find_body(cells, seams)
    assert body is not None
    assert set(np.unique(body.parts)) == {0, 1, 2, 3, 4, 5, 6}
    assert body.neck == 8
    assert (body.parts > 0).sum() == cells.mask.sum()
    blob = Image.new("RGBA", (30, 40))
    ImageDraw.Draw(blob).ellipse((2, 2, 27, 37), fill=(200, 40, 40, 255))
    plain = cells_from_native(np.asarray(blob), 24)
    assert find_body(plain, np.zeros_like(plain.mask)) is None


def test_meshes_are_closed_and_culled() -> None:
    color = np.zeros((6, 6, 6), dtype=np.int64)
    color[1:5, 1:5, 1:5] = 1
    color[2, 5, 2] = 2
    palette = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)
    mesh = build_mesh(color, color > 0, palette, occlusion=False)
    volume, area = surface(mesh.positions, mesh.triangles)
    assert volume == pytest.approx(65)
    assert area == pytest.approx(100)
    assert len(mesh.triangles) < 40  # Merged: 100 unit faces would need 200 triangles.
    shaded = build_mesh(color, color > 0, palette, occlusion=True)
    assert surface(shaded.positions, shaded.triangles)[0] == pytest.approx(65)
    assert shaded.colors.max(1).min() < mesh.colors.max(1).min()
    beveled = build_beveled_mesh(color, color > 0, palette, 0.1, occlusion=True)
    assert 55 < surface(beveled.positions, beveled.triangles)[0] < 65


@pytest.mark.usefixtures("fast_preview")
def test_walk_is_rigged_and_loops(tmp_path: Path) -> None:
    files = run(tmp_path, sprite(HERO, 8), animation="walk", base="grass")
    document, binary = parse_glb(files[".glb"])
    names = {node["name"] for node in document["nodes"]}
    assert {"head", "torso", "arm_left", "arm_right", "leg_left", "leg_right", "base"} <= names
    assert [clip["name"] for clip in document["animations"]] == ["walk", "idle"]
    for clip in document["animations"]:
        for sampler in clip["samplers"]:
            accessor = document["accessors"][sampler["output"]]
            width = {"VEC3": 3, "VEC4": 4}[accessor["type"]]
            start = document["bufferViews"][accessor["bufferView"]]["byteOffset"]
            values = np.frombuffer(binary, "<f4", accessor["count"] * width, start).reshape(-1, width)
            np.testing.assert_allclose(values[0], values[-1], atol=1e-5)


@pytest.mark.usefixtures("fast_preview")
def test_other_subjects_move_as_a_whole(tmp_path: Path) -> None:
    document, _ = parse_glb(run(tmp_path, tree(), animation="walk", resolution=16)[".glb"])
    assert {node["name"] for node in document["nodes"]} == {"voxel_model", "figure"}
    assert document["scenes"][0]["extras"]["rigged"] is False
    assert document["animations"][0]["name"] == "walk"
    document, _ = parse_glb(run(tmp_path, tree(), "still", resolution=16)[".glb"])
    assert "animations" not in document


@pytest.mark.usefixtures("fast_preview")
def test_archive_matches_native_sprite(tmp_path: Path) -> None:
    files = run(tmp_path, sprite(HERO, 8), softenOutline=False, depthMode="flat")
    archive = zipfile.ZipFile(io.BytesIO(files[".zip"]))
    assert archive.namelist() == ["model.vox", "model.obj", "model.mtl"]
    vox = archive.read("model.vox")
    assert vox[:8] == b"VOX " + struct.pack("<i", 150)
    assert struct.unpack_from("<i", vox, 16)[0] == len(vox) - 20
    size = struct.unpack_from("<iii", vox, vox.index(b"SIZE") + 12)
    assert (size[0], size[2]) == (12, 18)
    count = struct.unpack_from("<i", vox, vox.index(b"XYZI") + 12)[0]
    assert count == sum(c != "." for c in "".join(HERO.split())) * size[1]


@pytest.mark.usefixtures("fast_preview")
def test_depth_modes_and_thickness(tmp_path: Path) -> None:
    def depth(name: str, **params: Any) -> float:
        document, _ = parse_glb(run(tmp_path, tree(), name, resolution=24, **params)[".glb"])
        high = max(a["max"][2] for a in document["accessors"] if a["type"] == "VEC3" and "max" in a)
        return float(high)

    flat, round_, thick = depth("a", depthMode="flat"), depth("b"), depth("c", thickness=200)
    assert flat < round_ < thick


def test_preview_shows_a_lit_subject_with_a_shadow() -> None:
    color = np.zeros((8, 8, 8), dtype=np.int64)
    color[2:6, :5, 2:6] = 1
    palette = np.array([[220, 40, 40]], dtype=np.uint8)
    image = render_preview(color, palette, 0.0, lambda: None, 160)
    assert image.tobytes() == render_preview(color, palette, 0.0, lambda: None, 160).tobytes()
    pixels = np.asarray(image).astype(int)
    red = (pixels[..., 0] > 1.8 * pixels[..., 2]) & (pixels[..., 0] > 60)
    assert 0.15 < red.mean() < 0.7
    ground = pixels.sum(2)[~red]
    assert ground.max() - ground.min() > 120


@pytest.mark.usefixtures("fast_preview")
def test_same_seed_same_bytes(tmp_path: Path) -> None:
    options: dict[str, Any] = {"resolution": 12, "base": "grass"}
    first, second = run(tmp_path, tree(), "a", **options), run(tmp_path, tree(), "b", **options)
    assert first == second
    assert run(tmp_path, tree(), "c", seed=2, **options)[".glb"] != first[".glb"]


@pytest.mark.usefixtures("fast_preview")
@pytest.mark.parametrize(
    "image",
    [
        Image.new("RGB", (1, 1), (10, 200, 30)),
        Image.new("RGB", (64, 64), (0, 0, 0)),
        Image.new("RGB", (900, 2), (200, 30, 30)),
        Image.fromarray(np.random.default_rng(0).integers(0, 255, (90, 70, 3), dtype=np.uint8)),
    ],
    ids=["one-pixel", "one-color", "ribbon", "noise"],
)
def test_unusual_images_still_give_a_model(tmp_path: Path, image: Image.Image) -> None:
    document, _ = parse_glb(run(tmp_path, image, base="plinth", bevel="soft", animation="idle")[".glb"])
    assert document["meshes"]


def test_bad_requests_are_rejected(tmp_path: Path) -> None:
    for params in ({"resolution": 7}, {"depthMode": "x"}, {"animation": "run"}, {"bevel": True}, {"foo": 1}):
        with pytest.raises(ProviderError):
            VoxelizeProvider().validate_params(params)
    with pytest.raises(ProviderError, match="transparent"):
        run(tmp_path, Image.new("RGBA", (40, 40)))
    with pytest.raises(ProviderError):
        VoxelizeProvider().run(JobContext("job", {}, [], tmp_path, time.monotonic() + 9))
