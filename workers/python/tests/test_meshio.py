"""GLB and OBJ writers: container layout, accessor bounds, alignment and texture handling."""

from __future__ import annotations

import io
import json
import struct
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from forge_worker.providers.meshio import Material, Mesh, write_glb, write_obj_zip


def quad(**extra: Any) -> Mesh:
    return Mesh(
        positions=np.array([[0, 0, 0], [1, 0, 0], [1, 2, 0], [0, 2, 0]], dtype=np.float64),
        normals=np.tile([0.0, 0.0, 5.0], (4, 1)),
        indices=np.array([[0, 1, 2], [0, 2, 3]]),
        uvs=np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=np.float32),
        **extra,
    )


def parse(path: Path) -> tuple[dict[str, Any], bytes]:
    data = path.read_bytes()
    magic, version, total = struct.unpack_from("<4sII", data)
    assert (magic, version, total) == (b"glTF", 2, len(data))
    size, kind = struct.unpack_from("<I4s", data, 12)
    assert kind == b"JSON" and size % 4 == 0
    offset = 20 + size
    bin_size, bin_kind = struct.unpack_from("<I4s", data, offset)
    assert bin_kind == b"BIN\0" and offset + 8 + bin_size == len(data)
    return json.loads(data[20:offset]), data[offset + 8 :]


def test_glb_layout_bounds_and_shared_materials(tmp_path: Path) -> None:
    texture = Image.new("RGB", (8, 8), (10, 200, 30))
    shared = Material("skin", base_color_texture=texture, texture_filter="nearest")
    unlit = Material("glow", unlit=True, emissive=(1, 0, 0), double_sided=True, alpha_mode="BLEND")
    colors = np.tile([0.5, 0.25, 1.0], (4, 1))
    out = tmp_path / "a.glb"
    write_glb(out, [(quad(), shared), (quad(colors=colors), shared), (quad(), unlit)], name="Épée")
    doc, binary = parse(out)
    assert doc["nodes"][0]["name"] == "Épée"
    primitives = doc["meshes"][0]["primitives"]
    assert [p["material"] for p in primitives] == [0, 0, 1]
    assert len(doc["images"]) == 1 and doc["samplers"][0]["magFilter"] == 9728
    assert doc["extensionsUsed"] == ["KHR_materials_unlit"]
    position = doc["accessors"][primitives[0]["attributes"]["POSITION"]]
    assert position["min"] == [0, 0, 0] and position["max"] == [1, 2, 0]
    assert all(view["byteOffset"] % 4 == 0 for view in doc["bufferViews"])
    normal_view = doc["bufferViews"][doc["accessors"][primitives[0]["attributes"]["NORMAL"]]["bufferView"]]
    normals = np.frombuffer(binary, "<f4", 12, normal_view["byteOffset"]).reshape(4, 3)
    assert np.allclose(normals, [0, 0, 1])
    image_view = doc["bufferViews"][doc["images"][0]["bufferView"]]
    start = image_view["byteOffset"]
    decoded = Image.open(io.BytesIO(binary[start : start + image_view["byteLength"]]))
    assert decoded.getpixel((3, 3)) == (10, 200, 30)


def test_large_meshes_use_32_bit_indices(tmp_path: Path) -> None:
    count = 70_000
    rng = np.random.default_rng(0)
    mesh = Mesh(rng.random((count, 3)), np.ones((count, 3)), np.arange(count - count % 3))
    write_glb(tmp_path / "a.glb", [(mesh, Material())], name="big")
    doc, _ = parse(tmp_path / "a.glb")
    assert doc["accessors"][doc["meshes"][0]["primitives"][0]["indices"]]["componentType"] == 5125


def test_obj_zip_flips_v_and_splits_packed_maps(tmp_path: Path) -> None:
    packed = Image.new("RGB", (4, 4), (0, 180, 40))
    materials = [
        Material("a b", base_color_texture=Image.new("RGBA", (4, 4)), metallic_roughness_texture=packed),
        Material("a_b", base_color_texture=Image.new("RGB", (4, 4)), lossy_base_color=True),
    ]
    for name in ("one", "two"):
        write_obj_zip(tmp_path / f"{name}.zip", [(quad(), m) for m in materials], "../My mesh")
    assert (tmp_path / "one.zip").read_bytes() == (tmp_path / "two.zip").read_bytes()
    with zipfile.ZipFile(tmp_path / "one.zip") as archive:
        names = set(archive.namelist())
        assert {"My_mesh.obj", "My_mesh.mtl", "a_b_color.png", "a_b_1_color.jpg"} <= names
        obj = archive.read("My_mesh.obj").decode()
        mtl = archive.read("My_mesh.mtl").decode()
        roughness = Image.open(io.BytesIO(archive.read("a_b_roughness.png")))
        metallic = Image.open(io.BytesIO(archive.read("a_b_metallic.png")))
    assert obj.count("\nv ") == 8 and "vt 0 0\n" in obj and "f 5/5/5 6/6/6 7/7/7" in obj
    assert mtl.count("newmtl") == 2
    assert roughness.convert("L").getpixel((0, 0)) == 180
    assert metallic.convert("L").getpixel((0, 0)) == 40


@pytest.mark.parametrize(
    "change",
    [
        {"indices": np.array([0, 1, 4])},
        {"indices": np.array([0, 1])},
        {"normals": np.zeros((3, 3))},
        {"positions": np.full((4, 3), np.nan)},
        {"uvs": np.zeros((4, 3))},
    ],
)
def test_invalid_meshes_are_rejected(tmp_path: Path, change: dict[str, Any]) -> None:
    mesh = quad()
    for name, value in change.items():
        setattr(mesh, name, value)
    with pytest.raises(ValueError):
        write_glb(tmp_path / "a.glb", [(mesh, Material())], name="bad")
