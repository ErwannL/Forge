"""Minimal binary glTF 2.0 writer: a displaced sphere above a 2x2 tiled slab, textures embedded."""

from __future__ import annotations

import json
import struct
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .field import Arr, sample

_FLOAT, _UINT = 5126, 5125


def _grid(rows: int, cols: int, offset: int = 0) -> Arr:
    """Counter-clockwise triangles for a (rows+1) x (cols+1) vertex grid, row by row downwards."""
    i = np.arange(rows)[:, None] * (cols + 1) + np.arange(cols)[None, :] + offset
    quads = np.stack([i, i + cols + 1, i + 1, i + 1, i + cols + 1, i + cols + 2], -1)
    return quads.reshape(-1).astype(np.uint32)


Mesh = tuple[Arr, Arr, Arr, Arr]


def sphere(height: Arr, radius: float, rows: int = 112, cols: int = 224) -> Mesh:
    """`height` is a zero-mean relief in tile units; the tile wraps 3 times around."""
    s, t = np.meshgrid(np.linspace(0, 1, cols + 1), np.linspace(0, 1, rows + 1))
    lon, lat = s * 2 * np.pi, t * np.pi
    normal = np.stack([np.sin(lat) * np.sin(lon), np.cos(lat), np.sin(lat) * np.cos(lon)], -1)
    uv = np.stack([s * 3, t * 1.5], -1)
    # Relief fades at the poles, where the parametrisation is singular.
    fade = np.clip(np.sin(lat) * 4, 0, 1)
    lift = sample(height, uv[..., 0], uv[..., 1]) * (2 * np.pi * radius / 3) * fade
    position = normal * (radius + lift)[..., None]
    return position, normal, uv, _grid(rows, cols)


def slab(height: Arr, tiles: int = 2, cells: int = 160, thickness: float = 0.09) -> Mesh:
    """Tiled plane with vertical sides, one world unit per tile, facing +Y."""
    x, z = np.meshgrid(np.linspace(0, tiles, cells + 1), np.linspace(0, tiles, cells + 1))
    y = sample(height, x, z)
    half = tiles / 2
    positions = [np.stack([x - half, y, z - half], -1).reshape(-1, 3)]
    normal_list = [np.broadcast_to(np.array([0.0, 1.0, 0.0]), positions[0].shape)]
    uvs = [np.stack([x, z], -1).reshape(-1, 2)]
    indices = [_grid(cells, cells)]
    k = np.arange(cells + 1)
    borders = (  # Each side is walked left to right as seen from outside.
        (np.full_like(k, cells), k, (0.0, 0.0, 1.0)),
        (k[::-1], np.full_like(k, cells), (1.0, 0.0, 0.0)),
        (np.zeros_like(k), k[::-1], (0.0, 0.0, -1.0)),
        (k, np.zeros_like(k), (-1.0, 0.0, 0.0)),
    )
    for row, col, direction in borders:
        top = positions[0].reshape(cells + 1, cells + 1, 3)[row, col]
        bottom = np.stack([top[:, 0], np.full(cells + 1, -thickness), top[:, 2]], -1)
        base = sum(len(p) for p in positions)
        along = k / cells * tiles
        positions.append(np.concatenate([top, bottom]))
        normal_list.append(np.broadcast_to(np.array(direction), (2 * (cells + 1), 3)))
        uvs.append(
            np.concatenate([np.stack([along, 0 * along], -1), np.stack([along, 0 * along + thickness], -1)])
        )
        indices.append(_grid(1, cells, base))
    return (
        np.concatenate(positions),
        np.concatenate(normal_list),
        np.concatenate(uvs),
        np.concatenate(indices),
    )


def _encode(img: Image.Image, limit: int) -> bytes:
    if img.width > limit:
        img = img.resize((limit, limit), Image.Resampling.BOX)
    buffer = BytesIO()
    img.save(buffer, "JPEG", quality=93, subsampling=0)
    return buffer.getvalue()


def write_glb(
    path: Path,
    name: str,
    height: Arr,
    base: Image.Image,
    normal: Image.Image,
    orm: Image.Image,
    emissive: Image.Image | None,
    texture_limit: int = 1024,
    hard_pixels: bool = False,
) -> None:
    """`height` in tile units; `normal` must follow the glTF (+Y up) convention."""
    blob = bytearray()
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def add_view(data: bytes, target: int | None = None) -> int:
        blob.extend(b"\0" * (-len(blob) % 4))
        view: dict[str, Any] = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            view["target"] = target
        blob.extend(data)
        views.append(view)
        return len(views) - 1

    def add_accessor(data: Arr, kind: str, component: int, target: int) -> int:
        accessor: dict[str, Any] = {
            "bufferView": add_view(data.tobytes(), target),
            "componentType": component,
            "count": data.size if kind == "SCALAR" else len(data),
            "type": kind,
        }
        if target == 34962 and kind == "VEC3":
            accessor["min"], accessor["max"] = data.min(0).tolist(), data.max(0).tolist()
        accessors.append(accessor)
        return len(accessors) - 1

    relief = (height - height.mean()).astype(np.float32)
    radius = 0.55
    top = float(relief.max())
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    lift = radius + top * (1 + 2 * np.pi * radius / 3) + 0.03
    for label, mesh, y in (("Sphere", sphere(relief, radius), lift), ("Slab", slab(relief), 0.0)):
        position, normal_v, uv, index = mesh
        attributes = {
            "POSITION": add_accessor(position.reshape(-1, 3).astype("<f4"), "VEC3", _FLOAT, 34962),
            "NORMAL": add_accessor(normal_v.reshape(-1, 3).astype("<f4"), "VEC3", _FLOAT, 34962),
            "TEXCOORD_0": add_accessor(uv.reshape(-1, 2).astype("<f4"), "VEC2", _FLOAT, 34962),
        }
        primitive = {
            "attributes": attributes,
            "indices": add_accessor(index.astype("<u4"), "SCALAR", _UINT, 34963),
            "material": 0,
        }
        nodes.append({"mesh": len(meshes), "name": label, "translation": [0.0, float(y), 0.0]})
        meshes.append({"name": label, "primitives": [primitive]})
    images = [
        {"bufferView": add_view(_encode(i, texture_limit)), "mimeType": "image/jpeg"}
        for i in (base, normal, orm)
    ]
    material: dict[str, Any] = {
        "name": name,
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0},
            "metallicRoughnessTexture": {"index": 2},
        },
        "normalTexture": {"index": 1},
        "occlusionTexture": {"index": 2},
    }
    if emissive is not None:
        images.append({"bufferView": add_view(_encode(emissive, texture_limit)), "mimeType": "image/jpeg"})
        material["emissiveTexture"] = {"index": 3}
        material["emissiveFactor"] = [1, 1, 1]
    blob.extend(b"\0" * (-len(blob) % 4))
    document = {
        "asset": {"version": "2.0", "generator": "Forge texture"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": [material],
        "textures": [{"source": i, "sampler": 0} for i in range(len(images))],
        "images": images,
        "samplers": [
            {"magFilter": 9728 if hard_pixels else 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}
        ],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)
    with path.open("wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, total))
        out.write(struct.pack("<I4s", len(text), b"JSON") + text)
        out.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)
