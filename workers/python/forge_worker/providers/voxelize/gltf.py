"""Minimal binary glTF writer for what `meshio` does not cover: node hierarchies and animations."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .mesh import MeshData

F = NDArray[np.float64]

_FLOAT, _USHORT, _UINT = 5126, 5123, 5125


@dataclass
class Node:
    """Positions are metres. `mesh` vertices are in voxels, relative to `pivot` (voxels)."""

    name: str
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mesh: MeshData | None = None
    pivot: tuple[float, float, float] = (0.0, 0.0, 0.0)
    children: list[Node] = field(default_factory=list)


@dataclass
class Channel:
    """`path` is translation, rotation (XYZW quaternion) or scale; linear interpolation."""

    node: str
    path: str
    values: F


@dataclass
class Clip:
    name: str
    times: F
    channels: list[Channel]


class _Buffer:
    def __init__(self) -> None:
        self.data = bytearray()
        self.views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []

    def add(
        self, array: NDArray[Any], component: int, kind: str, target: int | None = None, **extra: Any
    ) -> int:
        self.data += b"\0" * (-len(self.data) % 4)
        raw = array.tobytes()
        view: dict[str, Any] = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        if target is not None:
            view["target"] = target
        self.data += raw
        self.views.append(view)
        self.accessors.append(
            {"bufferView": len(self.views) - 1, "componentType": component, "count": len(array), "type": kind}
            | extra
        )
        return len(self.accessors) - 1

    def floats(self, array: F, kind: str, target: int | None = None, *, bounds: bool = False) -> int:
        data = array.astype("<f4")
        extra = {}
        if bounds:
            flat = data.reshape(len(data), -1)
            extra = {"min": flat.min(0).tolist(), "max": flat.max(0).tolist()}
        return self.add(data, _FLOAT, kind, target, **extra)

    def mesh(self, mesh: MeshData, pivot: tuple[float, float, float], scale: float) -> dict[str, Any]:
        positions = (mesh.positions - np.array(pivot)) * scale
        rgba = np.concatenate([mesh.colors, np.ones((len(mesh.colors), 1))], 1)
        shorts = np.round(np.clip(rgba, 0, 1) * 65535).astype("<u2")
        wide = len(positions) > 65534
        indices = mesh.triangles.reshape(-1).astype("<u4" if wide else "<u2")
        return {
            "attributes": {
                "POSITION": self.floats(positions, "VEC3", 34962, bounds=True),
                "NORMAL": self.floats(mesh.normals, "VEC3", 34962),
                "COLOR_0": self.add(shorts, _USHORT, "VEC4", 34962, normalized=True),
            },
            "indices": self.add(indices, _UINT if wide else _USHORT, "SCALAR", 34963),
            "material": 0,
        }


def write_scene(path: Path, root: Node, clips: list[Clip], scale: float, extras: dict[str, Any]) -> None:
    """`scale` is the size of a voxel in metres."""
    buffer = _Buffer()
    nodes: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    index: dict[str, int] = {}

    def visit(node: Node) -> int:
        number = len(nodes)
        entry: dict[str, Any] = {"name": node.name}
        nodes.append(entry)
        index[node.name] = number
        if any(node.translation):
            entry["translation"] = [round(v, 6) for v in node.translation]
        if node.mesh is not None:
            meshes.append({"name": node.name, "primitives": [buffer.mesh(node.mesh, node.pivot, scale)]})
            entry["mesh"] = len(meshes) - 1
        if node.children:
            entry["children"] = [visit(child) for child in node.children]
        return number

    visit(root)
    animations = []
    for clip in clips:
        time = buffer.floats(clip.times, "SCALAR", bounds=True)
        samplers: list[dict[str, Any]] = []
        channels: list[dict[str, Any]] = []
        for channel in clip.channels:
            kind = "VEC4" if channel.path == "rotation" else "VEC3"
            output = buffer.floats(channel.values, kind)
            channels.append(
                {"sampler": len(samplers), "target": {"node": index[channel.node], "path": channel.path}}
            )
            samplers.append({"input": time, "output": output, "interpolation": "LINEAR"})
        animations.append({"name": clip.name, "samplers": samplers, "channels": channels})

    document: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "Forge voxelize"},
        "scene": 0,
        "scenes": [{"name": "voxel model", "nodes": [0], "extras": extras}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": [
            {
                "name": "voxels",
                "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.75},
            }
        ],
        "accessors": buffer.accessors,
        "bufferViews": buffer.views,
        "buffers": [{"byteLength": len(buffer.data) + -len(buffer.data) % 4}],
    }
    if animations:
        document["animations"] = animations
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary = bytes(buffer.data) + b"\0" * (-len(buffer.data) % 4)
    total = 12 + 8 + len(text) + 8 + len(binary)
    with path.open("wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, total))
        out.write(struct.pack("<I4s", len(text), b"JSON") + text)
        out.write(struct.pack("<I4s", len(binary), b"BIN\0") + binary)
