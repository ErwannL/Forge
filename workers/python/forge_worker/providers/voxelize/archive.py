"""MagicaVoxel (.vox) and Wavefront OBJ exports, bundled in one ZIP."""

from __future__ import annotations

import struct
import zipfile
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .mesh import merged_quads

I = NDArray[np.int64]  # noqa: E741


def _chunk(name: bytes, content: bytes, children: bytes = b"") -> bytes:
    return struct.pack("<4sii", name, len(content), len(children)) + content + children


def vox_bytes(color: I, palette: NDArray[np.uint8]) -> bytes:
    """MagicaVoxel 150 file. Z is up there and the front looks towards -Y."""
    size_x, size_y, size_z = color.shape
    x, y, z = np.nonzero(color)
    voxels = np.stack([x, size_z - 1 - z, y, color[x, y, z]], 1).astype(np.uint8)
    rgba = np.zeros((256, 4), dtype=np.uint8)
    rgba[: len(palette), :3] = palette
    rgba[:, 3] = 255
    children = (
        _chunk(b"SIZE", struct.pack("<iii", size_x, size_z, size_y))
        + _chunk(b"XYZI", struct.pack("<i", len(voxels)) + voxels.tobytes())
        + _chunk(b"RGBA", rgba.tobytes())
    )
    return b"VOX " + struct.pack("<i", 150) + _chunk(b"MAIN", b"", children)


def obj_text(color: I, palette: NDArray[np.uint8], voxel: float) -> tuple[str, str]:
    """OBJ made of merged quads, one material per color, and its MTL file."""
    lines = ["# Forge voxelize - metres, Y up, front +Z", "mtllib model.mtl"]
    corners, values, normals = [], [], []
    for number, quads in enumerate(merged_quads(color, color > 0, occlusion=False), start=1):
        corners.append(quads.corners)
        values.append(quads.value)
        normals.append(np.full(len(quads.value), number))
        lines.append("vn {} {} {}".format(*quads.normal))
    points, index = np.unique(np.concatenate(corners).reshape(-1, 3), axis=0, return_inverse=True)
    quad_index = index.reshape(-1, 4) + 1
    value, normal = np.concatenate(values), np.concatenate(normals)
    origin = np.array([color.shape[0] / 2, 0, color.shape[2] / 2])
    lines += ["v {:.5g} {:.5g} {:.5g}".format(*p) for p in (points - origin) * voxel]
    for v in np.unique(value):
        lines.append(f"usemtl color_{v:03d}")
        chosen = value == v
        lines += [
            "f " + " ".join(f"{i}//{n}" for i in quad)
            for quad, n in zip(quad_index[chosen].tolist(), normal[chosen].tolist(), strict=True)
        ]
    materials = []
    for v in np.unique(value):
        r, g, b = palette[v - 1] / 255
        materials.append(f"newmtl color_{v:03d}\nKd {r:.4f} {g:.4f} {b:.4f}\nKs 0 0 0\nd 1\nillum 1\n")
    return "\n".join(lines) + "\n", "\n".join(materials)


def write_archive(path: Path, color: I, palette: NDArray[np.uint8], voxel: float) -> None:
    obj, mtl = obj_text(color, palette, voxel)
    files = {"model.vox": vox_bytes(color, palette), "model.obj": obj.encode(), "model.mtl": mtl.encode()}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            # Fixed date: the same job always produces the same bytes.
            info = zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
