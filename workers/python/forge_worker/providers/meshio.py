"""Dependency-free mesh export: binary glTF 2.0 (GLB) and zipped Wavefront OBJ.

Conventions: right-handed, +Y up, the asset faces +Z, units are metres, triangles are counter-clockwise
seen from outside. UVs follow glTF: (0, 0) is the TOP-left corner of the texture. Vertex colours are
linear RGB(A) in 0..1; textures are sRGB except normal, metallic-roughness and occlusion maps.

    mesh = Mesh(positions, normals, indices, uvs=uvs)
    write_glb(path, [(mesh, Material("stone", base_color_texture=image))], name="rock")

Primitives that share one Material object share it in the file; images are stored once per PIL object.
"""

from __future__ import annotations

import io
import json
import re
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

Floats = NDArray[np.floating[Any]]
Ints = NDArray[np.integer[Any]]

_FLOAT, _USHORT, _UINT = 5126, 5123, 5125
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963
_NEAREST, _LINEAR, _NEAREST_MIPMAP_LINEAR, _LINEAR_MIPMAP_LINEAR = 9728, 9729, 9986, 9987
#: Fixed timestamp so that identical input gives byte-identical archives.
_ZIP_DATE = (2020, 1, 1, 0, 0, 0)


@dataclass
class Mesh:
    """Indexed triangles. `indices` is flat or (M, 3); per-vertex arrays all have N rows."""

    positions: Floats
    normals: Floats
    indices: Ints
    uvs: Floats | None = None
    #: (N, 3) or (N, 4), linear, 0..1.
    colors: Floats | None = None


@dataclass
class Material:
    """PBR metallic-roughness material; factors multiply the matching texture (linear values)."""

    name: str = "material"
    base_color_texture: Image.Image | None = None
    normal_texture: Image.Image | None = None
    #: glTF packing: G = roughness, B = metallic.
    metallic_roughness_texture: Image.Image | None = None
    base_color_factor: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    metallic: float = 0.0
    roughness: float = 0.8
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    double_sided: bool = False
    alpha_mode: Literal["OPAQUE", "MASK", "BLEND"] = "OPAQUE"
    #: KHR_materials_unlit: show the base colour without lighting.
    unlit: bool = False
    #: "nearest" keeps pixel-art and voxel atlases crisp.
    texture_filter: Literal["linear", "nearest"] = "linear"
    #: Store an opaque base colour texture as high-quality JPEG instead of PNG.
    lossy_base_color: bool = False
    #: R = ambient occlusion; may be the same image object as `metallic_roughness_texture`.
    occlusion_texture: Image.Image | None = None
    normal_scale: float = 1.0


Primitive = tuple[Mesh, Material]


@dataclass
class _Arrays:
    """Validated copies with the exact dtypes and shapes the file formats need."""

    positions: NDArray[np.float32]
    normals: NDArray[np.float32]
    indices: NDArray[np.uint32]
    uvs: NDArray[np.float32] | None
    colors: NDArray[np.float32] | None


def _checked(mesh: Mesh) -> _Arrays:
    positions = np.ascontiguousarray(mesh.positions, dtype=np.float32)
    count = len(positions)
    if positions.shape != (count, 3) or count == 0:
        raise ValueError("positions must be a non-empty (N, 3) array")
    normals = np.array(mesh.normals, dtype=np.float32)
    if normals.shape != (count, 3):
        raise ValueError("normals must match positions")
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(
        length > 1e-12, normals / np.maximum(length, 1e-12), np.array([0, 1, 0], dtype=np.float32)
    )
    indices = np.ascontiguousarray(mesh.indices).reshape(-1)
    if len(indices) == 0 or len(indices) % 3:
        raise ValueError("indices must describe at least one triangle")
    if indices.min() < 0 or indices.max() >= count:
        raise ValueError("indices are out of range")
    uvs = colors = None
    if mesh.uvs is not None:
        uvs = np.ascontiguousarray(mesh.uvs, dtype=np.float32)
        if uvs.shape != (count, 2):
            raise ValueError("uvs must be an (N, 2) array")
    if mesh.colors is not None:
        colors = np.clip(np.ascontiguousarray(mesh.colors, dtype=np.float32), 0, 1)
        if colors.shape not in ((count, 3), (count, 4)):
            raise ValueError("colors must be an (N, 3) or (N, 4) array")
    for array in (positions, normals, uvs, colors):
        if array is not None and not np.isfinite(array).all():
            raise ValueError("vertex data must be finite")
    return _Arrays(
        positions=positions,
        normals=normals.astype(np.float32),
        indices=indices.astype(np.uint32),
        uvs=uvs,
        colors=colors,
    )


def _encode_image(image: Image.Image, *, lossy: bool) -> tuple[bytes, str]:
    has_alpha = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
    buffer = io.BytesIO()
    if lossy and not has_alpha:
        image.convert("RGB").save(buffer, format="JPEG", quality=93, subsampling=0)
        return buffer.getvalue(), "image/jpeg"
    image.convert("RGBA" if has_alpha else "RGB").save(buffer, format="PNG", compress_level=7)
    return buffer.getvalue(), "image/png"


class _GlbBuilder:
    def __init__(self) -> None:
        self.binary = bytearray()
        self.views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []
        self.images: list[dict[str, Any]] = []
        self.textures: list[dict[str, Any]] = []
        self.samplers: list[dict[str, Any]] = []
        self.materials: list[dict[str, Any]] = []
        self.extensions: set[str] = set()
        self._textures_by_key: dict[tuple[int, str], int] = {}
        self._materials_by_id: dict[int, int] = {}

    def _view(self, data: bytes, target: int | None) -> int:
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        view: dict[str, Any] = {"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        self.binary.extend(data)
        self.views.append(view)
        return len(self.views) - 1

    def _accessor(self, array: NDArray[Any], component: int, kind: str, target: int, **extra: Any) -> int:
        view = self._view(array.tobytes(), target)
        self.accessors.append(
            {"bufferView": view, "componentType": component, "count": len(array), "type": kind, **extra}
        )
        return len(self.accessors) - 1

    def _texture(self, image: Image.Image, texture_filter: str, *, lossy: bool = False) -> int:
        key = (id(image), texture_filter)
        if key in self._textures_by_key:
            return self._textures_by_key[key]
        data, mime = _encode_image(image, lossy=lossy)
        self.images.append({"bufferView": self._view(data, None), "mimeType": mime})
        nearest = texture_filter == "nearest"
        sampler = {
            "magFilter": _NEAREST if nearest else _LINEAR,
            "minFilter": _NEAREST_MIPMAP_LINEAR if nearest else _LINEAR_MIPMAP_LINEAR,
        }
        if sampler not in self.samplers:
            self.samplers.append(sampler)
        self.textures.append({"source": len(self.images) - 1, "sampler": self.samplers.index(sampler)})
        self._textures_by_key[key] = len(self.textures) - 1
        return len(self.textures) - 1

    def material(self, material: Material) -> int:
        if id(material) in self._materials_by_id:
            return self._materials_by_id[id(material)]
        filtering = material.texture_filter
        pbr: dict[str, Any] = {
            "baseColorFactor": [float(c) for c in material.base_color_factor],
            "metallicFactor": float(material.metallic),
            "roughnessFactor": float(material.roughness),
        }
        entry: dict[str, Any] = {"name": material.name, "pbrMetallicRoughness": pbr}
        if material.base_color_texture is not None:
            index = self._texture(material.base_color_texture, filtering, lossy=material.lossy_base_color)
            pbr["baseColorTexture"] = {"index": index}
        if material.metallic_roughness_texture is not None:
            index = self._texture(material.metallic_roughness_texture, filtering)
            pbr["metallicRoughnessTexture"] = {"index": index}
        if material.occlusion_texture is not None:
            entry["occlusionTexture"] = {"index": self._texture(material.occlusion_texture, filtering)}
        if material.normal_texture is not None:
            index = self._texture(material.normal_texture, filtering)
            entry["normalTexture"] = {"index": index, "scale": float(material.normal_scale)}
        if any(material.emissive):
            entry["emissiveFactor"] = [float(c) for c in material.emissive]
        if material.double_sided:
            entry["doubleSided"] = True
        if material.alpha_mode != "OPAQUE":
            entry["alphaMode"] = material.alpha_mode
        if material.unlit:
            entry["extensions"] = {"KHR_materials_unlit": {}}
            self.extensions.add("KHR_materials_unlit")
        self.materials.append(entry)
        self._materials_by_id[id(material)] = len(self.materials) - 1
        return len(self.materials) - 1

    def primitive(self, mesh: Mesh, material: Material) -> dict[str, Any]:
        data = _checked(mesh)
        attributes = {
            "POSITION": self._accessor(
                data.positions,
                _FLOAT,
                "VEC3",
                _ARRAY_BUFFER,
                min=data.positions.min(axis=0).tolist(),
                max=data.positions.max(axis=0).tolist(),
            ),
            "NORMAL": self._accessor(data.normals, _FLOAT, "VEC3", _ARRAY_BUFFER),
        }
        if data.uvs is not None:
            attributes["TEXCOORD_0"] = self._accessor(data.uvs, _FLOAT, "VEC2", _ARRAY_BUFFER)
        if data.colors is not None:
            rgba = np.ones((len(data.colors), 4), dtype=np.float32)
            rgba[:, : data.colors.shape[1]] = data.colors
            # 16 bits: 8-bit linear values band visibly in the dark tones.
            packed = np.round(rgba * 65535).astype("<u2")
            attributes["COLOR_0"] = self._accessor(packed, _USHORT, "VEC4", _ARRAY_BUFFER, normalized=True)
        # 65535 is reserved (primitive restart), hence the strict comparison.
        short = len(data.positions) < 65535
        indices = self._accessor(
            data.indices.astype("<u2" if short else "<u4"),
            _USHORT if short else _UINT,
            "SCALAR",
            _ELEMENT_ARRAY_BUFFER,
        )
        return {"attributes": attributes, "indices": indices, "material": self.material(material)}


def write_glb(path: Path, primitives: list[Primitive], *, name: str) -> None:
    """Writes one node holding one mesh made of `primitives`."""
    if not primitives:
        raise ValueError("At least one primitive is required")
    builder = _GlbBuilder()
    document: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "Forge"},
        "scene": 0,
        "scenes": [{"name": name, "nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "meshes": [{"name": name, "primitives": [builder.primitive(*item) for item in primitives]}],
        "materials": builder.materials,
        "accessors": builder.accessors,
        "bufferViews": builder.views,
    }
    if builder.textures:
        document |= {"textures": builder.textures, "images": builder.images, "samplers": builder.samplers}
    if builder.extensions:
        document["extensionsUsed"] = sorted(builder.extensions)
    builder.binary.extend(b"\0" * (-len(builder.binary) % 4))
    document["buffers"] = [{"byteLength": len(builder.binary)}]
    text = json.dumps(document, separators=(",", ":"), ensure_ascii=False).encode()
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(builder.binary)
    with path.open("wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, total))
        out.write(struct.pack("<I4s", len(text), b"JSON") + text)
        out.write(struct.pack("<I4s", len(builder.binary), b"BIN\0"))
        out.write(builder.binary)


def _linear_to_srgb(linear: NDArray[np.float32]) -> NDArray[np.float32]:
    curve = np.where(
        linear <= 0.0031308, linear * 12.92, 1.055 * np.maximum(linear, 1e-9) ** (1 / 2.4) - 0.055
    )
    return curve.astype(np.float32)


def _file_stem(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "mesh"


def _obj_rows(prefix: str, array: NDArray[np.float32]) -> str:
    line = prefix + " %.6g" * array.shape[1] + "\n"
    text: str = (line * len(array)) % tuple(array.reshape(-1).tolist())
    return text


def _mtl_entry(
    name: str, material: Material, files: dict[str, bytes], saved: dict[tuple[int, str], str]
) -> str:
    def texture(image: Image.Image, suffix: str, *, lossy: bool = False, channel: str = "") -> str:
        key = (id(image), channel)
        if key not in saved:
            pixels = image.convert("RGB").getchannel(channel) if channel else image
            data, mime = _encode_image(pixels, lossy=lossy)
            saved[key] = f"{name}_{suffix}.{'jpg' if mime == 'image/jpeg' else 'png'}"
            files[saved[key]] = data
        return saved[key]

    diffuse = _linear_to_srgb(np.array(material.base_color_factor[:3], dtype=np.float32))
    lines = [
        f"newmtl {name}",
        "Ka 0 0 0",
        "Kd " + " ".join(f"{c:.4f}" for c in diffuse),
        "Ks 0.04 0.04 0.04",
        "Ke " + " ".join(f"{c:.4f}" for c in material.emissive),
        f"d {material.base_color_factor[3]:.4f}",
        f"Pr {material.roughness:.4f}",
        f"Pm {material.metallic:.4f}",
        f"Ns {max(1.0, (1 - material.roughness) ** 2 * 900):.1f}",
        f"illum {0 if material.unlit else 2}",
    ]
    if material.base_color_texture is not None:
        file = texture(material.base_color_texture, "color", lossy=material.lossy_base_color)
        lines.append(f"map_Kd {file}")
        if material.alpha_mode != "OPAQUE":
            lines.append(f"map_d -imfchan m {file}")
    if material.metallic_roughness_texture is not None:
        # MTL has no packed map: split the glTF channels.
        packed = material.metallic_roughness_texture
        lines.append(f"map_Pr {texture(packed, 'roughness', channel='G')}")
        lines.append(f"map_Pm {texture(packed, 'metallic', channel='B')}")
    if material.normal_texture is not None:
        lines.append(f"norm {texture(material.normal_texture, 'normal')}")
    return "\n".join(lines) + "\n"


def write_obj_zip(path: Path, primitives: list[Primitive], name: str) -> None:
    """Writes a ZIP holding `<name>.obj`, `<name>.mtl` and the textures, all at the archive root."""
    if not primitives:
        raise ValueError("At least one primitive is required")
    stem = _file_stem(name)
    files: dict[str, bytes] = {}
    saved: dict[tuple[int, str], str] = {}
    material_names: dict[int, str] = {}
    mtl: list[str] = []
    obj = [f"# Forge - units: metres, Y up\nmtllib {stem}.mtl\n"]
    vertex_base = uv_base = 1
    for number, (mesh, material) in enumerate(primitives):
        data = _checked(mesh)
        if id(material) not in material_names:
            unique = _file_stem(material.name)
            if unique in material_names.values():
                unique = f"{unique}_{len(material_names)}"
            material_names[id(material)] = unique
            mtl.append(_mtl_entry(unique, material, files, saved))
        obj.append(f"o {stem}_{number}\n")
        rows = data.positions
        if data.colors is not None:  # Widely supported extension: "v x y z r g b".
            rows = np.hstack([rows, _linear_to_srgb(data.colors[:, :3])])
        obj.append(_obj_rows("v", rows))
        obj.append(_obj_rows("vn", data.normals))
        faces = data.indices.astype(np.int64)
        if data.uvs is not None:
            obj.append(_obj_rows("vt", np.column_stack([data.uvs[:, 0], 1 - data.uvs[:, 1]])))
            corners = np.column_stack([faces + vertex_base, faces + uv_base, faces + vertex_base])
            pattern = "f %d/%d/%d %d/%d/%d %d/%d/%d\n"
            uv_base += len(data.uvs)
        else:
            corners = np.column_stack([faces + vertex_base, faces + vertex_base])
            pattern = "f %d//%d %d//%d %d//%d\n"
        obj.append(f"usemtl {material_names[id(material)]}\n")
        obj.append((pattern * (len(faces) // 3)) % tuple(corners.reshape(-1).tolist()))
        vertex_base += len(data.positions)
    entries = {f"{stem}.obj": "".join(obj).encode(), f"{stem}.mtl": "\n".join(mtl).encode(), **files}
    with zipfile.ZipFile(path, "w") as archive:
        for filename, content in entries.items():
            info = zipfile.ZipInfo(filename, date_time=_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, content)
