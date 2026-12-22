"""Turns the raw TRELLIS.2 voxel mesh into a game-ready GLB: remesh, simplify, unwrap, bake, export.

Follows the steps of `o_voxel.postprocess.to_glb` (MIT, Microsoft) but rasterizes the UV layout with
NumPy, because the original relies on nvdiffrast, whose licence forbids commercial use.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from ..base import JobContext, ProviderError
from ..meshio import Material, Mesh, write_glb

Floats = NDArray[np.floating[Any]]
Ints = NDArray[np.integer[Any]]
#: Maps (N, 3) surface positions to (N, 6): linear layout base colour, metallic, roughness, alpha.
Sampler = Callable[[Floats], Floats]

_BOUNDS = (-0.5, 0.5)
#: Candidate texels examined at once, which bounds the memory used by the rasterizer.
_BATCH_TEXELS = 4_000_000
_HOLE_PERIMETER = 3e-2


def rasterize_uv(uvs: Floats, faces: Ints, size: int) -> tuple[Ints, Ints, Floats]:
    """Finds the triangle under each texel centre of a size x size texture (row 0 is v = 0).

    Returns flat texel indices, face indices and barycentric weights, one row per covered texel.
    """
    corners = np.asarray(uvs, dtype=np.float64)[faces] * size - 0.5
    low = np.clip(np.ceil(corners.min(axis=1)), 0, size).astype(np.int64)
    high = np.clip(np.floor(corners.max(axis=1)), -1, size - 1).astype(np.int64)
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    span = np.maximum(high - low + 1, 0)
    counts = np.where(np.abs(area) > 1e-12, span[:, 0] * span[:, 1], 0)

    owner = np.full(size * size, -1, dtype=np.int64)
    weights = np.zeros((size * size, 3), dtype=np.float32)
    ends = np.cumsum(counts)
    start = 0
    while start < len(faces):
        done = ends[start - 1] if start else 0
        stop = max(start + 1, int(np.searchsorted(ends, done + _BATCH_TEXELS, side="right")))
        local = counts[start:stop]
        face = np.repeat(np.arange(start, stop), local)
        offset = np.arange(len(face)) - np.repeat(np.cumsum(local) - local, local)
        x = low[face, 0] + offset % np.maximum(span[face, 0], 1)
        y = low[face, 1] + offset // np.maximum(span[face, 0], 1)
        pa, pb, pc = a[face], b[face], c[face]
        w1 = ((x - pa[:, 0]) * (pc[:, 1] - pa[:, 1]) - (y - pa[:, 1]) * (pc[:, 0] - pa[:, 0])) / area[face]
        w2 = ((pb[:, 0] - pa[:, 0]) * (y - pa[:, 1]) - (pb[:, 1] - pa[:, 1]) * (x - pa[:, 0])) / area[face]
        bary = np.stack([1 - w1 - w2, w1, w2], axis=1)
        inside = (bary >= -1e-9).all(axis=1)
        texel = y[inside] * size + x[inside]
        owner[texel] = face[inside]
        weights[texel] = bary[inside]
        start = stop
    covered = np.flatnonzero(owner >= 0)
    return covered, owner[covered], weights[covered]


def bake_material(
    positions: Floats, faces: Ints, uvs: Floats, sample: Sampler, size: int, check: Callable[[], None]
) -> Material:
    """Bakes the volume attributes into a base colour and a metallic-roughness texture."""
    texels, owner, weights = rasterize_uv(uvs, faces, size)
    if len(texels) == 0:
        raise ProviderError("model_error", "The generated model has no usable surface", retryable=False)
    check()
    surface = np.einsum("nij,ni->nj", positions[faces[owner]], weights)
    values = np.clip(np.nan_to_num(sample(surface)), 0.0, 1.0)
    check()
    baked = np.zeros((size * size, 5), dtype=np.uint8)
    baked[texels] = np.round(values[:, :5] * 255).astype(np.uint8)
    # Texels outside the charts copy the nearest covered one, which hides seams under filtering and mipmaps.
    empty = np.ones(size * size, dtype=bool)
    empty[texels] = False
    nearest = ndimage.distance_transform_edt(
        empty.reshape(size, size), return_distances=False, return_indices=True
    )
    baked = baked.reshape(size, size, 5)[nearest[0], nearest[1]]
    packed = np.zeros((size, size, 3), dtype=np.uint8)
    packed[..., 1], packed[..., 2] = baked[..., 4], baked[..., 3]
    return Material(
        name="material",
        base_color_texture=Image.fromarray(baked[..., :3].copy()),
        metallic_roughness_texture=Image.fromarray(packed),
        metallic=1.0,
        roughness=1.0,
    )


def _to_numpy(tensor: Any) -> NDArray[Any]:
    array: NDArray[Any] = tensor.detach().cpu().numpy()
    return array


def _y_up(vectors: Floats) -> Floats:
    """The model works with Z up; glTF wants Y up."""
    return np.stack([vectors[:, 0], vectors[:, 2], -vectors[:, 1]], axis=1)


def export_glb(ctx: JobContext, raw: Any, path: Path, *, triangles: int, texture_size: int) -> None:
    """`raw` is the MeshWithVoxel returned by the pipeline. Runs on the GPU except for the baking."""
    torch = import_module("torch")
    cumesh = import_module("cumesh")
    grid_sample_3d = import_module("flex_gemm.ops.grid_sample").grid_sample_3d

    vertices, faces = raw.vertices.cuda(), raw.faces.cuda()
    if len(faces) == 0:
        raise ProviderError("model_error", "The generated model is empty", retryable=False)
    mesh = cumesh.CuMesh()
    mesh.init(vertices, faces)
    mesh.fill_holes(max_hole_perimeter=_HOLE_PERIMETER)
    vertices, faces = mesh.read()
    bvh = cumesh.cuBVH(vertices, faces)
    ctx.check()

    resolution = round((_BOUNDS[1] - _BOUNDS[0]) / float(raw.voxel_size))
    remeshed = cumesh.remeshing.remesh_narrow_band_dc(
        vertices,
        faces,
        center=torch.zeros(3, device=vertices.device),
        scale=(resolution + 3) / resolution * (_BOUNDS[1] - _BOUNDS[0]),
        resolution=resolution,
        band=1,
        project_back=0,
        bvh=bvh,
    )
    mesh.init(*remeshed)
    mesh.simplify(triangles)
    ctx.check()
    positions, indices, uvs, source = mesh.uv_unwrap(
        compute_charts_kwargs={
            "threshold_cone_half_angle_rad": float(np.radians(90.0)),
            "refine_iterations": 0,
            "global_iterations": 1,
            "smooth_strength": 1,
        },
        return_vmaps=True,
    )
    mesh.compute_vertex_normals()
    normals = mesh.read_vertex_normals()[source.cuda()]
    ctx.check()

    layout = raw.layout
    columns = [raw.attrs[:, layout[name]] for name in ("base_color", "metallic", "roughness", "alpha")]
    volume = torch.cat(columns, dim=1).cuda()
    voxels = raw.coords.cuda()
    voxels = torch.cat([torch.zeros_like(voxels[:, :1]), voxels], dim=-1)
    shape = torch.Size([1, volume.shape[1], resolution, resolution, resolution])

    def sample(points: Floats) -> Floats:
        # Snapping to the full-detail surface first corrects the drift introduced by simplification.
        query = torch.from_numpy(points.astype(np.float32)).cuda()
        _, face, weights = bvh.unsigned_distance(query, return_uvw=True)
        snapped = (vertices[faces[face.long()].long()] * weights.unsqueeze(-1)).sum(dim=1)
        grid = ((snapped - _BOUNDS[0]) / float(raw.voxel_size)).reshape(1, -1, 3)
        return _to_numpy(grid_sample_3d(volume, voxels, shape=shape, grid=grid, mode="trilinear")[0].float())

    positions_np, faces_np, uvs_np = _to_numpy(positions), _to_numpy(indices), _to_numpy(uvs)
    material = bake_material(positions_np, faces_np, uvs_np, sample, texture_size, ctx.check)
    # Row 0 of the baked textures is v = 0, which is also the glTF convention: no flip is needed.
    model = Mesh(_y_up(positions_np), _y_up(_to_numpy(normals)), faces_np, uvs=uvs_np)
    write_glb(path, [(model, material)], name="model")
