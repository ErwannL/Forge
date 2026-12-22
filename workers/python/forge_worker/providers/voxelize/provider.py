"""Voxel-art 3D models from a sprite or an image. Algorithmic CPU processing, NOT an AI model."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from ..base import JobContext, Provider, ProviderError, ProviderOutput
from ..cutout import remove_background
from ..imaging import load_rgba
from ..params import SEED, BoolParam, EnumParam, IntParam, Param
from .anatomy import Body, find_body
from .animate import ANIMATIONS, WHOLE, build_scene
from .archive import write_archive
from .depth import BACKS, MODES, Volume, build_volume
from .gltf import write_scene
from .grid import (
    MAX_CELLS,
    Cells,
    cells_from_image,
    cells_from_native,
    crop_to_content,
    detect_pixel_size,
    drop_specks,
    sample_native,
    soften_outline,
)
from .mesh import MeshData, build_beveled_mesh, build_mesh, count_faces
from .render import render_preview
from .terrain import BASE_PART, BASES, add_base

Pixels = NDArray[np.uint8]
Mask = NDArray[np.bool_]

#: Working size of ordinary images: far above the finest grid.
_WORK_SIZE = 768
#: Enlarged pixel art is looked for at full size, up to this side.
_SCAN_SIZE = 2048
#: Beveling multiplies the triangle count by about seven.
_BEVEL_FACE_LIMIT = 30_000
_BEVELS = {"none": 0.0, "soft": 0.07, "strong": 0.14}


class VoxelizeProvider(Provider):
    model_id = "forge/voxelize"
    version = "1.0.0"
    kind = "algorithmic"
    min_inputs = 1
    max_inputs = 1
    params: ClassVar[tuple[Param, ...]] = (
        IntParam("resolution", 32, 8, 96),
        EnumParam("depthMode", "auto", MODES),
        IntParam("thickness", 100, 20, 200),
        IntParam("paletteColors", 24, 2, 64),
        EnumParam("animation", "none", ANIMATIONS),
        EnumParam("base", "none", BASES),
        EnumParam("bevel", "none", tuple(_BEVELS)),
        BoolParam("ambientOcclusion", True),
        BoolParam("nativeGrid", True),
        BoolParam("softenOutline", True),
        EnumParam("backSide", "auto", BACKS),
        IntParam("voxelSize", 5, 1, 100),
        SEED,
    )

    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        params = self.validate_params(ctx.params)
        self.check_inputs(ctx)
        ctx.set_stage("preparing")
        image = load_rgba(ctx.inputs[0])
        cells, seams = read_cells(ctx, image, params)

        ctx.set_stage("processing")
        body = find_body(cells, seams)
        volume = build_volume(cells, body, params["depthMode"], params["thickness"], params["backSide"])
        volume = add_base(volume, params["base"], np.random.default_rng(params["seed"]))
        ctx.check()

        faces = count_faces(volume.color > 0)
        bevel = _BEVELS[params["bevel"]] if faces <= _BEVEL_FACE_LIMIT else 0.0
        voxel = params["voxelSize"] / 100
        glb = ctx.output_dir / "voxel-model.glb"
        _write_glb(ctx, volume, body, params, bevel, voxel)
        ctx.check()
        preview = ctx.output_dir / "voxel-preview.png"
        render_preview(volume.color, volume.palette, bevel, ctx.check).save(preview, optimize=True)
        ctx.check()
        bundle = ctx.output_dir / "voxel-model-vox-obj.zip"
        write_archive(bundle, volume.color, volume.palette, voxel)
        ctx.set_stage("finalizing")
        return [ProviderOutput(path, path.name) for path in (glb, preview, bundle)]


def read_cells(ctx: JobContext, image: Image.Image, params: dict[str, Any]) -> tuple[Cells, Mask]:
    """Cut-out and reduction of the image to the grid of the front view, with its inner outlines."""
    if max(image.size) > _SCAN_SIZE:
        image.thumbnail((_SCAN_SIZE, _SCAN_SIZE), Image.Resampling.BOX)
    pixels = np.asarray(image)
    if not (pixels[..., 3] >= 128).any():
        raise ProviderError("invalid_input", "The image is entirely transparent", retryable=False)
    found = detect_pixel_size(pixels)
    ctx.check()
    resolution, colors = params["resolution"], params["paletteColors"]
    cells = None
    if found is not None:
        native = crop_to_content(_cut_out_native(sample_native(pixels, *found)))
        if params["nativeGrid"] and 8 <= max(native.shape[:2]) <= MAX_CELLS:
            cells = cells_from_native(native, colors)
    if cells is None:
        image.thumbnail((_WORK_SIZE, _WORK_SIZE), Image.Resampling.BOX)
        cells = cells_from_image(crop_to_content(_cut_out(np.asarray(image))), resolution, colors)
    ctx.check()
    cells = drop_specks(cells)
    return soften_outline(cells) if params["softenOutline"] else (cells, np.zeros_like(cells.mask))


def _cut_out(pixels: Pixels) -> Pixels:
    """Without its background, or unchanged when that would leave nothing."""
    if (pixels == pixels[0, 0]).all():
        return pixels
    source = Image.fromarray(pixels)
    cut = np.array(remove_background(source))
    solid = cut[..., 3] >= 128
    if solid.any() and not solid.all() and _largest_share(solid) < 0.985:
        # In several pieces: part of the subject resembles the backdrop. Be stricter if that joins them.
        for tolerance in (14, 8, 4):
            stricter = np.array(remove_background(source, tolerance=tolerance))
            kept = stricter[..., 3] >= 128
            if _largest_share(kept) >= 0.985 and kept.mean() < min(0.9, 4 * solid.mean()):
                cut, solid = stricter, kept
                break
    if not solid.any():
        return pixels
    # Slits inside the subject thinner than a voxel are details in the background color, not openings.
    slits = ndimage.binary_fill_holes(solid) & ~solid & (pixels[..., 3] >= 128)
    labels, count = ndimage.label(slits)
    if count:
        width = ndimage.maximum(ndimage.distance_transform_edt(slits), labels, np.arange(count + 1))
        keep = np.asarray(width) < 0.011 * max(pixels.shape[:2])
        restored = slits & keep[labels]
        cut[restored] = pixels[restored]
    return cut


def _largest_share(solid: Mask) -> float:
    """Part of the area held by the biggest connected piece."""
    labels, _ = ndimage.label(solid)
    return float(np.bincount(labels.ravel())[1:].max(initial=0)) / max(1, int(solid.sum()))


def _cut_out_native(pixels: Pixels) -> Pixels:
    """Cut-out of true-size pixel art, enlarged first so that one-pixel gaps are seen as real gaps."""
    factor = max(1, 480 // max(pixels.shape[:2]))
    large = np.repeat(np.repeat(pixels, factor, axis=0), factor, axis=1)
    alpha = _cut_out(large)[factor // 2 :: factor, factor // 2 :: factor, 3]
    if not (alpha >= 128).any():
        return pixels
    return np.concatenate([pixels[..., :3], alpha[..., None]], axis=2)


def _write_glb(
    ctx: JobContext, volume: Volume, body: Body | None, params: dict[str, Any], bevel: float, voxel: float
) -> None:
    """Writes the model, split into articulated parts when a walk or an idle needs them."""
    solid = volume.color > 0
    articulated = body is not None and params["animation"] in ("idle", "walk")
    part = volume.part
    if not articulated:
        part = np.where(solid & (part != BASE_PART), WHOLE, part)
    meshes: dict[int, MeshData] = {}
    for number in np.unique(part[solid]):
        color = np.where(part == number, volume.color, 0)
        occlusion = params["ambientOcclusion"]
        if bevel > 0:
            meshes[int(number)] = build_beveled_mesh(color, solid, volume.palette, bevel, occlusion=occlusion)
        else:
            meshes[int(number)] = build_mesh(color, solid, volume.palette, occlusion=occlusion)
        ctx.check()
    root, clips = build_scene(meshes, part, params["animation"], voxel)
    extras = {
        "generator": "forge/voxelize",
        "rigged": articulated,
        "voxelSizeMeters": voxel,
        "voxelCount": int(solid.sum()),
        "depth": "inferred geometrically from a single view",
    }
    write_scene(ctx.output_dir / "voxel-model.glb", root, clips, voxel, extras)
