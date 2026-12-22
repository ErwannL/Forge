"""Texture baking: front and back charts, side strip, normal map and occlusion-roughness-metallic map."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from ..meshio import Material
from .contour import Array
from .heights import texture_height
from .subject import Floats, Subject

Pixels = NDArray[np.uint8]

#: Rows reserved at the bottom of the atlas for the side walls.
STRIP = 32


@dataclass(frozen=True)
class Finish:
    """Look of the surface. `tint` replaces the image colours by one material colour (sRGB)."""

    metallic: float
    roughness: float
    tint: tuple[int, int, int] | None = None
    #: How much the image lightness still modulates a tinted surface.
    contrast: float = 0.0
    bump: float = 1.0


FINISHES: dict[str, Finish] = {
    "satin": Finish(0.0, 0.62),
    "matte": Finish(0.0, 0.92),
    "glossy": Finish(0.0, 0.22),
    "metallic": Finish(0.9, 0.36),
    "gold": Finish(1.0, 0.27, (255, 200, 92), 0.18, 1.5),
    "silver": Finish(1.0, 0.24, (232, 234, 238), 0.18, 1.5),
    "bronze": Finish(1.0, 0.4, (190, 122, 72), 0.3, 1.5),
    "stone": Finish(0.0, 0.93, (158, 153, 144), 0.3, 1.8),
    "clay": Finish(0.0, 0.8, (196, 120, 84), 0.15, 1.5),
}


@dataclass
class Chart:
    """One planar projection. `occlusion` is 0..1 on any grid covering the same area."""

    rgb: Pixels
    occlusion: Array | None = None


@dataclass
class Rect:
    """Area of the atlas in UV units (v grows downwards)."""

    u: float
    v: float
    width: float
    height: float

    def map(self, unit: Array) -> Array:
        return np.asarray(unit * np.array([self.width, self.height]) + np.array([self.u, self.v]))


@dataclass
class Layout:
    size: tuple[int, int]
    front: Rect
    back: Rect
    strip: Rect


def plan_layout(texture_size: int, aspect: float) -> Layout:
    """Places two charts of `aspect` (width / height) so that texels stay roughly square."""
    if aspect < 0.72:
        size, across = (texture_size, texture_size), True
    elif aspect > 1.4:
        size, across = (texture_size, texture_size), False
    else:
        size, across = (2 * texture_size, texture_size), True
    share = (size[1] - STRIP) / size[1]
    strip = Rect(0.0, share, 1.0, 1 - share)
    if across:
        return Layout(size, Rect(0, 0, 0.5, share), Rect(0.5, 0, 0.5, share), strip)
    return Layout(size, Rect(0, 0, 1, share / 2), Rect(0, share / 2, 1, share / 2), strip)


def _pixels(rect: Rect, size: tuple[int, int]) -> tuple[slice, slice]:
    left, top = round(rect.u * size[0]), round(rect.v * size[1])
    right, bottom = round((rect.u + rect.width) * size[0]), round((rect.v + rect.height) * size[1])
    return slice(top, bottom), slice(left, right)


def _tinted(rgb: Pixels, finish: Finish) -> Pixels:
    if finish.tint is None:
        return rgb
    light = rgb.astype(np.float32).mean(axis=2, keepdims=True) / 255
    centred = np.clip((light - float(np.median(light))) * 1.2, -1, 1)
    colour = np.array(finish.tint, dtype=np.float32) * (1 + finish.contrast * centred)
    return np.asarray(np.clip(colour, 0, 255), dtype=np.uint8)


def normal_map(rgb: Pixels, strength: float, texel_aspect: float = 1.0) -> Pixels:
    """Tangent-space normals (+Y up) from the fine lightness relief of a chart."""
    sigma = max(rgb.shape[0], rgb.shape[1]) / 640
    height = texture_height(rgb, sigma=sigma) * strength * 5.5 * sigma
    dy, dx = np.gradient(height)
    normal = np.stack([-dx * texel_aspect, dy, np.ones_like(dx)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.asarray(np.round((normal * 0.5 + 0.5) * 255), dtype=np.uint8)


def _orm(rgb: Pixels, occlusion: Array | None, finish: Finish) -> Pixels:
    height, width = rgb.shape[:2]
    light = ndimage.gaussian_filter(rgb.astype(np.float32).mean(axis=2) / 255, 1.5)
    # Bright painted highlights read as smoother, dark recesses as rougher.
    roughness = np.clip(finish.roughness * (1.08 - 0.22 * light), 0.05, 1)
    ao = np.ones((height, width), dtype=np.float32)
    if occlusion is not None:
        picture = Image.fromarray(occlusion.astype(np.float32)).resize(
            (width, height), Image.Resampling.BICUBIC
        )
        ao = np.asarray(picture, dtype=np.float32)
    packed = np.stack([ao, roughness, np.full_like(ao, finish.metallic)], axis=-1)
    return np.asarray(np.clip(packed * 255 + 0.5, 0, 255), dtype=np.uint8)


def _fit(rgb: Pixels, size: tuple[int, int], *, crisp: bool) -> Pixels:
    filtering = Image.Resampling.NEAREST if crisp else Image.Resampling.LANCZOS
    return np.asarray(Image.fromarray(rgb).resize(size, filtering), dtype=np.uint8)


def bake(
    layout: Layout,
    front: Chart,
    back: Chart,
    strip: Pixels | None,
    finish: Finish,
    *,
    detail: float,
    crisp: bool,
) -> Material:
    """Packs the charts into shared atlases and returns the finished material."""
    width, height = layout.size
    colour = np.zeros((height, width, 3), dtype=np.uint8)
    normals = np.full((height, width, 3), (128, 128, 255), dtype=np.uint8)
    orm = np.zeros((height, width, 3), dtype=np.uint8)
    bumpy = detail > 0 and not crisp
    for rect, chart in ((layout.front, front), (layout.back, back)):
        area = _pixels(rect, layout.size)
        size = (area[1].stop - area[1].start, area[0].stop - area[0].start)
        source = _fit(chart.rgb, size, crisp=crisp)
        colour[area] = _tinted(source, finish)
        if bumpy:
            aspect = (size[0] / size[1]) / (chart.rgb.shape[1] / chart.rgb.shape[0])
            normals[area] = normal_map(source, detail * finish.bump, aspect)
        orm[area] = _orm(source, chart.occlusion, finish)
    area = _pixels(layout.strip, layout.size)
    size = (area[1].stop - area[1].start, area[0].stop - area[0].start)
    if strip is None:
        strip = np.zeros((1, 1, 3), dtype=np.uint8)
    side = _tinted(_fit(strip, size, crisp=False), finish)
    colour[area] = side
    orm[area] = _orm(side, None, finish)
    return make_material(colour, normals if bumpy else None, orm, crisp=crisp)


def make_material(colour: Pixels, normals: Pixels | None, orm: Pixels, *, crisp: bool) -> Material:
    packed = Image.fromarray(orm)
    return Material(
        name="surface",
        base_color_texture=Image.fromarray(colour),
        normal_texture=None if normals is None else Image.fromarray(normals),
        metallic_roughness_texture=packed,
        occlusion_texture=packed,
        metallic=1.0,
        roughness=1.0,
        texture_filter="nearest" if crisp else "linear",
        lossy_base_color=not crisp,
    )


def finish_orm(rgb: Pixels, finish: Finish) -> Pixels:
    return _orm(rgb, None, finish)


def tint(rgb: Pixels, finish: Finish) -> Pixels:
    return _tinted(rgb, finish)


def fill_holes(rgb: Floats, known: Floats) -> Floats:
    """Pull-push interpolation: smooth colours wherever `known` is 0."""
    levels = [(rgb * known[..., None], known)]
    while min(levels[-1][1].shape) > 2:
        colour, weight = levels[-1]
        height, width = weight.shape
        size = ((width + 1) // 2, (height + 1) // 2)
        levels.append((_scale(colour, size), _scale(weight, size)))
    colour, weight = levels[-1]
    result = colour / np.maximum(weight[..., None], 1e-6)
    for colour, weight in reversed(levels[:-1]):
        above = _scale(result, (weight.shape[1], weight.shape[0]))
        solid = np.clip(weight, 0, 1)[..., None]
        result = above * (1 - solid) + colour / np.maximum(weight[..., None], 1e-6) * solid
    return np.asarray(result, dtype=np.float32)


def _scale(array: Floats, size: tuple[int, int]) -> Floats:
    planes = array[..., None] if array.ndim == 2 else array
    resized = [
        np.asarray(Image.fromarray(planes[..., c]).resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
        for c in range(planes.shape[-1])
    ]
    return resized[0] if array.ndim == 2 else np.stack(resized, axis=-1)


def back_view(subject: Subject, style: str) -> Pixels:
    """Colours of the unseen side, in the same orientation as the front image.

    "simplified" removes the small enclosed features (eyes, mouth, badges, text) that would look wrong on
    a back and keeps the large colour areas; "plain" is one smooth blend; "mirror" repeats the front.
    """
    rgb = subject.rgb
    if style == "mirror":
        return rgb
    side = 320
    factor = min(1.0, side / max(rgb.shape[:2]))
    size = (max(2, round(rgb.shape[1] * factor)), max(2, round(rgb.shape[0] * factor)))
    crisp = subject.pixel_art
    small = Image.fromarray(rgb).resize(size, Image.Resampling.NEAREST if crisp else Image.Resampling.BOX)
    alpha = np.asarray(Image.fromarray(subject.alpha).resize(size, Image.Resampling.BOX))
    pixels = np.asarray(small, dtype=np.float32)
    solid = alpha > 0.5
    if style == "plain":
        inner = solid.astype(np.float32)
        spread = max(size) / 14
        weight = ndimage.gaussian_filter(inner, spread) + 1e-4
        blurred = np.stack(
            [ndimage.gaussian_filter(pixels[..., c] * inner, spread) / weight for c in range(3)], axis=-1
        )
        return _back_shade(
            subject,
            np.asarray(
                Image.fromarray(np.clip(blurred, 0, 255).astype(np.uint8)).resize(
                    (rgb.shape[1], rgb.shape[0]), Image.Resampling.BICUBIC
                )
            ),
        )
    features, labels = _small_features(np.asarray(small), solid, crisp=crisp)
    if not features.any():
        return _back_shade(subject, rgb)
    if not crisp:
        features = ndimage.binary_dilation(features, iterations=2) & solid
    filled = _fill_features(pixels, features, labels, solid)
    target = (rgb.shape[1], rgb.shape[0])
    if crisp:
        filled = np.where(features[..., None], filled, pixels)
        return _back_shade(
            subject,
            np.asarray(
                Image.fromarray(np.clip(filled, 0, 255).astype(np.uint8)).resize(
                    target, Image.Resampling.NEAREST
                )
            ),
        )
    mask = _scale(ndimage.gaussian_filter(features.astype(np.float32), 1.0) * 1.6, target)
    smooth = _scale(ndimage.gaussian_filter(filled, (1.5, 1.5, 0)), target)
    blend = np.clip(mask, 0, 1)[..., None]
    mixed = rgb * (1 - blend) + smooth * blend
    return _back_shade(subject, np.asarray(np.clip(mixed, 0, 255), dtype=np.uint8))


def _back_shade(subject: Subject, rgb: Pixels) -> Pixels:
    """Slightly darker, except along the outline where the back meets the front."""
    small = Image.fromarray(subject.alpha).reduce(max(1, max(subject.alpha.shape) // 200))
    depth = ndimage.distance_transform_edt(np.asarray(small) > 0.5).astype(np.float32)
    inward = _scale(np.clip(depth / (0.12 * max(depth.shape)), 0, 1), (rgb.shape[1], rgb.shape[0]))
    return np.asarray(rgb * (1 - 0.08 * inward[..., None]), dtype=np.uint8)


def _fill_features(
    pixels: Floats, features: NDArray[np.bool_], labels: NDArray[np.int32], solid: NDArray[np.bool_]
) -> Floats:
    """Paints each feature with the dominant colour area around it, continued smoothly."""
    result = pixels.copy()
    parts, _ = ndimage.label(features, structure=np.ones((3, 3)))
    for number, window in enumerate(ndimage.find_objects(parts), start=1):
        if window is None:
            continue
        area = tuple(slice(max(0, s.start - 12), s.stop + 12) for s in window)
        part = parts[area] == number
        free = solid[area] & ~features[area]
        ring = ndimage.binary_dilation(part, iterations=4) & free
        if not ring.any():
            continue
        dominant = np.bincount(labels[area][ring]).argmax()
        known = (free & (labels[area] == dominant)).astype(np.float32)
        result[area][part] = fill_holes(pixels[area], known)[part]
    return result


def _small_features(
    rgb: Pixels, solid: NDArray[np.bool_], *, crisp: bool
) -> tuple[NDArray[np.bool_], NDArray[np.int32]]:
    """Enclosed areas whose colour differs from their surroundings and that never reach the outline.

    Also returns the colour label of every pixel.
    """
    smooth = rgb if crisp else ndimage.median_filter(rgb, size=(3, 3, 1))
    palette = Image.fromarray(smooth).quantize(colors=10, method=Image.Quantize.MEDIANCUT)
    labels = np.asarray(palette, dtype=np.int32)
    total = int(solid.sum())
    rim = solid & ~ndimage.binary_erosion(solid, iterations=1 if crisp else 3)
    # Merge everything that is not part of a large or rim-touching area of one colour.
    anchored = np.zeros_like(solid)
    for value in np.unique(labels[solid]).tolist():
        parts, count = ndimage.label((labels == value) & solid)
        if count == 0:
            continue
        sizes = np.bincount(parts.reshape(-1), minlength=count + 1)
        touching = np.zeros(count + 1, dtype=bool)
        touching[np.unique(parts[rim])] = True
        keep = (sizes > 0.07 * total) | touching
        keep[0] = False
        anchored |= keep[parts]
    features = solid & ~anchored
    parts, count = ndimage.label(features)
    if count == 0:
        return features, labels
    sizes = np.bincount(parts.reshape(-1), minlength=count + 1)
    keep = sizes < 0.2 * total
    keep[0] = False
    return np.asarray(keep[parts]), labels
