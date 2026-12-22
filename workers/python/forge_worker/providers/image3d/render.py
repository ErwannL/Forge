"""Small numpy z-buffer renderer used for the turntable preview. Studio lighting, PBR-like shading."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from ..meshio import Material, Mesh

Floats = NDArray[np.float32]


def _layers(material: Material, limit: int) -> Floats:
    """All the maps in one (H, W, 9) array: linear base colour, tangent-space normal, packed ORM."""
    pictures = (material.base_color_texture, material.normal_texture, material.metallic_roughness_texture)
    sizes = [p.size for p in pictures if p is not None] or [(1, 1)]
    factor = min(1.0, limit / max(sizes[0]))
    size = (max(1, round(sizes[0][0] * factor)), max(1, round(sizes[0][1] * factor)))
    planes = []
    for picture, neutral in zip(pictures, ((255, 255, 255), (128, 128, 255), (255, 255, 255)), strict=True):
        source = Image.new("RGB", size, neutral) if picture is None else picture.convert("RGB")
        if source.size != size:
            source = source.resize(size, Image.Resampling.BOX)
        planes.append(np.asarray(source, dtype=np.float32) / 255)
    planes[0] = planes[0] ** 2.2
    return np.asarray(np.concatenate(planes, axis=-1), dtype=np.float32)


def _lookup(texture: Floats, uv: Floats) -> Floats:
    """Bilinear lookup."""
    height, width = texture.shape[:2]
    x = np.clip(uv[:, 0] * width - 0.5, 0, width - 1.001)
    y = np.clip(uv[:, 1] * height - 0.5, 0, height - 1.001)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    top = texture[y0, x0] * (1 - fx) + texture[y0, x1] * fx
    bottom = texture[y1, x0] * (1 - fx) + texture[y1, x1] * fx
    return np.asarray(top * (1 - fy) + bottom * fy, dtype=np.float32)


def _unit(vectors: NDArray[np.floating]) -> Floats:
    length = np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)
    return np.asarray(vectors / length, dtype=np.float32)


def _tangents(mesh: Mesh) -> tuple[Floats, Floats]:
    """Per-triangle directions of growing u and of shrinking v (texture up)."""
    p = mesh.positions[mesh.indices]
    assert mesh.uvs is not None
    uv = mesh.uvs[mesh.indices]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    determinant = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    sign = np.where(determinant < 0, -1.0, 1.0)[:, None]
    tangent = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * sign
    down = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * sign
    return _unit(tangent), _unit(-down)


def _environment(direction: Floats, roughness: Floats) -> Floats:
    """Light arriving from a direction: a studio with a sky gradient and three soft boxes."""
    up = direction[:, 1]
    sky = 0.42 + 0.34 * up
    colour = sky[:, None] * np.array([0.97, 1.0, 1.06], dtype=np.float32)
    colour = np.where(up[:, None] < 0, colour * np.array([1.02, 0.97, 0.92], dtype=np.float32), colour)
    boxes = (
        ((-0.62, 0.62, 0.48), 5.0, (1.0, 0.95, 0.88)),
        ((0.85, 0.18, 0.5), 1.9, (0.86, 0.93, 1.0)),
        ((0.35, 0.6, -0.72), 1.1, (0.92, 0.96, 1.0)),
    )
    for towards, power, tone in boxes:
        aligned = direction @ _unit(np.array(towards))
        # Rough surfaces see a wider and dimmer light.
        width = 0.035 + 0.55 * roughness**1.5
        lobe = np.exp((aligned - 1) / width) * power * (0.12 / (0.12 + width)) * 1.4
        colour = colour + lobe[:, None] * np.array(tone, dtype=np.float32)
    return np.asarray(np.maximum(colour, 0.02), dtype=np.float32)


def _ranks(counts: NDArray[np.int64]) -> NDArray[np.int64]:
    """0..n-1 for each n of `counts`, concatenated."""
    return np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)


class Renderer:
    """Renders one mesh from any turntable angle."""

    def __init__(self, mesh: Mesh, material: Material, *, size: int, supersample: int = 2) -> None:
        if mesh.uvs is None:
            raise ValueError("The preview renderer needs UVs")
        self.size, self.scale = size, supersample
        self.indices = np.asarray(mesh.indices).reshape(-1, 3)
        self.mesh = Mesh(
            np.asarray(mesh.positions, dtype=np.float32),
            np.asarray(mesh.normals, dtype=np.float32),
            self.indices,
            np.asarray(mesh.uvs, dtype=np.float32),
        )
        self.maps = _layers(material, 2 * size)
        self.material = material
        self.tangents = _tangents(self.mesh)
        low, high = self.mesh.positions.min(axis=0), self.mesh.positions.max(axis=0)
        self.centre = (low + high) / 2
        self.floor = float(low[1])
        span = high - low
        self.radius = float(np.hypot(np.hypot(span[0], span[2]) * 0.94, span[1])) / 2

    def _camera(self, turn: float, pitch: float) -> tuple[Floats, Floats]:
        """Rotation world -> view (rows right, up, backwards) and the camera position."""
        cy, sy, cp, sp = np.cos(turn), np.sin(turn), np.cos(pitch), np.sin(pitch)
        backwards = np.array([sy * cp, sp, cy * cp])
        right = np.array([cy, 0, -sy])
        up = np.cross(backwards, right)
        view = np.stack([right, up, backwards]).astype(np.float32)
        return view, (self.centre + backwards * self.radius * 4.2).astype(np.float32)

    def render(self, degrees: float, *, pitch: float = 14.0) -> Image.Image:
        side = self.size * self.scale
        view, eye = self._camera(np.radians(degrees), np.radians(pitch))
        zoom = 0.5 * side * 4.2 / 1.08 * 0.97

        def project(points: Floats) -> tuple[Floats, Floats]:
            local = (points - eye) @ view.T
            depth = -local[:, 2]
            screen = local[:, :2] / depth[:, None] * np.array([zoom, -zoom], dtype=np.float32) + side / 2
            return screen.astype(np.float32), depth.astype(np.float32)

        canvas = self._backdrop(side, project)
        pixel, triangle, weights = self._rasterize(*project(self.mesh.positions), side)
        if len(pixel):
            canvas.reshape(-1, 3)[pixel] = self._shade(triangle, weights, eye)
        mapped = canvas * 0.92
        # Filmic-ish shoulder that leaves mid-tones close to the source colours.
        mapped = np.where(mapped > 0.6, 0.6 + 0.4 * (1 - np.exp(-(mapped - 0.6) / 0.4)), mapped)
        reduced = mapped.reshape(self.size, self.scale, self.size, self.scale, 3).mean(axis=(1, 3))
        return Image.fromarray((np.clip(reduced, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8))

    def _backdrop(self, side: int, project: Callable[[Floats], tuple[Floats, Floats]]) -> Floats:
        """Neutral gradient with the soft shadow of the vertices flattened on the floor."""
        ys, xs = np.mgrid[0:side, 0:side].astype(np.float32) / side - 0.5
        glow = np.exp(-(xs**2 + (ys + 0.05) ** 2) / 0.22)
        canvas = (0.055 + 0.13 * glow)[..., None] * np.array([0.93, 0.98, 1.1], dtype=np.float32)
        shadow = np.zeros((side // 4 + 1, side // 4 + 1), dtype=np.float32)
        for lift, power in ((0.0, 1.0), (0.15, 0.6), (0.4, 0.35)):
            points = self.mesh.positions.copy()
            height = points[:, 1] - self.floor
            close = height <= (lift + 0.06) * 2 * self.radius
            points = points[close]
            points[:, 1] = self.floor
            flat = (project(points)[0] / 4).astype(np.int32)
            valid = ((flat >= 0) & (flat < shadow.shape[0])).all(axis=1)
            layer = np.zeros_like(shadow)
            layer[flat[valid, 1], flat[valid, 0]] = 1
            layer = ndimage.binary_closing(layer, iterations=6).astype(np.float32)
            layer = ndimage.gaussian_filter(layer, side / 4 * (0.012 + 0.05 * lift + 0.01))
            shadow = np.maximum(shadow, layer * power)
        dark = np.asarray(Image.fromarray(shadow).resize((side, side), Image.Resampling.BILINEAR))
        return np.asarray(canvas * (1 - 0.72 * np.clip(dark, 0, 1))[..., None], dtype=np.float32)

    def _rasterize(
        self, screen: Floats, depth: Floats, side: int
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], Floats]:
        """Visible pixels with their triangle and perspective-correct barycentric weights."""
        corner = screen[self.indices].astype(np.float64)
        following = np.roll(corner, -1, axis=1)
        a, b, c = corner[:, 0], corner[:, 1], corner[:, 2]
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        # Edge i (opposite to corner i + 2) as value = ax * x + ay * y + a0, scaled to barycentrics.
        scale = np.where(np.abs(area) > 1e-9, 1 / np.where(area == 0, 1, area), 0)[:, None]
        ax = -(following[..., 1] - corner[..., 1]) * scale
        ay = (following[..., 0] - corner[..., 0]) * scale
        a0 = -(ax * corner[..., 0] + ay * corner[..., 1])
        low = np.clip(np.ceil(corner[..., 1].min(axis=1) - 0.5), 0, side).astype(np.int64)
        high = np.clip(np.floor(corner[..., 1].max(axis=1) - 0.5) + 1, 0, side).astype(np.int64)
        front = np.nonzero((area < -1e-9) & (high > low))[0]
        # One span per triangle and pixel row, then only the covered pixels.
        rows = high[front] - low[front]
        owner = np.repeat(front, rows)
        y = low[owner] + _ranks(rows)
        ax, constant = ax[owner], ay[owner] * (y + 0.5)[:, None] + a0[owner]
        with np.errstate(divide="ignore", invalid="ignore"):
            crossing = -constant / ax
        first = np.where(ax > 0, crossing, np.where((ax == 0) & (constant < 0), np.inf, -np.inf)).max(axis=1)
        last = np.where(ax < 0, crossing, np.inf).min(axis=1)
        left = np.ceil(np.clip(first, 0, side + 1) - 0.5 - 1e-6).astype(np.int64)
        right = np.floor(np.clip(last, -1, side) - 0.5 + 1e-6).astype(np.int64)
        widths = np.maximum(np.minimum(right, side - 1) - left + 1, 0)
        span = np.repeat(np.arange(len(owner)), widths)
        x = left[span] + _ranks(widths)
        triangle, pixel = owner[span], y[span] * side + x
        value = ax[span] * (x + 0.5)[:, None] + constant[span]
        weights = np.clip(value[:, [1, 2, 0]], 0, 1).astype(np.float32) / depth[self.indices[triangle]]
        inverse = weights.sum(axis=1)
        best = np.zeros(side * side, dtype=np.float32)
        np.maximum.at(best, pixel, inverse)
        nearest = np.nonzero(inverse >= best[pixel])[0]
        return pixel[nearest], triangle[nearest], weights[nearest] / inverse[nearest, None]

    def _shade(self, triangle: NDArray[np.int64], weights: Floats, eye: Floats) -> Floats:
        corners = self.indices[triangle]
        uvs = self.mesh.uvs
        assert uvs is not None

        def blend(values: NDArray[np.floating]) -> Floats:
            return np.asarray(np.einsum("ij,ijk->ik", weights, values[corners]), dtype=np.float32)

        position, normal, uv = blend(self.mesh.positions), _unit(blend(self.mesh.normals)), blend(uvs)
        maps = _lookup(self.maps, uv)
        if self.material.normal_texture is not None:
            sample = maps[:, 3:6] * 2 - 1
            tangent, up = self.tangents[0][triangle], self.tangents[1][triangle]
            tangent = tangent - normal * np.sum(tangent * normal, axis=1, keepdims=True)
            up = up - normal * np.sum(up * normal, axis=1, keepdims=True)
            normal = _unit(
                _unit(tangent) * sample[:, 0:1] + _unit(up) * sample[:, 1:2] + normal * sample[:, 2:3]
            )
        count = len(triangle)
        base = maps[:, :3] * np.array(self.material.base_color_factor[:3], dtype=np.float32)
        orm = maps[:, 6:]
        occlusion = orm[:, 0]
        roughness = np.clip(orm[:, 1] * self.material.roughness, 0.05, 1)
        metallic = (orm[:, 2] * self.material.metallic)[:, None]
        to_eye = _unit(eye - position)
        facing = np.clip(np.sum(normal * to_eye, axis=1), 0.02, 1)
        diffuse = np.zeros((count, 3), dtype=np.float32)
        ambient = 0.46 + 0.2 * normal[:, 1:2]
        diffuse += ambient * np.array([0.96, 1.0, 1.05], dtype=np.float32) * occlusion[:, None]
        # Lights follow the camera slightly less than the object turns: key left, cool fill, back rim.
        for towards, power, tone in (
            ((-0.55, 0.65, 0.6), 0.72, (1.0, 0.96, 0.9)),
            ((0.8, 0.15, 0.5), 0.22, (0.88, 0.94, 1.0)),
            ((0.3, 0.5, -0.85), 0.3, (0.95, 0.98, 1.0)),
        ):
            amount = np.clip(normal @ self._in_world(towards, eye), 0, 1) * power
            diffuse += amount[:, None] * np.array(tone, dtype=np.float32)
        reflected = 2 * np.sum(normal * to_eye, axis=1, keepdims=True) * normal - to_eye
        environment = _environment(self._to_view(reflected, eye), roughness)
        f0 = 0.04 * (1 - metallic) + base * metallic
        gloss = (1 - roughness)[:, None]
        fresnel = f0 + (np.maximum(gloss**2, f0) - f0) * ((1 - facing) ** 5)[:, None]
        specular = environment * fresnel * (0.35 + 0.65 * occlusion)[:, None]
        return np.asarray(base * (1 - metallic) * diffuse + specular, dtype=np.float32)

    def _basis(self, eye: Floats) -> Floats:
        """Light rig axes: they follow the camera around the vertical axis."""
        backwards = _unit((eye - self.centre) * np.array([1, 0, 1]))
        right = np.array([backwards[2], 0, -backwards[0]], dtype=np.float32)
        return np.stack([right, np.array([0, 1, 0], dtype=np.float32), backwards])

    def _in_world(self, direction: tuple[float, float, float], eye: Floats) -> Floats:
        return np.asarray(_unit(np.array(direction)) @ self._basis(eye), dtype=np.float32)

    def _to_view(self, directions: Floats, eye: Floats) -> Floats:
        return np.asarray(directions @ self._basis(eye).T, dtype=np.float32)
