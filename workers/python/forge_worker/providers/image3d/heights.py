"""Volume from a flat silhouette: Poisson inflation, inner-region puffing and shading relief."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage
from scipy.sparse import csc_array, diags_array
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .contour import Array, Outline
from .planar import outline_tree
from .subject import Floats, Subject, luminance, raster_mask

#: Long side of the grid on which the volume equations are solved.
_SOLVE_SIDE = 288


def solve_volume(signed: Array, absorption: Array, floor: NDArray[np.bool_] | None = None) -> Array:
    """Solves -lap(u) + absorption * u = 4 inside (signed > 0) with u = 0 on the sub-pixel outline.

    With no absorption, sqrt(u) of a disc is exactly a hemisphere. Cells of `floor` rest on the ground:
    the volume does not shrink to nothing below them.
    """
    inside = signed > 0
    count = int(inside.sum())
    u = np.zeros(signed.shape)
    if count == 0:
        return u
    index = np.full(signed.shape, -1, dtype=np.int64)
    index[inside] = np.arange(count)
    padded_index = np.pad(index, 1, constant_values=-1)
    padded_signed = np.pad(signed, 1, constant_values=-1.0)
    centre = signed[inside]
    diagonal = absorption[inside].copy()
    bands = []
    ys, xs = np.nonzero(inside)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        neighbour = padded_index[ys + 1 + dy, xs + 1 + dx]
        beyond = padded_signed[ys + 1 + dy, xs + 1 + dx]
        # Outside neighbours: the zero lies at a fraction of the grid step (ghost fluid method).
        fraction = np.clip(centre / np.maximum(centre - np.minimum(beyond, 0), 1e-9), 0.15, 1.0)
        border = 1.0 / fraction
        if floor is not None and dy == 1:
            border = np.where(floor[ys, xs], 0.0, border)
        diagonal += np.where(neighbour >= 0, 1.0, border)
        rows = np.nonzero(neighbour >= 0)[0]
        bands.append(csc_array((-np.ones(len(rows)), (rows, neighbour[rows])), shape=(count, count)))
    matrix = csc_array(sum(bands[1:], bands[0]) + diags_array(diagonal))
    u[inside] = splu(matrix, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(
        np.full(count, 4.0)
    )
    return np.asarray(np.maximum(u, 0.0))


def signed_distance(
    outlines: list[Outline], size: tuple[int, int], step: float, tree: cKDTree | None = None
) -> Array:
    """Distance to the outlines (or to `tree`) sampled every `step` working pixels, positive inside."""
    tree = tree or outline_tree([np.vstack([p[:-1] for p in o.pieces]) for o in outlines])
    width, height = size
    ys, xs = np.mgrid[0 : int(np.ceil(height / step)) + 1, 0 : int(np.ceil(width / step)) + 1] * step
    distance = tree.query(np.column_stack([xs.reshape(-1), ys.reshape(-1)]))[0].reshape(xs.shape)
    mask = raster_mask(outlines, (width + int(step) + 2, height + int(step) + 2))
    inside = mask[
        np.minimum(np.round(ys).astype(int), mask.shape[0] - 1),
        np.minimum(np.round(xs).astype(int), mask.shape[1] - 1),
    ]
    return np.asarray(np.where(inside, distance, -distance))


def _sample(grid: Array, points: Array, step: float) -> Array:
    return np.asarray(
        ndimage.map_coordinates(grid, [points[:, 1] / step, points[:, 0] / step], order=1, mode="nearest")
    )


@dataclass
class Volume:
    """Smooth thickness of a silhouette, evaluated anywhere from grids sampled every `step` pixels."""

    step: float
    signed: Array
    base: Array
    regions: Array
    detail: Array
    #: Largest half-thickness, in working pixels.
    peak: float
    #: Points of the outline where the volume closes, i.e. all but the sole it stands on.
    rim: cKDTree
    #: Radius of the largest disc of the silhouette covering each cell: how thick the part there is.
    girth: Array

    def clearance(self, points: Array) -> Array:
        """Distance to the outline, ignoring the sole."""
        return np.asarray(self.rim.query(points)[0])

    def part_radius(self, points: Array) -> Array:
        return _sample(self.girth, points, self.step)

    def _height(self, solution: Array, points: Array, distance: Array) -> Array:
        """sqrt(u) with the exact outline distance near the border, where the root is steep."""
        slope = solution / np.maximum(self.signed, 1e-6)
        valid = self.signed > 0.35 * self.step
        if valid.any():
            nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
            slope = slope[tuple(nearest)]
        near = _sample(slope, points, self.step) * distance
        far = _sample(solution, points, self.step)
        blend = np.clip(distance / self.step / 3 - 0.6, 0, 1)
        return np.sqrt(np.maximum(near * (1 - blend) + far * blend, 0))

    def round_height(self, points: Array, distance: Array) -> Array:
        return self._height(self.base, points, distance)

    def sculpted_height(self, points: Array, distance: Array, amount: float) -> Array:
        """Base volume where each region enclosed by strong colour edges also bulges on its own."""
        base = self._height(self.base, points, distance)
        if amount <= 0:
            return base
        regions = self._height(self.regions, points, distance)
        fade = np.clip(distance / (0.02 * max(self.signed.shape) * self.step), 0, 1)
        relief = _sample(self.detail, points, self.step) * fade * np.minimum(base, 0.35 * self.peak)
        sculpted = base * (1 - 0.62 * amount) + regions * 0.95 * amount + relief * amount
        return np.asarray(np.maximum(sculpted, 0.3 * base))


def _rim_tree(outlines: list[Outline], size: tuple[int, int], *, standing: bool) -> tuple[cKDTree, float]:
    """Outline points where the volume closes, and the height of the ground (infinite without a sole).

    The sole is the flat part of the outline at the very bottom: feet, a trunk, walls. A ball has none.
    """
    points = np.vstack([p[:-1] for o in outlines for p in o.pieces])
    if standing:
        extent = max(size)
        ground = points[:, 1].max() - 0.014 * extent
        low = points[:, 1] > ground
        columns = np.unique(np.round(points[low, 0]))
        # A curved bottom also has a short flat stretch: ask for more than a circle of that width has.
        breadth = len(np.unique(np.round(points[points[:, 1] > ground - 0.036 * extent, 0])))
        if len(columns) > max(0.05 * extent, 0.66 * breadth) and (~low).sum() > 8:
            return outline_tree([points[~low]]), float(ground)
    return outline_tree([points]), np.inf


def _girth(signed: Array) -> Array:
    """For each cell, radius of the largest inscribed disc that contains it."""
    peak = float(signed.max(initial=0.0))
    result = np.maximum(signed, 0.0)
    for radius in np.linspace(0, peak, 26)[1:-1]:
        reach = ndimage.distance_transform_edt(signed < radius)
        result = np.where((signed > 0) & (reach <= radius), np.maximum(result, radius), result)
    # Tips of a large part belong to it, but never the part across a gap: spread inside the silhouette.
    inside = signed > 0
    spread = round(0.036 * max(signed.shape))
    for _ in range(spread):
        result = np.where(inside, ndimage.grey_dilation(result, size=(3, 3)), 0.0)
    # The change from one part to the next is gradual.
    weight = ndimage.gaussian_filter(inside.astype(np.float64), 0.45 * spread)
    result = np.where(
        inside, ndimage.gaussian_filter(result, 0.45 * spread) / np.maximum(weight, 1e-6), result
    )
    # Carried past the outline, where points are sampled between inner and outer cells.
    if not inside.any():
        return np.asarray(result)
    nearest = ndimage.distance_transform_edt(~inside, return_distances=False, return_indices=True)
    return np.asarray(result[tuple(nearest)])


def build_volume(subject: Subject, outlines: list[Outline], *, standing: bool = False) -> Volume:
    """`standing` gives the subject a flat sole where its outline is flat at the bottom."""
    width, height = subject.size
    step = max(1.0, max(width, height) / _SOLVE_SIDE)
    rim, ground = _rim_tree(outlines, (width, height), standing=standing)
    true_signed = signed_distance(outlines, (width, height), step)
    signed = signed_distance(outlines, (width, height), step, rim) if standing else true_signed
    floor = np.zeros(signed.shape, dtype=bool)
    floor[np.arange(signed.shape[0]) * step > ground - 2 * step] = True
    base = solve_volume(signed / step, np.zeros(signed.shape), floor) * step**2
    girth = _girth(true_signed / step) * step
    edges, detail = _image_relief(subject, signed.shape, step)
    interior = np.clip(signed / (3 * step) - 0.7, 0, 1)
    regions = solve_volume(signed / step, 0.9 * edges * interior, floor) * step**2
    regions = np.where(signed > 0, ndimage.gaussian_filter(regions, 0.9), 0)
    return Volume(step, signed, base, regions, detail, float(np.sqrt(base.max(initial=1.0))), rim, girth)


def _image_relief(subject: Subject, shape: tuple[int, ...], step: float) -> tuple[Array, Array]:
    """Strength of inner colour edges (0..1) and mid-frequency shading relief (about -0.2..0.2)."""
    width, height = subject.size
    size = (shape[1], shape[0])
    picture = Image.fromarray(subject.rgb).resize(
        (round(width / step), round(height / step)), Image.Resampling.BOX
    )
    pixels = np.asarray(picture, dtype=np.float32) / 255
    pixels = np.pad(pixels, ((0, 4), (0, 4), (0, 0)), mode="edge")[: size[1], : size[0]]
    pixels = np.pad(
        pixels, ((0, size[1] - pixels.shape[0]), (0, size[0] - pixels.shape[1]), (0, 0)), mode="edge"
    )
    # Enlarged images (pixel art above all) have hard steps: soften them at the scale of a source pixel.
    sigma = max(1.0, 0.22 / (subject.scale * step))
    smooth = ndimage.gaussian_filter(pixels, (sigma, sigma, 0))
    gradient = np.sqrt(sum(ndimage.sobel(smooth[..., c], axis) ** 2 for c in range(3) for axis in (0, 1))) / 4
    # Only clear, coherent edges count: gentle shading and grain stay below the threshold.
    edges = np.clip((gradient * sigma - 0.05) / 0.16, 0, 1) ** 2
    light = luminance((np.clip(smooth, 0, 1) * 255).astype(np.uint8)).astype(np.float64)
    band = ndimage.gaussian_filter(light, 1.2) - ndimage.gaussian_filter(light, 9 + sigma)
    return edges.astype(np.float64), 0.55 * np.tanh(band * 2.2)


def ridge_points(volume: Volume, spacing: float) -> Array:
    """Medial axis samples: vertices there keep the crest of thin limbs from being cut flat."""
    signed = volume.signed
    crest = (signed > 1.2) & (signed >= ndimage.maximum_filter(signed, 3) - 0.29 * volume.step)
    laplacian = ndimage.laplace(ndimage.gaussian_filter(signed, 0.7))
    ys, xs = np.nonzero(crest & (laplacian < -0.25 * volume.step))
    points = np.column_stack([xs, ys]) * volume.step
    if len(points) == 0:
        return points.astype(np.float64)
    # Strongest first, then a coarse thinning (the mesher finishes the job).
    points = points[np.argsort(-signed[ys, xs], kind="stable")].astype(np.float64)
    keep = np.ones(len(points), dtype=bool)
    for i, near in enumerate(cKDTree(points).query_ball_point(points, 0.7 * spacing)):
        if keep[i]:
            keep[near] = False
            keep[i] = True
    return points[keep]


def texture_height(rgb: NDArray[np.uint8], *, sigma: float) -> Floats:
    """Fine relief guessed from lightness, for normal maps (roughly -1..1)."""
    light = luminance(rgb)
    fine = ndimage.gaussian_filter(light, 0.6 * sigma) - ndimage.gaussian_filter(light, 4 * sigma)
    broad = ndimage.gaussian_filter(light, 2 * sigma) - ndimage.gaussian_filter(light, 14 * sigma)
    return np.asarray(np.tanh(3 * fine) + 0.8 * np.tanh(2 * broad), np.float32)
