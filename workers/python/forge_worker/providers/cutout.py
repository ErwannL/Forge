"""Background removal shared by the image providers. Classic image processing, NOT an AI model.

The background colour field is modelled from the image borders in OKLab (so gradients and vignettes are
followed) and flooded from the edges. When the borders do not look like a plain backdrop, the subject is
separated by an iterated graph cut on colour models instead. The silhouette edge is then matted and
colour-decontaminated.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage, sparse
from scipy.cluster.vq import kmeans2
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

Floats = NDArray[np.float32]
Mask = NDArray[np.bool_]

#: The matte is computed at most at this size, then upsampled.
_WORK_SIDE = 900
#: OKLab distance matched by one unit of `tolerance` (24 -> 0.072, a clearly visible difference).
_TOLERANCE_UNIT = 0.003
#: Share of the area the largest piece must hold for a subject to count as one piece.
_ONE_PIECE = 0.998
#: Share of the border that must follow the background model for it to count as a plain backdrop.
_PLAIN_SHARE = 0.72
_PLAIN_LIMIT = 0.075
#: Long side of the pixel grid of the graph cut.
_CUT_SIDE = 150

_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float32,
)
_TO_LAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float32,
)
_FROM_LMS = np.linalg.inv(_TO_LMS).astype(np.float32)
_FROM_LAB = np.linalg.inv(_TO_LAB).astype(np.float32)
_LINEAR = np.array(
    [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in np.arange(256) / 255.0],
    dtype=np.float32,
)


def srgb_to_oklab(rgb: NDArray[np.uint8]) -> Floats:
    """(..., 3) sRGB bytes to OKLab floats (L in 0..1)."""
    lms = np.cbrt(_LINEAR[rgb] @ _TO_LMS.T)
    lab: Floats = (lms @ _TO_LAB.T).astype(np.float32)
    return lab


def oklab_to_srgb(lab: NDArray[Any]) -> NDArray[np.uint8]:
    """(..., 3) OKLab floats to sRGB bytes, clipped to the gamut."""
    lms = (lab.astype(np.float32) @ _FROM_LAB.T) ** 3
    linear = np.clip(lms @ _FROM_LMS.T, 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    return (srgb * 255.0 + 0.5).astype(np.uint8)


def has_transparency(image: Image.Image) -> bool:
    """True when the image already carries a real cut-out (not just a few stray translucent pixels)."""
    if "A" not in image.getbands() and "transparency" not in image.info:
        return False
    histogram = image.convert("RGBA").getchannel("A").histogram()
    return sum(histogram[:128]) >= 0.005 * image.width * image.height


def has_plain_background(image: Image.Image) -> bool:
    """True when the subject stands on a backdrop that can be removed reliably."""
    if min(image.size) < 4:
        return False
    work = image.convert("RGB")
    work.thumbnail((256, 256), Image.Resampling.BOX)
    lab = _smooth(srgb_to_oklab(np.asarray(work, dtype=np.uint8)))
    if (_border_model(lab)[2] < _PLAIN_LIMIT).mean() < 0.9:
        return False
    subject = _segment(lab, 24 * _TOLERANCE_UNIT)
    return 0.02 < float(subject.mean()) < 0.92


def remove_background(image: Image.Image, *, tolerance: int = 24) -> Image.Image:
    """Returns the image as RGBA with its background made transparent.

    Images that already have transparency are returned as they are, as well as images where no coherent
    background, or no subject, can be found. `tolerance` (0-100) is how far a colour may drift from the
    estimated background and still belong to it.
    """
    rgba = image.convert("RGBA")
    if has_transparency(rgba) or min(rgba.size) < 4:
        return rgba
    scale = min(1.0, _WORK_SIDE / max(rgba.size))
    size = (max(4, round(rgba.width * scale)), max(4, round(rgba.height * scale)))
    work = rgba.convert("RGB")
    if size != rgba.size:
        work = work.resize(size, Image.Resampling.BOX)
    rgb = np.asarray(work, dtype=np.uint8)

    lab = srgb_to_oklab(rgb)
    subject = _segment(lab, max(0, tolerance) * _TOLERANCE_UNIT)
    if _is_scenery(lab, subject):
        return rgba
    subject = _joined(lab, subject, tolerance)
    coverage = float(subject.mean())
    if not 0.002 < coverage < 0.995:
        return rgba
    alpha, foreground, band = _matte(rgb.astype(np.float32), subject)

    result = np.array(rgba, dtype=np.uint8)
    if size != rgba.size:
        alpha = _resize(alpha, rgba.size)
        band = _resize(band, rgba.size)
        foreground = np.stack([_resize(foreground[..., c], rgba.size) for c in range(3)], axis=-1)
    mix = np.clip(band, 0.0, 1.0)[..., None]
    colour = result[..., :3] * (1.0 - mix) + foreground * mix
    result[..., :3] = np.clip(colour + 0.5, 0, 255).astype(np.uint8)
    result[..., 3] = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    result[result[..., 3] == 0] = 0
    return Image.fromarray(result, "RGBA")


def _resize(channel: Floats, size: tuple[int, int]) -> Floats:
    resized = Image.fromarray(channel.astype(np.float32)).resize(size, Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.float32)


def _smooth(lab: Floats) -> Floats:
    return np.stack([ndimage.gaussian_filter(lab[..., c], 0.7) for c in range(3)], axis=-1)


def _segment(lab: Floats, tolerance: float) -> Mask:
    """Subject mask: everything the background flood does not reach."""
    height, width = lab.shape[:2]
    smooth = _smooth(lab)
    model, noise, residual = _border_model(smooth)
    # A flat colour is a backdrop even when the subject covers most of the border.
    if (residual < _PLAIN_LIMIT).mean() < _PLAIN_SHARE and (residual < 0.012).mean() < 0.35:
        return _graph_cut(lab)
    limit = max(tolerance * _flatness(residual), min(3.0 * noise, 1.6 * tolerance))
    distance = np.linalg.norm(smooth - model, axis=-1)
    background = _flood(distance < limit)

    # Refine: follow the background locally (vignettes, soft shadows), away from the border fit.
    sigma = max(height, width) / 14.0
    for _ in range(3):
        if not background.any():
            break
        model = _spread(smooth, background, sigma)
        distance = np.linalg.norm(smooth - model, axis=-1)
        background = _flood(distance < limit) | (background & (distance < 1.3 * limit))
    if not background.any():
        return np.ones((height, width), dtype=bool)
    soft, shaded = _soft_shadow(smooth, model, limit)
    background |= _flood((distance < limit) | soft | background)
    background |= _ground(smooth, background, limit)

    radius = max(1, round(max(height, width) / 500))
    disk = _disk(radius)
    subject = ndimage.binary_opening(np.pad(~background, radius, mode="edge"), disk)
    subject = subject[radius:-radius, radius:-radius]
    subject = _drop_specks(subject)
    return subject & ~_open_holes(subject, distance, limit, (distance < limit) | shaded)


def _joined(lab: Floats, subject: Mask, tolerance: int) -> Mask:
    """A subject in several pieces often has a part resembling the backdrop (the pale stem of a mushroom):
    be stricter when that joins the pieces."""
    if _largest_share(subject) >= _ONE_PIECE:
        return subject
    for stricter in (14, 8, 4):
        if stricter >= tolerance:
            continue
        other = _segment(lab, stricter * _TOLERANCE_UNIT)
        if _largest_share(other) >= _ONE_PIECE and other.mean() < min(0.9, 4 * subject.mean()):
            return other
    return subject


def _largest_share(subject: Mask) -> float:
    """Part of the area held by the biggest connected piece (1 for an empty mask)."""
    labels, count = ndimage.label(subject)
    if count == 0:
        return 1.0
    return float(np.bincount(labels.ravel())[1:].max()) / float(subject.sum())


def _is_scenery(lab: Floats, subject: Mask) -> bool:
    """Landscapes have a sky but no subject: what is left is scattered over the whole width."""
    columns = np.flatnonzero(subject.any(axis=0))
    if len(columns) == 0 or np.ptp(columns) < 0.85 * subject.shape[1] or _largest_share(subject) > 0.75:
        return False
    model, _, residual = _border_model(_smooth(lab))
    # Several sprites on one plain colour are not a landscape.
    return _flatness(residual) > 0.6 or float(np.ptp(model[..., 0])) > 0.12


def _flatness(residual: NDArray[Any]) -> float:
    """Share of the tolerance to use: a clean studio backdrop needs little, which saves pale subjects."""
    backdrop = residual[residual < _PLAIN_LIMIT]
    if len(backdrop) == 0:
        return 1.0
    return float(np.clip(0.35 + 20.0 * np.quantile(backdrop, 0.9), 0.35, 1.0))


def _ground(lab: Floats, background: Mask, limit: float) -> Mask:
    """A second backdrop below the first one (floor, road), recognised because it spans both sides."""
    none = np.zeros_like(background)
    rest = ~background
    least = max(2, background.shape[0] // 20)
    if min(rest[:, 0].sum(), rest[:, -1].sum()) < least or rest[0].mean() > 0.5:
        return none
    model, noise, _ = _border_model(lab, rest)
    limit = min(1.6 * limit, max(limit, 3.0 * noise))
    match = (np.linalg.norm(lab - model, axis=-1) < limit) & rest
    if min(match[rest[:, 0], 0].mean(), match[rest[:, -1], -1].mean()) < 0.7:
        return none
    return _flood(match)


def _soft_shadow(lab: Floats, model: Floats, limit: float) -> tuple[Mask, Mask]:
    """Cast shadows: darker than the background, same hue. The first mask is stricter: no edge."""
    offset = lab - model
    slope = np.hypot(ndimage.sobel(lab[..., 0], 0), ndimage.sobel(lab[..., 0], 1)) / 8.0
    scale = max(lab.shape[:2]) / _WORK_SIDE
    shadow: Mask = (offset[..., 0] < 1.5 * limit) & (offset[..., 0] > -4.0 * limit)
    shadow &= np.linalg.norm(offset[..., 1:], axis=-1) < 0.35 * limit
    smooth: Mask = ndimage.maximum_filter(slope, 3) < 0.10 * limit / max(scale, 0.2)
    return shadow & smooth & (offset[..., 0] < 0), shadow


def _border_model(lab: Floats, usable: Mask | None = None) -> tuple[Floats, float, NDArray[Any]]:
    """Robust quadratic colour field fitted on the (usable) borders, its noise, and the fit residuals."""
    height, width = lab.shape[:2]
    ring = max(1, round(min(height, width) * 0.025))
    border = np.ones((height, width), dtype=bool)
    border[ring:-ring, ring:-ring] = False
    ys, xs = np.nonzero(border if usable is None else border & usable)
    step = max(1, len(ys) // 6000)
    ys, xs = ys[::step], xs[::step]
    colours = lab[ys, xs]

    def terms(x: NDArray[Any], y: NDArray[Any]) -> NDArray[np.float64]:
        u, v = 2.0 * x / max(1, width - 1) - 1.0, 2.0 * y / max(1, height - 1) - 1.0
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=-1)

    basis = terms(xs, ys)
    # Start from the most populated colour so a subject touching the border does not drag the fit.
    cells = np.round(colours / 0.06).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    mode = np.median(colours[inverse.reshape(-1) == counts.argmax()], axis=0)
    residual = np.linalg.norm(colours - mode, axis=1)
    spread = max(0.08, float(np.quantile(residual, 0.6)))
    ridge = np.diag([1e-6, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2]) * len(ys)
    fit = np.zeros((6, 3))
    for _ in range(12):
        weights = 1.0 / (1.0 + (residual / spread) ** 2) ** 2
        weighted = basis * weights[:, None]
        centred = colours - mode
        fit = np.linalg.solve(weighted.T @ basis + ridge, weighted.T @ centred)
        residual = np.linalg.norm(centred - basis @ fit, axis=1)
        spread = max(0.02, min(spread, 2.0 * float(np.median(residual))))
    grid_y, grid_x = np.mgrid[0:height, 0:width]
    field: Floats = (terms(grid_x, grid_y) @ fit + mode).astype(np.float32)
    return field, float(np.median(residual)) * 1.5, residual


def _graph_cut(lab: Floats) -> Mask:
    """Iterated graph cut (GrabCut style) for photos: the subject is assumed to be around the centre."""
    height, width = lab.shape[:2]
    scale = min(1.0, _CUT_SIDE / max(height, width))
    size = (max(4, round(width * scale)), max(4, round(height * scale)))
    small = np.stack(
        [
            np.asarray(Image.fromarray(lab[..., c]).resize(size, Image.Resampling.BOX), dtype=np.float32)
            for c in range(3)
        ],
        axis=-1,
    )
    # Chroma separates objects better than light and shade.
    pixels = small.reshape(-1, 3).astype(np.float64) * (1.0, 2.0, 2.0)
    y, x = np.mgrid[0 : size[1], 0 : size[0]]
    u = (2.0 * x + 1.0) / size[0] - 1.0
    v = (2.0 * y + 1.0) / size[1] - 1.0
    radius = np.hypot(u, v * np.where(v > 0, 0.8, 1.0)).ravel()  # Subjects tend to stand on the bottom.
    inside = radius < 0.72
    ring = (np.maximum(np.abs(u), -v) > 0.94).ravel()
    prior = 2.2 * (0.75 - radius)
    links = _grid_links(pixels, size)
    for _ in range(5):
        if inside.sum() < 30 or (~inside).sum() < 30:
            break
        ratio = _log_density(pixels, inside) - _log_density(pixels, ~inside | ring)
        score = np.clip(ratio, -6.0, 6.0) + prior - 4.0 * ring
        updated = _min_cut(score, links)
        if (updated == inside).mean() > 0.998:
            break
        inside = updated
    mask = ndimage.binary_fill_holes(inside.reshape(size[1], size[0]))
    labels, count = ndimage.label(mask)
    if count == 0:
        return np.zeros((height, width), dtype=bool)
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    soft = (areas >= 0.15 * areas.max())[labels].astype(np.float32)
    return _resize(ndimage.gaussian_filter(soft, 0.6), (width, height)) > 0.5


def _log_density(pixels: NDArray[np.float64], members: Mask) -> NDArray[np.float64]:
    """Log-likelihood of every pixel under a Gaussian mixture fitted on `members`."""
    sample = pixels[members]
    sample = sample[:: max(1, len(sample) // 4000)]
    _, labels = kmeans2(sample, min(6, len(sample)), minit="++", rng=np.random.default_rng(0), iter=12)
    likelihood = np.full(len(pixels), 1e-12)
    for label in np.unique(labels):
        group = sample[labels == label]
        mean = group.mean(axis=0)
        offset = group - mean
        covariance = offset.T @ offset / len(group) + np.eye(3) * 4e-4
        delta = pixels - mean
        mahalanobis = (delta @ np.linalg.inv(covariance) * delta).sum(axis=1)
        weight = len(group) / len(sample) / np.sqrt(np.linalg.det(covariance))
        likelihood += weight * np.exp(-0.5 * mahalanobis)
    logs: NDArray[np.float64] = np.log(likelihood)
    return logs


def _grid_links(
    pixels: NDArray[np.float64], size: tuple[int, int]
) -> tuple[NDArray[Any], NDArray[Any], NDArray[np.float64]]:
    """8-neighbour links; cutting between two similar colours is expensive."""
    index = np.arange(size[0] * size[1]).reshape(size[1], size[0])
    pairs = [
        (index[:, :-1], index[:, 1:], 1.0),
        (index[:-1], index[1:], 1.0),
        (index[:-1, :-1], index[1:, 1:], 0.707),
        (index[:-1, 1:], index[1:, :-1], 0.707),
    ]
    a = np.concatenate([p.ravel() for p, _, _ in pairs])
    b = np.concatenate([q.ravel() for _, q, _ in pairs])
    gain = np.concatenate([np.full(p.size, g) for p, _, g in pairs])
    gap = ((pixels[a] - pixels[b]) ** 2).sum(axis=1)
    return a, b, gain * (0.3 + 6.0 * np.exp(-gap / (2.0 * max(1e-6, float(gap.mean())))))


def _min_cut(
    score: NDArray[np.float64], links: tuple[NDArray[Any], NDArray[Any], NDArray[np.float64]]
) -> Mask:
    """Binary labelling minimising data (`score` > 0 favours the subject) and link costs."""
    count = len(score)
    source, sink = count, count + 1
    nodes = np.arange(count)
    a, b, cost = links
    rows = np.concatenate([a, b, np.full(count, source), nodes])
    cols = np.concatenate([b, a, nodes, np.full(count, sink)])
    costs = np.concatenate([cost, cost, np.maximum(score, 0.0), np.maximum(-score, 0.0)])
    capacity = sparse.csr_array(
        ((costs * 200.0).astype(np.int32), (rows, cols)), shape=(count + 2, count + 2)
    )
    residual = capacity - maximum_flow(capacity, source, sink).flow
    residual.data = np.maximum(residual.data, 0)
    residual.eliminate_zeros()
    reached = breadth_first_order(residual, source, return_predecessors=False)
    subject = np.zeros(count + 2, dtype=bool)
    subject[reached] = True
    return subject[:count]


def _flood(candidate: Mask) -> Mask:
    """Candidate pixels connected to the image edge."""
    labels, count = ndimage.label(candidate)
    if count == 0:
        return np.zeros_like(candidate)
    keep = np.zeros(count + 1, dtype=bool)
    for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        keep[edge] = True
    keep[0] = False
    flooded: Mask = keep[labels]
    return flooded


def _spread(values: Floats, mask: Mask, sigma: float) -> Floats:
    """Extends `values` known on `mask` to the whole image (normalised blur, on a reduced grid)."""
    step = max(1, int(sigma / 4))
    pad = [(0, -mask.shape[0] % step), (0, -mask.shape[1] % step)]
    weight = np.pad(mask.astype(np.float32), pad)

    def reduce(channel: Floats) -> Floats:
        blocks = channel.reshape(channel.shape[0] // step, step, channel.shape[1] // step, step)
        return blocks.mean(axis=(1, 3), dtype=np.float32)

    small = reduce(weight)
    total = np.zeros_like(small)
    sums = [np.zeros_like(small) for _ in range(3)]
    channels = [reduce(np.pad(values[..., c], pad) * weight) for c in range(3)]
    # Wider and wider kernels, each with a tiny weight, so distant pixels still get a value.
    for scale, gain in ((1.0, 1.0), (4.0, 1e-3), (12.0, 1e-6)):
        blur = sigma / step * scale
        total += gain * ndimage.gaussian_filter(small, blur, mode="constant")
        for c in range(3):
            sums[c] += gain * ndimage.gaussian_filter(channels[c], blur, mode="constant")
    fallback = values[mask].mean(axis=0)
    size = (weight.shape[1], weight.shape[0])
    out = np.empty(values.shape, dtype=np.float32)
    for c in range(3):
        field = np.where(total > 1e-12, sums[c] / np.maximum(total, 1e-12), fallback[c])
        big = Image.fromarray(field.astype(np.float32)).resize(size, Image.Resampling.BILINEAR)
        out[..., c] = np.asarray(big)[: mask.shape[0], : mask.shape[1]]
    return out


def _disk(radius: int) -> Mask:
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    disk: Mask = x * x + y * y <= radius * radius + 0.5
    return disk


def _drop_specks(subject: Mask) -> Mask:
    labels, count = ndimage.label(subject, np.ones((3, 3)))
    if count <= 1:
        return subject
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    keep = areas >= max(8, 0.004 * areas.max())
    kept: Mask = keep[labels]
    return kept


def _open_holes(subject: Mask, distance: Floats, limit: float, candidate: Mask) -> Mask:
    """Background seen through the subject (a mug handle, a bent arm).

    Enclosed areas of background colour are ambiguous: they may also be the white of an eye or a shirt.
    They are opened only when their colour matches tightly, they are not tiny, and what separates them
    from the outside is a real limb: thicker than a drawn outline, thinner than the opening itself.
    """
    holes = np.zeros_like(subject)
    labels, count = ndimage.label(ndimage.binary_erosion(subject & (distance < 0.5 * limit)))
    if count == 0:
        return holes
    extent = float(np.sqrt(subject.sum()))
    areas = np.bincount(labels.ravel())
    depth = ndimage.distance_transform_edt(np.pad(subject, 1))[1:-1, 1:-1]
    for index in np.flatnonzero(areas >= max(12.0, (0.035 * extent) ** 2)):
        if index == 0:
            continue
        region = labels == index
        wall = float(depth[region].min())
        if 0.02 * extent < wall < min(float(np.sqrt(areas[index])), 0.2 * extent):
            holes |= region
    return ndimage.binary_propagation(holes, mask=subject & candidate) if holes.any() else holes


def _matte(rgb: Floats, subject: Mask) -> tuple[Floats, Floats, Floats]:
    """Soft alpha, pure foreground colour and the weight with which it replaces the source colour."""
    reach = 1.5 + max(subject.shape) / 700
    inside = ndimage.distance_transform_edt(subject) if not subject.all() else np.ones(subject.shape)
    outside = ndimage.distance_transform_edt(~subject)
    core = inside > reach + 0.5
    if not core.any():
        core = subject
    back = outside > reach + 0.5
    if not back.any():
        back = ~subject
    fore_colour = _nearest(rgb, core)
    back_colour = _nearest(rgb, back)
    axis = fore_colour - back_colour
    power = (axis * axis).sum(axis=-1)
    mixed = ((rgb - back_colour) * axis).sum(axis=-1) / np.maximum(power, 1.0)
    # Geometric ramp, used where subject and background colours are too close to be unmixed.
    ramp = np.clip((inside - outside) * 0.5 + 0.5, 0.0, 1.0)
    trust = np.clip((power - 300.0) / 1500.0, 0.0, 1.0)
    alpha = np.clip((mixed - 0.06) / 0.86, 0.0, 1.0) * trust + ramp * (1.0 - trust)
    # Never erase what is clearly inside, never keep what is clearly outside.
    alpha = np.maximum(alpha, np.clip(inside / reach - 1.0, 0.0, 1.0))
    alpha = np.minimum(alpha, np.clip(2.0 - outside / reach, 0.0, 1.0))
    alpha = np.where(core, 1.0, np.where(back, 0.0, alpha)).astype(np.float32)

    solid = np.maximum(alpha, 0.35)[..., None]
    pure = np.clip((rgb - (1.0 - solid) * back_colour) / solid, 0.0, 255.0)
    keep = np.clip(alpha * 1.6 - 0.6, 0.0, 1.0)[..., None]
    foreground = (pure * keep + fore_colour * (1.0 - keep)).astype(np.float32)
    band = np.where(alpha < 1.0, 1.0, 0.0).astype(np.float32)
    return alpha, foreground, band


def _nearest(rgb: Floats, mask: Mask) -> Floats:
    """Colour of the closest pixel of `mask`, lightly averaged so the edge does not streak."""
    weight = ndimage.gaussian_filter(mask.astype(np.float32), 1.5)
    blurred = [ndimage.gaussian_filter(rgb[..., c] * mask, 1.5) for c in range(3)]
    average = np.stack(blurred, axis=-1) / np.maximum(weight, 1e-4)[..., None]
    index = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    nearest: Floats = average[index[0], index[1]].astype(np.float32)
    return nearest
