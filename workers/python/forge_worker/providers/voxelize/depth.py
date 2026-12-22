"""Infers a plausible third dimension. Geometry rules only: nothing here knows what the object is."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .anatomy import ARM_LEFT, ARM_RIGHT, HEAD, LEG_LEFT, LEG_RIGHT, TORSO, Body
from .grid import Cells

I = NDArray[np.int64]  # noqa: E741
B = NDArray[np.bool_]
F = NDArray[np.float64]

MODES = ("auto", "flat", "rounded", "body", "layered")
BACKS = ("auto", "mirror", "plain")
_EIGHT = np.ones((3, 3), dtype=bool)


@dataclass
class Volume:
    """`color[x, y, z]` is a palette index + 1, 0 where empty. Y is up, the front faces +Z.

    `part` holds the body part of each voxel (0 when there is no rig).
    """

    color: I
    part: I
    palette: NDArray[np.uint8]


@dataclass
class Relief:
    """Per-cell description of the volume: voxels go from -back to +front, except |z| < hollow."""

    front: I
    back: I
    hollow: I


def edge_distance(mask: B) -> F:
    """Euclidean distance to the outside, 1 on border cells; the image frame counts as outside."""
    return np.asarray(ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1])


def build_volume(cells: Cells, body: Body | None, mode: str, thickness: int, back: str) -> Volume:
    scale = thickness / 100
    details = _find_details(cells, body)
    if mode == "auto" and body is None:
        mode, factor = _choose_mode(cells)
        scale *= factor
    if mode == "auto" and body is not None:
        relief = _character(cells, body, details, scale)
    elif mode == "flat":
        depth = max(1, round(0.15 * max(cells.mask.shape) * scale))
        shape = cells.mask.shape
        relief = Relief(
            np.full(shape, (depth - 1) // 2), np.full(shape, depth // 2), np.zeros(shape, dtype=np.int64)
        )
    elif mode == "rounded":
        relief = _symmetric(_inflate(cells.mask) * scale)
    elif mode == "body":
        relief = _symmetric(_revolve(cells.mask) * scale)
    else:
        relief = _layered(cells, details, scale)
    if mode != "flat":
        _level_details(cells, np.zeros_like(details) if body is None else body.parts, relief, details)
    plain = back == "plain" or (back == "auto" and body is not None)
    return _fill(cells, body, relief, details, plain)


def _level_details(cells: Cells, parts: I, relief: Relief, details: I) -> None:
    """Eyes and other small features lie on one plane, and nothing right above may hide them."""
    regions = []
    for color in np.unique(cells.index[details > 0]):
        labels, count = ndimage.label((cells.index == color) & (details > 0), structure=_EIGHT)
        regions += [labels == i for i in range(1, count + 1)]
    for region in regions:
        level = int(np.median(relief.front[region]))
        relief.front[region] = level
        ys, xs = np.nonzero(region)
        above = (
            slice(max(0, int(ys.min()) - 5), int(ys.min())),
            slice(max(0, int(xs.min()) - 2), int(xs.max()) + 3),
        )
        same = parts[above] == parts[ys[0], xs[0]]
        relief.front[above] = np.where(same, np.minimum(relief.front[above], level + 1), relief.front[above])


def _symmetric(half: F) -> Relief:
    """`half` is a real-valued half thickness; voxels are centered on the z = 0 slice."""
    h = np.maximum(np.round(half - 0.5), 0).astype(np.int64)
    return Relief(h, h.copy(), np.zeros_like(h))


def _choose_mode(cells: Cells) -> tuple[str, float]:
    """Picks an inference from the silhouette; the factor keeps thin objects from getting bulky."""
    mask = cells.mask
    rows, cols = mask.shape
    fill = mask.sum() / mask.size
    if fill > 0.97 and min(rows, cols) > 6:
        return "flat", 1.0
    if _wheels(cells).any():
        return "layered", 1.0
    radius = edge_distance(mask).max()
    if 2 * radius < 0.3 * max(rows, cols):
        return "rounded", 0.8
    padded = np.pad(mask, 1)
    # Long straight walls and tops betray built objects; organic shapes have none. The underside is
    # left out: anything drawn standing on the ground is flat there.
    straight, total = 0, 0
    steps = padded.astype(np.int8)
    for vertical, lines in ((False, np.diff(steps, axis=0)), (True, np.diff(steps, axis=1).T)):
        for line in lines:
            for sign in (1, -1) if vertical else (1,):
                labels, count = ndimage.label(line == sign)
                sizes = np.bincount(labels.ravel(), minlength=1)[1:]
                total += int(sizes.sum())
                straight += int(sizes[sizes >= max(4, 0.24 * max(rows, cols))].sum()) if count else 0
    if straight > 0.3 * total:
        return "layered", 1.0
    overlap = (mask & mask[:, ::-1]).sum() / (mask | mask[:, ::-1]).sum()
    widest = int(mask.sum(1).argmax())
    # Tall objects standing on a narrower foot (trees, vases, mushrooms) look turned on a lathe.
    foot = mask[-1].sum() / max(mask.sum(1).max(), 1)
    if overlap > 0.8 and foot > 0.12 and rows >= 0.9 * cols and widest < rows * 0.85:
        return "body", 0.95
    return "rounded", 0.75


def _local_radius(mask: B, distance: F) -> F:
    """Radius of the largest disc that fits in the shape and covers each cell (at least 1)."""
    local = np.zeros_like(distance)
    rows, cols = np.indices(mask.shape)
    order = np.argsort(distance[mask])
    for y, x in np.argwhere(mask)[order]:
        r = distance[y, x]
        reach = (rows - y) ** 2 + (cols - x) ** 2 < r * r
        local[reach] = np.maximum(local[reach], r)
    return np.where(mask, np.maximum(local, 1.0), 1.0)


def _inflate(mask: B) -> F:
    """Balloon profile whose radius follows the local width, so thin parts stay thin."""
    distance = edge_distance(mask)
    local = _local_radius(mask, distance)
    smooth = ndimage.gaussian_filter(local * mask, 1.0) / np.maximum(
        ndimage.gaussian_filter(mask.astype(np.float64), 1.0), 1e-9
    )
    d = np.minimum(distance - 0.25, smooth)
    half = np.where(mask, np.sqrt(np.maximum(smooth**2 - (smooth - d) ** 2, 0.0)), 0.0)
    return half if distance.max() < 4 else np.asarray(ndimage.gaussian_filter(half, 0.9))


def _revolve(mask: B) -> F:
    """Every horizontal run becomes a disc, as if turned on a lathe, limited by the local thickness."""
    half = np.zeros(mask.shape)
    limit = edge_distance(mask).max() * 1.25
    for y, row in enumerate(mask):
        labels, count = ndimage.label(row)
        for i in range(1, count + 1):
            xs = np.flatnonzero(labels == i)
            radius = len(xs) / 2
            across = (xs - xs.mean()) / radius
            half[y, xs] = min(radius, limit) * np.sqrt(np.maximum(1 - across**2, 0.0))
    return half


def _find_details(cells: Cells, body: Body | None) -> I:
    """Small enclosed color regions: 1 = should sink (glass, dark), 2 = should stand out, 3 = flush."""
    mask, lab = cells.mask, cells.lab
    details = np.zeros(mask.shape, dtype=np.int64)
    edge = mask & ndimage.binary_dilation(~np.pad(mask, 1), _EIGHT)[1:-1, 1:-1]
    twice = mask.shape[1] - 1
    for color in range(len(cells.palette)):
        labels, count = ndimage.label(cells.index == color, structure=_EIGHT)
        halo = ndimage.binary_dilation(labels > 0, _EIGHT) & mask & (labels == 0)
        if not halo.any():
            continue
        contrast = float(np.linalg.norm(lab[cells.index[halo]] - lab[color], axis=1).mean())
        if contrast < 0.08:
            continue  # Only shading.
        for i in range(1, count + 1):
            region = labels == i
            size = int(region.sum())
            if size > 0.07 * mask.sum() or (region & edge).any():
                continue
            light, chroma = lab[color, 0], np.hypot(lab[color, 1], lab[color, 2])
            if body is None:
                cool = lab[color, 2] < 0 and chroma > 0.03
                rows, cols = np.nonzero(region)
                boxy = size / ((np.ptp(rows) + 1) * (np.ptp(cols) + 1)) > 0.8
                glass = boxy and size >= 3 and cool and light > 0.3
                neutral = chroma < 0.04 or contrast < 0.16  # Eyes, highlights, shading.
                details[region] = 1 if glass else 3 if neutral else 2
            else:
                centered = abs(np.nonzero(region)[1].mean() * 2 - twice) < 2.5
                ys, xs = np.nonzero(region)
                tall = np.ptp(ys) >= np.ptp(xs) or ys.min() >= body.neck  # A mouth stays flush.
                nose = centered and tall and chroma > 0.09 and light > 0.5 and size <= 0.02 * mask.sum()
                details[region] = 2 if nose else 3
    return details


def _soft_box(distance: F, half: float) -> F:
    """Box profile with just its outermost ring pulled back."""
    drop = np.where(distance < 1.5, min(1.0, half * 0.22), 0.0)
    if half > 6:
        drop += np.where(distance < 1.2, 1.0, 0.0) + np.where((distance >= 1.5) & (distance < 2.3), 1.0, 0.0)
    return np.maximum(half - drop, 0.5)


def _layered(cells: Cells, details: I, scale: float) -> Relief:
    """Box-like volume whose depth changes from one color part to the next."""
    mask, lab = cells.mask, cells.lab
    distance = edge_distance(mask)
    rows, cols = mask.shape
    base = min(2 * distance.max(), 0.9 * min(rows, cols), 0.75 * max(rows, cols)) * scale
    half = np.zeros(mask.shape)
    hollow = np.zeros(mask.shape, dtype=np.int64)
    widths = mask.sum(1)
    inset = np.zeros(mask.shape, dtype=bool)
    recess = np.zeros(mask.shape)
    for region in _color_parts(cells):
        if details[region].all():
            inset |= region
            continue
        ys, xs = np.nonzero(region)
        width = np.ptp(xs) + 1
        outline = int(ndimage.binary_dilation(np.pad(region, 1)).sum() - region.sum())
        touching = ndimage.binary_dilation(region) & ~region
        if (touching & mask).sum() > 0.6 * outline:
            # Mostly surrounded: a door or a lamp follows the wall, slightly set back when dark.
            inset |= region
            recess[region] = 1 if lab[cells.index[region], 0].mean() < 0.5 else 0
            continue
        ratio = float(np.clip(width / (0.6 * widths.max()), 0.45, 1.0))
        half[region] = base / 2 * ratio
        # Overhang: a wide part resting on something narrower, typically a roof or a lid.
        below = int(ys.max()) + 1
        if below < rows and ys.min() <= rows * 0.35 and width > 0.75 * cols and widths[below] < width:
            half[region] += 1
    if (mask & ~inset).any():
        near = ndimage.distance_transform_edt(inset | ~mask, return_distances=False, return_indices=True)
        half = np.where(inset, half[near[0], near[1]] - recess, half)
    else:
        half[mask] = base / 2
    for part, thin in _thin_parts(mask, distance):
        half[part] = np.minimum(half[part], max(1.0, 0.6 * thin))
    foot = _wheels(cells)
    if not foot.any():
        for leg, wide in side_legs(mask):
            above = int(np.nonzero(leg)[0].min()) - 1
            depth = float(np.median(half[above][leg.any(0) & mask[above]]))
            half[leg] = depth
            hollow[leg] = max(0, round(depth + 0.5 - max(1.0, wide)))
    else:
        half[foot] = base / 2 + 1
        hollow[foot & ~_core_of_body(mask, foot)] = max(0, round(base / 2) - max(2, round(base * 0.18)))
    shaped = np.zeros(mask.shape)
    for value in np.unique(half[mask]):
        level = half == value
        shaped[level] = _soft_box(distance[level], float(value))
    shaped[foot] = half[foot]
    relief = _symmetric(shaped)
    # Windows are set back, colored ornaments and handles stick out, on both faces.
    if base >= 4:
        shift = np.where(details == 1, -1, 0) + np.where(details == 2, 1, 0)
        relief.front = np.where(mask, np.maximum(relief.front + shift, 0), relief.front)
        relief.back = np.where(mask, np.maximum(relief.back + shift, 0), relief.back)
    relief.hollow = np.minimum(hollow, relief.front)
    return relief


def _thin_parts(mask: B, distance: F) -> list[tuple[B, float]]:
    """Elongated appendages (tail, horn, handle) much thinner than the main volume, with their width."""
    local = _local_radius(mask, distance)
    labels, count = ndimage.label(mask & (local < 0.42 * distance.max()))
    found = []
    for i in range(1, count + 1):
        part = labels == i
        ys, xs = np.nonzero(part)
        width = 2 * float(local[part].mean()) - 1
        if max(np.ptp(ys), np.ptp(xs)) + 1 >= 2.5 * width:
            found.append((part, width))
    return found


def side_legs(mask: B) -> list[tuple[B, float]]:
    """Two or more narrow supports under a body seen from the side: each one stands for a pair."""
    rows, cols = mask.shape
    counts = np.array([ndimage.label(row)[1] for row in mask])
    top = rows
    while top > 0 and counts[top - 1] >= 2:
        top -= 1
    if rows - top < max(2, 0.1 * rows) or top < 0.2 * rows:
        return []
    below = mask.copy()
    below[:top] = False
    labels, count = ndimage.label(below)
    legs = []
    for i in range(1, count + 1):
        leg = labels == i
        width = float(np.median(leg.sum(1)[leg.any(1)]))
        if not leg[-1].any() or not (leg[top] & mask[top - 1]).any() or width > 0.35 * cols:
            return []
        legs.append((leg, width))
    return legs if len(legs) >= 2 else []


def _color_parts(cells: Cells) -> list[B]:
    """Connected regions, shades of the same hue being fused so that drawn shading stays flat."""
    lab = cells.lab
    group = np.arange(len(lab))
    for i in range(len(lab)):
        for j in range(i):
            hue = np.linalg.norm(lab[i, 1:] - lab[j, 1:])
            if hue < 0.06 and abs(lab[i, 0] - lab[j, 0]) < 0.17:
                group[group == group[i]] = group[j]
    parts = []
    grouped = np.where(cells.mask, group[cells.index], -1)
    for g in np.unique(group):
        labels, count = ndimage.label(grouped == g)
        parts += [labels == i for i in range(1, count + 1)]
    return parts


def _wheels(cells: Cells) -> B:
    """At least two dark blobs of similar size standing on the ground line."""
    mask, lab = cells.mask, cells.lab
    dark = mask & (lab[cells.index, 0] < 0.45) & (np.hypot(lab[cells.index, 1], lab[cells.index, 2]) < 0.06)
    labels, count = ndimage.label(dark, structure=_EIGHT)
    found = []
    for i in range(1, count + 1):
        blob = labels == i
        ys, xs = np.nonzero(blob)
        tall, wide = np.ptp(ys) + 1, np.ptp(xs) + 1
        if blob[-1].any() and 0.6 <= wide / tall <= 1.7 and wide >= 2 and tall < mask.shape[0] * 0.6:
            found.append(ndimage.binary_fill_holes(blob))
    if len(found) < 2:
        return np.zeros_like(mask)
    sizes = [int(b.sum()) for b in found]
    if max(sizes) > 2 * min(sizes):
        return np.zeros_like(mask)
    return np.asarray(np.logical_or.reduce(found) & mask)


def _core_of_body(mask: B, wheels: B) -> B:
    """Wheel cells that also have bodywork next to them: only what hangs below may be hollowed."""
    rows = np.flatnonzero((mask & ~wheels).any(1))
    limit = int(rows.max()) if len(rows) else 0
    core = np.zeros_like(mask)
    core[: limit + 1] = True
    return core


def _character(cells: Cells, body: Body, details: I, scale: float) -> Relief:
    """Toy-figure proportions: deep head, flatter torso, square limbs, shoes pointing forward."""
    mask, parts = cells.mask, body.parts
    distance = edge_distance(mask)

    def span(part: int, axis: int) -> float:
        """Typical extent of a part, robust to a held item or a pointed hat."""
        sizes = (parts == part).sum(axis)
        return float(np.percentile(sizes[sizes > 0], 70)) if sizes.any() else 0.0

    torso_width = span(TORSO, 1)
    # Capped: a held sword or shield widens the arm on the drawing, not in depth.
    arm = min(max(span(ARM_LEFT, 1), span(ARM_RIGHT, 1)), 0.5 * torso_width)
    leg = max(span(LEG_LEFT, 1), span(LEG_RIGHT, 1))
    head_height = float(np.ptp(np.nonzero(parts == HEAD)[0]) + 1)
    torso = max(0.62 * torso_width, leg)
    depth = {
        HEAD: max(min(0.82 * span(HEAD, 1), 1.1 * head_height), torso),
        TORSO: torso,
        ARM_LEFT: min(max(arm, 1.0), torso),
        ARM_RIGHT: min(max(arm, 1.0), torso),
        LEG_LEFT: min(max(1.1 * leg, 1.0), torso),
        LEG_RIGHT: min(max(1.1 * leg, 1.0), torso),
    }
    half = np.zeros(mask.shape)
    for part, value in depth.items():
        cells_of = parts == part
        reach = (
            distance[cells_of] if value >= 6 or part in (HEAD, TORSO) else np.full(int(cells_of.sum()), 9.0)
        )
        half[cells_of] = _soft_box(reach, max(0.5, value * scale / 2))
    relief = _symmetric(half)
    relief.front += np.where(details == 2, 1, 0)

    hair = hair_region(cells, body)
    if hair is not None and depth[HEAD] * scale >= 5:
        # Hair (or a hat) wraps the skull: one voxel thicker on the front and on the back.
        relief.front += hair
        relief.back[parts == HEAD] += 1
    for part in (LEG_LEFT, LEG_RIGHT):
        relief.front += _shoe(cells, parts == part, leg)
    return relief


def _shoe(cells: Cells, leg: B, width: float) -> I:
    """Bottom rows of a leg when their color differs from the rest of it."""
    out = np.zeros(leg.shape, dtype=np.int64)
    ys = np.flatnonzero(leg.any(1))
    if len(ys) < 3 or width < 2:
        return out
    lab = cells.lab
    sole = lab[cells.index[ys[-1]][leg[ys[-1]]]].mean(0)
    top = lab[cells.index[ys[0]][leg[ys[0]]]].mean(0)
    if np.linalg.norm(sole - top) < 0.08:
        return out
    for y in ys[::-1]:
        tone = lab[cells.index[y][leg[y]]].mean(0)
        if np.linalg.norm(tone - sole) > np.linalg.norm(tone - top) or y < ys[len(ys) // 3]:
            break
        out[y][leg[y]] = max(1, round(width * 0.3))
    return out


def hair_region(cells: Cells, body: Body) -> B | None:
    """Cells of the color family found on top of the head, connected to it. None for a bald head."""
    head, lab = body.parts == HEAD, cells.lab
    rows = np.flatnonzero(head.any(1))
    top = cells.index[rows[0] : rows[0] + 2][head[rows[0] : rows[0] + 2]]
    seed = int(np.bincount(top).argmax())
    face_rows = slice(rows[0] + int(len(rows) * 0.45), rows[-1] + 1)
    face = cells.index[face_rows][head[face_rows]]
    skin = int(np.bincount(face).argmax())
    _, red, yellow = lab[skin]
    if np.linalg.norm(lab[seed] - lab[skin]) < 0.08 or red < 0 or yellow < 0.015:
        return None  # Bald, or a helmet: only a warm face tells hair from a crest.
    to_hair = np.linalg.norm((lab - lab[seed]) * (0.6, 1.5, 1.5), axis=1)
    to_skin = np.linalg.norm((lab - lab[skin]) * (0.6, 1.5, 1.5), axis=1)
    family = head & (to_hair < np.minimum(to_skin, 0.16))[cells.index]
    labels, _ = ndimage.label(family, structure=_EIGHT)
    kept = np.unique(labels[rows[0] : rows[0] + 2])
    hair = np.isin(labels, kept[kept > 0])
    share = hair.sum() / head.sum()
    return hair if 0.12 < share < 0.95 else None


def _replace(cells: Cells, bad: B, source: B) -> I:
    """Colors of `cells` with the `bad` cells painted like the closest `source` cell."""
    if not bad.any() or not source.any():
        return cells.index.copy()
    near = ndimage.distance_transform_edt(~source, return_distances=False, return_indices=True)
    return np.where(bad, cells.index[near[0], near[1]], cells.index)


def _fill(cells: Cells, body: Body | None, relief: Relief, details: I, plain: bool) -> Volume:
    mask = cells.mask
    rows, cols = mask.shape
    inner = details > 0
    core = _replace(cells, inner, mask & ~inner)
    rear = core.copy() if plain else cells.index.copy()
    hair = hair_region(cells, body) if body is not None and plain else None
    if hair is not None and body is not None:
        head = body.parts == HEAD
        ys = np.flatnonzero(head.any(1))
        nape = np.zeros_like(head)
        nape[: ys[0] + max(1, round(len(ys) * 0.88))] = True
        covered = head & nape & (~hair | inner)
        # Take the paint away from the hairline, where shades mix with the skin.
        clean = hair & ~inner & ~ndimage.binary_dilation(head & ~hair, _EIGHT)
        rear = np.where(covered, _replace(cells, covered, clean if clean.any() else hair), rear)

    deep = int(max(relief.front[mask].max(), relief.back[mask].max()))
    z = np.arange(-deep, deep + 1)
    solid = mask[..., None] & (z <= relief.front[..., None]) & (z >= -relief.back[..., None])
    solid &= np.abs(z) >= relief.hollow[..., None]
    paint = np.repeat(core[..., None], len(z), axis=2)
    if hair is not None:
        paint = np.where(z < 0, rear[..., None], paint)
    paint = np.where(z == relief.front[..., None], cells.index[..., None], paint)
    paint = np.where(z == -relief.back[..., None], rear[..., None], paint)
    flat = relief.front + relief.back == 0
    paint = np.where(flat[..., None], cells.index[..., None], paint)
    volume = np.where(solid, paint + 1, 0)
    # (row, col, z) to (x, y up, z).
    color = volume[::-1].transpose(1, 0, 2)
    parts = np.zeros((rows, cols), dtype=np.int64) if body is None else body.parts
    part = np.where(color > 0, parts[::-1].T[..., None], 0)
    used = color.any(axis=(0, 1))
    first, last = int(used.argmax()), len(z) - int(used[::-1].argmax())
    return Volume(color[..., first:last], part[..., first:last], cells.palette)
