"""Finds out what the silhouette is made of: legs, head, arms, tail, wings, or none of these."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .prepare import B, F, I, Sprite, luminance

BODY = -1


@dataclass(frozen=True)
class Leg:
    mask: B
    hip: tuple[float, float]
    ankle: tuple[float, float]
    far: bool
    #: Drawn darker, when nothing else tells the far leg from the near one.
    shaded: bool
    #: Position in the gait cycle, 0..1.
    phase: float
    #: +1 when the knee bends forward (human leg, fore leg), -1 for a hock.
    knee: int = 1

    @property
    def length(self) -> float:
        return max(1.0, self.ankle[1] - self.hip[1])


@dataclass(frozen=True)
class Limb:
    """A part of the body layer that turns around `pivot`; `mask` tells which pixels belong to it."""

    name: str  # head | front | back | tail | wing_front | wing_back
    mask: B
    pivot: tuple[float, float]
    #: Distance from the pivot (px) over which the joint is blended. 0 for a rigid part.
    blend: float
    #: Arms only: radius of the shoulder, drawn again over the trunk to hide the joint.
    joint: float = 0.0
    #: Arms only: rest direction in degrees, 0 horizontal (away from the body), 90 down.
    angle: float = 0.0


@dataclass(frozen=True)
class Anatomy:
    kind: str  # humanoid | quadruped | winged | blob | object
    front_view: bool
    #: +1 when the sprite looks to the right, -1 to the left.
    forward: int
    hip_y: float
    neck_y: float
    centre_x: float
    core: tuple[float, float]
    legs: tuple[Leg, ...] = ()
    limbs: tuple[Limb, ...] = field(default=())

    @property
    def has_arms(self) -> bool:
        return any(limb.name == "front" for limb in self.limbs)


def analyze(sprite: Sprite, rig: str, facing: str) -> Anatomy:
    solid = without_outline(sprite)
    found = _find_legs(sprite.mask, solid)
    kind = rig if rig != "auto" else _guess_kind(sprite, found)
    if kind in ("humanoid", "quadruped") and sprite.height >= 8 and sprite.width >= 5:
        return _build_legged(sprite, solid, found, kind, facing)
    if kind == "winged" and sprite.width >= 6 and sprite.height >= 5:
        return _build_winged(sprite, facing)
    return _plain(sprite, "blob" if kind == "blob" else "object", facing)


def _plain(sprite: Sprite, kind: str, facing: str) -> Anatomy:
    h, w = sprite.mask.shape
    front = facing == "front" or (facing == "auto" and _symmetry(sprite, 0, h) > 0.8)
    return Anatomy(kind, front, -1 if facing == "left" else 1, float(h), 0.0, w / 2, (0.0, float(w)))


# --- Silhouette measurements -------------------------------------------------------------------------


def without_outline(sprite: Sprite) -> B:
    """Mask without the dark contour lines: two legs are often separated by a line, not by a hole."""
    lum = luminance(sprite.rgba)
    inside = lum[sprite.mask]
    dark = sprite.mask & (lum < min(70.0, float(np.quantile(inside, 0.5)) * 0.6))
    if dark.sum() > 0.5 * sprite.mask.sum():
        return sprite.mask
    plain = sprite.mask & ~dark
    if not sprite.pixel:
        # Blurred contours leave a pale fringe that is not a body part.
        opened = ndimage.binary_opening(plain, iterations=max(1, round(0.01 * sprite.height)))
        plain = opened if opened.any() else plain
    return np.asarray(plain, dtype=np.bool_)


@dataclass(frozen=True)
class _LegScan:
    #: One label per leg, 0 elsewhere.
    labels: I
    count: int
    crotch: int


def _find_legs(mask: B, solid: B) -> _LegScan:
    """Highest row under which the silhouette splits into several parts standing on the ground."""
    best = _LegScan(np.zeros(mask.shape, np.int64), 0, mask.shape[0])
    for source in (solid, mask):
        # The lowest rows are skipped in turn because large feet may touch each other.
        for foot in (0.0, 0.06, 0.12, 0.18):
            scan = _split_scan(source, foot)
            if scan.count >= 2 and scan.crotch < best.crotch - (0.04 * mask.shape[0] if best.count else 0):
                best = scan
        if best.count:
            break
    return best


def _split_scan(mask: B, foot: float) -> _LegScan:
    h, w = mask.shape
    bottom = h - round(foot * h)
    reach = max(1, round(0.12 * h))
    best = _LegScan(np.zeros(mask.shape, np.int64), 0, h)
    for y in range(bottom - 2, int(0.4 * h), -1):
        labels, count = ndimage.label(mask[y:bottom])
        legs = []
        for i in range(1, count + 1):
            ys, xs = np.nonzero(labels == i)
            tall = ys.min() == 0 and ys.max() >= bottom - y - reach
            if tall and np.ptp(xs) + 1 >= max(1.0, 0.04 * w):
                legs.append(i)
        sizes = {i: int((labels == i).sum()) for i in legs}
        # A leg far thinner than the others is a staff, a scabbard or a drawing artefact.
        legs = [i for i in legs if sizes[i] >= 0.25 * max(sizes.values())]
        if len(legs) >= 2:
            out = np.zeros(mask.shape, np.int64)
            for n, i in enumerate(sorted(legs, key=lambda i: float(np.nonzero(labels == i)[1].mean()))):
                out[y:bottom][labels == i] = n + 1
            best = _LegScan(out, len(legs), y)
        elif best.count and best.crotch - y > 0.05 * h:
            break
    return best if h - best.crotch >= max(2.0, 0.07 * h) else _LegScan(best.labels * 0, 0, h)


def _symmetry(sprite: Sprite, top: int, bottom: int) -> float:
    """1 when the rows look the same in a mirror. Side views fail because of the eye and the face."""
    part = sprite.mask[top:bottom]
    cols = np.flatnonzero(part.any(axis=0))
    if cols.size < 3:
        return 1.0
    window = (slice(top, bottom), slice(cols[0], cols[-1] + 1))
    mask = sprite.mask[window]
    lum = luminance(sprite.rgba[window])
    best = 0.0
    for shift in (-1, 0, 1):
        flipped, flum = np.roll(mask[:, ::-1], shift, 1), np.roll(lum[:, ::-1], shift, 1)
        both = mask & flipped
        if both.any():
            overlap = both.sum() / (mask | flipped).sum()
            best = max(best, float(overlap - np.abs(lum - flum)[both].mean() / 110.0))
    return best


def _find_neck(sprite: Sprite, top: int, bottom: int) -> tuple[int, float]:
    """Narrowest row between a wider head and wider shoulders: (row, how marked it is, 0..1)."""
    mask = sprite.mask
    h = mask.shape[0]
    widths = np.array([_widest_run(row) for row in mask], dtype=np.float64)
    best, score = round(0.36 * h), 0.0
    for y in range(max(top + 2, int(0.14 * h)), min(bottom, int(0.62 * h))):
        above, below = widths[top:y].max(initial=0), widths[y + 1 : bottom].max(initial=0)
        if above <= 0 or below <= 0:
            continue
        depth = 1 - widths[y] / min(above, below)
        if depth > score + 1e-9:
            best, score = y, float(depth)
    if score < 0.04:
        # No constriction: the shoulders start where the outline widens the most.
        low, high = max(top + 2, int(0.14 * h)), min(bottom, int(0.55 * h))
        steps = [widths[y : y + 3].max() - widths[max(top, y - 3) : y].max() for y in range(low, high)]
        if steps and max(steps) > 0.15 * mask.shape[1]:
            return low + int(np.argmax(steps)), 0.05
        return best, score
    # A face is often as narrow as the neck (hat, hair): cut where the colours change inside the narrow part.
    end, limit = best, widths[best] * 1.08 + 0.5
    while end + 1 < min(bottom, int(0.62 * h)) and widths[end + 1] <= limit:
        end += 1
    rgb = sprite.rgba[..., :3].astype(np.float64)
    change = []
    for y in range(best, end + 1):
        both = mask[y] & mask[y - 1]
        change.append(float(np.abs(rgb[y] - rgb[y - 1]).sum(axis=1)[both].mean()) if both.any() else 0.0)
    return best + int(np.argmax(np.round(change, 3))), score


def _widest_run(row: B) -> int:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def _guess_kind(sprite: Sprite, legs: _LegScan) -> str:
    h, w = sprite.mask.shape
    if min(h, w) < 6 or _slanted(sprite.mask):
        return "object"
    fill = sprite.mask.sum() / (h * w)
    symmetric = _symmetry(sprite, 0, h) > 0.72
    if symmetric and w > 1.5 * h and fill < 0.65:
        return "winged"
    if legs.count >= 2:
        xs = np.flatnonzero((legs.labels > 0).any(axis=0))
        span, height = float(np.ptp(xs)) + 1, h - legs.crotch
        above = sprite.mask[int(0.25 * h) : legs.crotch]
        body = float(np.mean([_widest_run(r) for r in above])) if len(above) else float(w)
        width = float((legs.labels > 0).sum()) / max(1, height)
        if symmetric and _pointy_top(sprite.mask) > 0.5 and _widest_row(sprite.mask) > 0.72 * h:
            return "object"  # nose cone and fins
        if w > 1.1 * h and span > 0.38 * w:
            if symmetric:
                return "object"
            return "quadruped" if width < 0.75 * span and height > 0.15 * h else "object"
        # Rocket fins or a stand are small compared to the body they carry.
        _, neck = _find_neck(sprite, 0, legs.crotch)
        if height > 0.12 * h and h > 0.75 * w and (body < 0.8 * w or neck > 0.05 or h > w):
            return "humanoid" if _pointy_top(sprite.mask) < 0.75 or neck > 0.12 else "object"
    base = sprite.mask[-max(1, h // 10) :].any(axis=0).sum() / w
    if fill > 0.62 and base > 0.55 and 0.35 < h / w < 1.45:
        return "blob"
    neck_row, depth = _find_neck(sprite, 0, h)
    if 1.2 < h / w < 3.5 and depth > 0.1 and fill > 0.5 and base > 0.3 and 0.2 < neck_row / h < 0.6:
        return "humanoid"
    return "object"


def _slanted(mask: B) -> bool:
    """Elongated along a diagonal: a sword, a staff or an arrow drawn as an item icon."""
    ys, xs = np.nonzero(mask)
    values, vectors = np.linalg.eigh(np.cov(np.stack([xs, ys]).astype(np.float64)))
    tilt = abs(float(np.degrees(np.arctan2(vectors[0, 1], vectors[1, 1]))))
    tilt = min(tilt, 180 - tilt)
    return bool(values[1] > 5 * max(values[0], 1e-9) and 20 < tilt < 70)


def _widest_row(mask: B) -> int:
    return int(np.argmax([_widest_run(row) for row in mask]))


def _pointy_top(mask: B) -> float:
    """1 for a nose cone or a blade, 0 for a head."""
    h, w = mask.shape
    top = float(np.mean([_widest_run(r) for r in mask[: max(1, h // 8)]]))
    return 1 - min(1.0, top / (0.3 * w))


def _guess_forward(sprite: Sprite, kind: str, head: B) -> int:
    """Side the sprite looks at: snout for animals, eye and toes for people. Right when unsure."""
    mask = sprite.mask
    h, w = mask.shape
    if kind == "quadruped":
        top = np.where(mask.any(axis=0), mask.argmax(axis=0), h)
        half = w // 2
        rise = (
            np.sort(top[:half])[: max(1, half // 4)].mean() - np.sort(top[-half:])[: max(1, half // 4)].mean()
        )
        return 1 if rise >= 0 else -1
    vote = 0.0
    ys, xs = np.nonzero(head)
    if xs.size:
        eyes = np.nonzero(_eyes(sprite, head))[1]
        vote += 2.0 * float((eyes - xs.mean()).sum()) / (np.ptp(xs) + 1)
    feet = np.flatnonzero(mask[-max(1, round(0.06 * h)) :].any(axis=0))
    shins = np.flatnonzero(mask[int(0.78 * h) : int(0.88 * h)].any(axis=0))
    if feet.size and shins.size:
        vote += (feet.mean() - shins.mean()) / w * 4
    return -1 if vote < -0.08 else 1


# --- Rigs --------------------------------------------------------------------------------------------


def _build_legged(sprite: Sprite, solid: B, scan: _LegScan, kind: str, facing: str) -> Anatomy:
    h, w = sprite.mask.shape
    top = 0
    crotch = scan.crotch if scan.count >= 2 else round(0.74 * h)
    neck, depth = _find_neck(sprite, top, crotch)
    if depth < 0.04 or neck > crotch - 0.12 * h:
        neck = min(round(0.4 * h), max(2, crotch - round(0.2 * h)))
    centre = _centre_x(sprite, scan, neck, crotch)
    head = _head_mask(sprite.mask, neck, centre) if kind == "humanoid" else np.zeros_like(sprite.mask)
    hy = np.flatnonzero(head.any(axis=1))
    symmetric = bool(hy.size) and _faces_viewer(sprite, head)
    front = facing == "front" or (facing == "auto" and kind == "humanoid" and symmetric)
    forward = {"left": -1, "right": 1}.get(facing) or _guess_forward(sprite, kind, head)
    masks = _leg_masks(sprite, solid, scan, crotch, centre, kind)
    hip_y = crotch - 0.02 * h
    legs = _make_legs(sprite, masks, hip_y, front, forward, kind)
    leg_union = np.any([leg.mask for leg in legs], axis=0)
    columns = np.flatnonzero(leg_union.any(axis=0))
    body = sprite.mask & ~leg_union
    limbs: tuple[Limb, ...]
    if kind == "quadruped":
        core = (float(columns[0]), float(columns[-1] + 1))
        limbs, neck = _animal_limbs(body, core, forward, hip_y)
    else:
        core = _torso_core(sprite, columns, neck, crotch, centre, head)
        limbs = _human_limbs(body, head, core, neck, hip_y, front, forward, sprite.pixel)
        if front and limbs:
            forward = _weapon_side(limbs, centre, forward if facing in ("left", "right") else 0)
            limbs = _human_limbs(body, head, core, neck, hip_y, front, forward, sprite.pixel)
    return Anatomy(kind, front, forward, hip_y, float(neck), centre, core, legs, limbs)


def _centre_x(sprite: Sprite, scan: _LegScan, neck: int, crotch: int) -> float:
    if scan.count >= 2:
        columns = np.flatnonzero((scan.labels > 0).any(axis=0))
        return float(columns[0] + columns[-1] + 1) / 2
    rows = sprite.mask[neck:crotch] if crotch > neck else sprite.mask
    return float(np.median(np.nonzero(rows)[1])) + 0.5 if rows.any() else sprite.width / 2


def _head_mask(mask: B, neck: int, centre: float) -> B:
    """Part above the neck that is over the body; a raised weapon is another component."""
    labels, count = ndimage.label(mask[:neck])
    head = np.zeros_like(mask)
    if count:
        columns = np.arange(mask.shape[1]) + 0.5
        near = np.abs(columns - centre)[None, :] < 0.3 * mask.shape[1]
        weights = [float(((labels == i) & near).sum()) for i in range(1, count + 1)]
        head[:neck] = labels == int(np.argmax(weights)) + 1
    return head


def _faces_viewer(sprite: Sprite, head: B) -> bool:
    only = Sprite(sprite.rgba, head, sprite.pixel, sprite.index, sprite.palette)
    rows = np.flatnonzero(head.any(axis=1))
    balance = _symmetry(only, int(rows[0]), int(rows[-1]) + 1)
    eyes = _eyes(sprite, head)
    if not eyes.any():
        return balance > 0.72
    # Two eyes answer each other in a mirror, the single eye of a profile does not.
    columns = np.flatnonzero(head.any(axis=0))
    face = eyes[:, columns[0] : columns[-1] + 1]
    near = ndimage.binary_dilation(face, np.ones((3, 3), bool), iterations=max(1, round(0.08 * columns.size)))
    return bool((face & near[:, ::-1]).sum() > 0.6 * face.sum() and balance > 0.45)


def _eyes(sprite: Sprite, head: B) -> B:
    """Small dark details inside the head, below the hair."""
    ys, xs = np.nonzero(head)
    lum = luminance(sprite.rgba)
    inner = ndimage.binary_erosion(
        head, np.ones((3, 3), bool), iterations=max(1, round(0.02 * sprite.height))
    )
    dark = inner & (lum < min(90.0, 0.55 * float(np.median(lum[head]))))
    dark[: int(ys.min() + 0.3 * np.ptp(ys))] = False
    labels, _ = ndimage.label(dark, np.ones((3, 3), bool))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return np.asarray(((sizes > 0) & (sizes < 0.08 * xs.size))[labels], dtype=np.bool_)


def _leg_masks(sprite: Sprite, solid: B, scan: _LegScan, crotch: int, centre: float, kind: str) -> list[B]:
    """One mask per leg, contour included. Feet and contours are shared out by proximity."""
    h, w = sprite.mask.shape
    labels = scan.labels
    if scan.count < 2:
        # Robe, or legs drawn as one block: both halves shuffle.
        labels = np.zeros((h, w), np.int64)
        columns = np.arange(w)
        labels[crotch:, columns + 0.5 < centre] = 1
        labels[crotch:, columns + 0.5 >= centre] = 2
        labels[~sprite.mask] = 0
        return [labels == 1, labels == 2] if (labels == 1).any() and (labels == 2).any() else [labels > 0]
    zone = sprite.mask.copy()
    zone[:crotch] = False
    labels = _grow(labels, solid & zone)
    # A shoe separated from its leg by a contour line follows as a whole.
    pieces, count = ndimage.label(solid & zone & (labels == 0))
    nearest = ndimage.distance_transform_edt(labels == 0, return_distances=False, return_indices=True)
    owner = labels[tuple(nearest)]
    if count:
        votes = np.bincount(pieces.ravel() * (scan.count + 1) + owner.ravel())
        table = np.pad(votes, (0, (count + 1) * (scan.count + 1) - votes.size)).reshape(count + 1, -1)
        labels = np.where(pieces > 0, table.argmax(axis=1)[pieces], labels)
    distance, nearest = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    owner = np.where(zone, labels[tuple(nearest)], 0)
    # Something hanging beside the legs (hand, scabbard, cape) stays with the body.
    reach = max(2.0, 0.06 * h)
    rows = np.arange(h)[:, None]
    owner[(distance > reach) & (rows < h - 0.2 * h)] = 0
    # The line above the leg is the hem of the trunk.
    first = np.where((labels > 0).any(axis=0), (labels > 0).argmax(axis=0), 0)
    owner[(rows < first[None, :]) & (rows < crotch + 0.05 * h)] = 0
    contour = zone & ~solid
    masks = []
    for i in range(1, scan.count + 1):
        shared = ndimage.binary_dilation(labels == i, np.ones((3, 3), bool), iterations=1) & contour
        masks.append((owner == i) | shared)
    if kind == "humanoid" and len(masks) > 2:
        masks = sorted(masks, key=lambda m: -int(m.sum()))[:2]
    return [m for m in masks if m.any()]


def _grow(labels: I, region: B) -> I:
    """Spreads the leg labels down into the feet, at the same speed for both."""
    for _ in range(max(labels.shape)):
        spread = np.where(region & (labels == 0), ndimage.maximum_filter(labels, 3), labels)
        if np.array_equal(spread, labels):
            break
        labels = spread
    return labels


def _make_legs(
    sprite: Sprite, masks: list[B], hip_y: float, front: bool, forward: int, kind: str
) -> tuple[Leg, ...]:
    h = sprite.height
    lum = luminance(sprite.rgba)
    ordered = sorted(masks, key=lambda m: float(np.nonzero(m)[1].mean()) * forward)
    shade = [float(lum[m].mean()) for m in ordered]
    legs = []
    for n, mask in enumerate(ordered):
        ys, xs = np.nonzero(mask)
        upper = xs[ys <= ys.min() + max(1, 0.3 * np.ptp(ys))]
        ankle_y = ys.max() + 1 - max(1.0, 0.22 * (ys.max() + 1 - hip_y))
        if kind == "quadruped":
            hind = n < len(ordered) / 2
            pair = n if hind else n - len(ordered) // 2
            phase = (0.0 if hind else 0.25) + 0.5 * pair
            far, shaded = len(ordered) > 2 and shade[n] < max(shade) - 6, False
            knee = -1 if hind else 1
        else:
            phase, knee = 0.5 * n, 1
            far = not front and len(ordered) == 2 and n == int(shade[1] < shade[0] - 1)
            shaded = far and abs(shade[1] - shade[0]) < 6
        hip = (float(upper.mean()) + 0.5, hip_y)
        ankle = (float(np.median(xs[ys >= ankle_y - 0.1 * h])) + 0.5 if front else hip[0], float(ankle_y))
        legs.append(Leg(mask, hip, ankle, far, shaded, phase, knee))
    if not front and len(legs) == (1 if kind == "humanoid" else 2):
        # Side view with the far legs hidden behind the near ones: draw them again, darker.
        legs += [Leg(g.mask, g.hip, g.ankle, True, True, g.phase + 0.5, g.knee) for g in legs]
    return tuple(sorted(legs, key=lambda leg: not leg.far))


def _torso_core(
    sprite: Sprite, legs: I, neck: int, crotch: int, centre: float, head: B
) -> tuple[float, float]:
    """Columns of the trunk; what sticks out of them at torso height is an arm or a held item."""
    left, right = float(legs[0]), float(legs[-1] + 1)
    band = sprite.mask[neck:crotch]
    if not band.any():
        return left, right
    # A gap between the arm and the trunk is the best evidence.
    for row in band:
        edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
        runs = list(zip(edges[::2], edges[1::2], strict=True))
        inside = [r for r in runs if r[0] <= centre <= r[1]]
        if len(runs) > 1 and inside:
            if inside[0] != runs[0]:
                left = max(left, float(inside[0][0]))
            if inside[0] != runs[-1]:
                right = min(right, float(inside[0][1]))
    minimum = 0.3 * float(np.ptp(np.flatnonzero(head.any(axis=0)))) if head.any() else 1.0
    left, right = min(left, centre - minimum), max(right, centre + minimum)
    return _snap_to_contour(sprite, left, neck, crotch), _snap_to_contour(sprite, right, neck, crotch)


def _snap_to_contour(sprite: Sprite, x: float, neck: int, crotch: int) -> float:
    """Moves a cut to the strongest colour edge nearby, which is where the sleeve starts."""
    reach = max(1, round(0.05 * sprite.width))
    band = sprite.rgba[neck:crotch, :, :3].astype(np.float64)
    solid = sprite.mask[neck:crotch]
    best, score = x, 0.0
    for c in range(max(1, round(x) - reach), min(sprite.width - 1, round(x) + reach) + 1):
        both = solid[:, c - 1] & solid[:, c]
        if both.sum() < 0.3 * len(solid):
            continue
        edge = float(np.abs(band[:, c] - band[:, c - 1]).mean(axis=1)[both].mean()) - 3 * abs(c - x)
        if edge > score + 8:
            best, score = float(c), edge
    return best


def _human_limbs(
    body: B,
    head: B,
    core: tuple[float, float],
    neck: int,
    hip_y: float,
    front: bool,
    forward: int,
    pixel: bool,
) -> tuple[Limb, ...]:
    h, w = body.shape
    columns = np.arange(w)[None, :] + 0.5
    rows = np.arange(h)[:, None] + 0.5
    limbs = []
    if head.any():
        base = np.flatnonzero(head[max(0, neck - 2) : neck].any(axis=0))
        pivot_x = float(base.mean()) + 0.5 if base.size else (core[0] + core[1]) / 2
        limbs.append(Limb("head", head, (pivot_x, float(neck)), 0.0))
    for side in (1, -1):
        edge = core[1] if side > 0 else core[0]
        beyond = (columns - edge) * side > 0
        part = body & beyond & ~head & ((rows > neck) | _touches_arm(body & ~head & beyond, neck))
        if side != forward and not front:
            # Side view: the back lobe is a cape, a backpack or hair, it only trails behind.
            if _is_lobe(part, body):
                limbs.append(Limb("tail", part, (edge, neck + 0.18 * (hip_y - neck)), max(1.0, 0.05 * w)))
            continue
        part = _drop_rim(part, edge, side)
        if _is_lobe(part, body):
            name = "front" if side == forward else "back"
            limbs.append(_arm(name, part, body, edge, side, 0.3 * (hip_y - neck), pixel))
    return tuple(limbs)


def _is_lobe(part: B, body: B) -> bool:
    reach = np.flatnonzero(part.any(axis=0)).size
    return bool(reach >= max(2.0, 0.07 * body.shape[1]) and part.sum() >= 0.015 * body.sum())


def _drop_rim(part: B, edge: float, side: int) -> B:
    """Leaves to the trunk its own contour: runs starting at the cut that hardly stick out."""
    if not part.any():
        return part
    thin = max(1, round(0.03 * part.shape[1]))
    outward = part[:, round(edge) :] if side > 0 else part[:, : round(edge)][:, ::-1]
    # Length of the run touching the cut, row by row.
    length = np.where(outward.all(axis=1), outward.shape[1], np.argmin(outward, axis=1))
    steps = np.arange(outward.shape[1])[None, :]
    kept = outward & ~((length <= thin)[:, None] & (steps < length[:, None]))
    out = np.zeros_like(part)
    if side > 0:
        out[:, round(edge) :] = kept
    else:
        out[:, : round(edge)] = kept[:, ::-1]
    return out


def _arm(name: str, part: B, body: B, edge: float, side: int, thickest: float, pixel: bool) -> Limb:
    """Places the shoulder where the arm really meets the trunk."""
    column = int(edge) if side > 0 else int(edge) - 1
    column = min(max(column, 0), part.shape[1] - 1)
    inner = min(max(column - side, 0), part.shape[1] - 1)
    contact = np.flatnonzero(part[:, column] & body[:, inner])
    if not contact.size:
        contact = np.flatnonzero(part.any(axis=1))[:3]
    # Only the first block of rows: lower down, the hand may touch the hip again.
    breaks = np.flatnonzero(np.diff(contact) > 1)
    contact = contact[: int(breaks[0]) + 1] if breaks.size else contact
    ys, xs = np.nonzero(part)
    thickness = max(2.0, min(float(contact.size), thickest, 0.6 * (float(np.ptp(xs)) + 1)))
    # Drawings: the joint sits on the cut. Pixel art: slightly inside, the shoulder is redrawn on top.
    inset = 0.25 * thickness if pixel else 0.0
    pivot = (edge - side * inset, float(contact[0]) + thickness / 2)
    dx, dy = (xs + 0.5 - pivot[0]) * side, ys + 0.5 - pivot[1]
    far = np.hypot(dx, dy)
    tip = far >= 0.8 * far.max()
    aim_x, aim_y = float(dx[tip].mean()), float(dy[tip].mean())
    if dy.min() < -1.5 * thickness and dy.max() > thickness:
        # An item held upright: its own direction, from the hand to the tip, is what the eye follows.
        up, low = dy <= dy.min() + 1.5, dy >= dy.max() - 0.35 * np.ptp(dy)
        aim_x, aim_y = float(dx[up].mean() - dx[low].mean()), float(dy[up].mean() - dy[low].mean())
    angle = float(np.degrees(np.arctan2(aim_y, aim_x)))
    return Limb(name, part, pivot, 0.0, 0.5 * thickness + 0.5, angle)


def _touches_arm(part: B, neck: int) -> B:
    """Parts above the neck line that are connected to something below it (raised weapon)."""
    labels, _ = ndimage.label(part, np.ones((3, 3)))
    low = np.unique(labels[neck:])
    return np.asarray(np.isin(labels, low[low > 0]), dtype=np.bool_)


def _weapon_side(limbs: tuple[Limb, ...], centre: float, wanted: int) -> int:
    """Front view: the attack goes to the side of the held item, i.e. of the biggest arm."""
    if wanted:
        return wanted
    arms = [limb for limb in limbs if limb.name in ("front", "back")]
    if not arms:
        return 1
    biggest = max(arms, key=lambda limb: int(limb.mask.sum()))
    return 1 if np.nonzero(biggest.mask)[1].mean() > centre else -1


def _animal_limbs(
    body: B, core: tuple[float, float], forward: int, hip_y: float
) -> tuple[tuple[Limb, ...], int]:
    h, w = body.shape
    columns = np.arange(w)[None, :] + 0.5
    front_x, rear_x = (core[1], core[0]) if forward > 0 else (core[0], core[1])
    front_x -= forward * 0.04 * w
    trunk = np.flatnonzero(body[:, int(core[0]) : int(core[1])].any(axis=1))
    middle = body[:, int((core[0] + core[1]) / 2)]
    back_y = int(middle.argmax()) if middle.any() else int(trunk[0]) if trunk.size else 0
    limbs = []
    head = body & ((columns - front_x) * forward > 0)
    if head.sum() > 0.03 * body.sum():
        limbs.append(Limb("head", head, (front_x, back_y + 0.35 * (hip_y - back_y)), 0.05 * w))
    tail = body & ((columns - rear_x) * forward < 0)
    if tail.sum() > 0.01 * body.sum():
        limbs.append(Limb("tail", tail, (rear_x, back_y + 0.2 * (hip_y - back_y)), 0.03 * w))
    return tuple(limbs), back_y


def _build_winged(sprite: Sprite, facing: str) -> Anatomy:
    mask = sprite.mask
    h, w = mask.shape
    columns = np.arange(w)[None, :] + 0.5
    if facing in ("auto", "front") and (facing == "front" or _symmetry(sprite, 0, h) > 0.6):
        heights = mask.sum(axis=0).astype(np.float64)
        centre = w / 2
        near = heights[int(0.4 * w) : int(np.ceil(0.6 * w))].max()
        half = 0.1 * w
        while half < 0.25 * w and heights[int(centre - half)] > 0.7 * near:
            half += 0.5
        root = 0.45 * h
        limbs = tuple(
            Limb(name, mask & ((columns - centre) * side > half), (centre + side * half, root), 0.04 * w)
            for name, side in (("wing_front", 1), ("wing_back", -1))
        )
        return Anatomy(
            "winged", True, 1, 0.75 * h, 0.35 * h, centre, (centre - half, centre + half), (), limbs
        )
    # Side view: the trunk is the biggest disc of the silhouette, the wing is what rises above it.
    depth: F = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    cy, cx = (float(v) + 0.5 for v in np.unravel_index(int(depth.argmax()), depth.shape))
    radius = float(depth.max())
    forward = {"left": -1, "right": 1}.get(facing) or _guess_forward(sprite, "winged", mask)
    rows = np.arange(h)[:, None] + 0.5
    root = cy - 0.35 * radius
    ahead = (columns - cx) * forward
    over = mask & (rows < root) & (ahead < 0.9 * radius)
    labels, count = ndimage.label(over)
    if count:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        over = labels == int(sizes.argmax())
    limbs = ()
    if over.any() and root - np.flatnonzero(over.any(axis=1))[0] > 0.15 * h:
        limbs = (Limb("wing_front", over, (cx, root), 0.0),)
    return Anatomy("winged", False, forward, 0.75 * h, 0.35 * h, cx, (cx - radius, cx + radius), (), limbs)
