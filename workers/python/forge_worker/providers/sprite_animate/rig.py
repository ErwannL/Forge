"""Deformation rig: moves every (supersampled) source pixel to its place for a given pose."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .anatomy import Anatomy, Leg, Limb, without_outline
from .pose import Foot, Pose
from .prepare import B, F, I, Sprite


@dataclass(frozen=True)
class Points:
    """One layer: `source` indexes the supersampled sprite, (x, y) are sprite-space positions."""

    source: I
    x: F
    y: F
    dark: bool = False


def _smooth(v: F) -> F:
    v = np.clip(v, 0.0, 1.0)
    return v * v * (3 - 2 * v)


def _rotate(x: F, y: F, pivot: tuple[float, float], degrees: F | float) -> tuple[F, F]:
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    dx, dy = x - pivot[0], y - pivot[1]
    return pivot[0] + dx * c - dy * s, pivot[1] + dx * s + dy * c


class Rig:
    """`occupied` is the supersampled mask (`factor` samples per pixel)."""

    def __init__(self, sprite: Sprite, anatomy: Anatomy, occupied: B, factor: int) -> None:
        self.sprite = sprite
        self.anatomy = anatomy
        self.factor = factor
        self.height = float(sprite.height)
        self.shape = occupied.shape
        # Smoothed contours may leave the original mask: such samples take the part of their neighbour.
        self._nearest = ndimage.distance_transform_edt(
            ~sprite.mask, return_distances=False, return_indices=True
        )
        legs = np.zeros(sprite.mask.shape, dtype=np.bool_)
        for leg in anatomy.legs:
            legs |= leg.mask
        self._occupied = occupied
        self._ink, self._ink_width = self._find_contour()
        apart = legs.copy()
        for limb in anatomy.limbs:
            if limb.blend == 0:
                apart |= limb.mask
        self.body = np.flatnonzero(occupied & ~(self._expand(apart) & ~self._collar(sprite, anatomy)))
        self.legs = [self._leg_points(leg) for leg in anatomy.legs]
        #: Parts that bend with the trunk, with their blending weight.
        self.soft: list[tuple[Limb, F]] = []
        #: Parts that keep their shape and turn around a joint, in drawing order.
        self.rigid: list[tuple[Limb, I]] = []
        self._seams: dict[str, B] = {}
        x, y = self._coords(self.body)
        for limb in anatomy.limbs:
            if limb.blend == 0:
                self.rigid.append((limb, self._with_joint(limb, occupied, legs)))
                self._seams[limb.name] = self._seam(limb, apart)
                continue
            weight = self._expand(limb.mask).ravel()[self.body].astype(np.float64)
            self.soft.append((limb, weight * _smooth(np.abs(x - limb.pivot[0]) / limb.blend)))
        self._ramp = self._ramp_at(y)

    def _find_contour(self) -> tuple[int, float]:
        """A sample of the contour line and its width; (-1, 0) when the sprite is not outlined."""
        contour = self.sprite.mask & ~without_outline(self.sprite)
        rim = self.sprite.mask & ~ndimage.binary_erosion(
            self.sprite.mask, iterations=1 if self.sprite.pixel else 3
        )
        if (contour & rim).sum() < 0.7 * rim.sum():
            return -1, 0.0
        depth = ndimage.distance_transform_edt(np.pad(contour, 1))[1:-1, 1:-1]
        y, x = np.unravel_index(int((depth * (contour & rim)).argmax()), depth.shape)
        return self._sample(int(y), int(x)), float(np.median(depth[contour & rim])) + 0.5

    def _sample(self, y: int, x: int) -> int:
        """Index of the central sample of a pixel."""
        middle = self.factor // 2
        return (y * self.factor + middle) * int(self.shape[1]) + x * self.factor + middle

    def _collar(self, sprite: Sprite, anatomy: Anatomy) -> B:
        """Bottom of the head, also drawn on the trunk of illustrations so that nodding opens no gap."""
        keep = np.zeros(sprite.mask.shape, dtype=np.bool_)
        for limb in anatomy.limbs:
            if limb.name == "head" and limb.blend == 0 and not sprite.pixel:
                rows = np.arange(sprite.height)[:, None]
                inner = ndimage.binary_erosion(limb.mask, iterations=max(1, round(0.01 * sprite.height)))
                keep |= limb.mask & (rows >= limb.pivot[1] - 0.05 * sprite.height)
                keep &= ndimage.binary_dilation(
                    inner, np.ones((3, 1), bool), iterations=round(0.02 * sprite.height) + 1
                )
        return self._expand(keep)

    def _leg_points(self, leg: Leg) -> tuple[I, F, F]:
        """Samples of a leg, prolonged upwards under the trunk to hide the hip."""
        source = np.flatnonzero(self._occupied & self._expand(leg.mask))
        x, y = self._coords(source)
        rows = max(self.factor, round(0.05 * self.height * self.factor))
        columns, first = np.unique(source % self.shape[1], return_index=True)
        top = source[first] // self.shape[1]
        # Shoes stick out of the leg: their columns do not reach the hip.
        hip = top <= top.min() + max(1, round(0.02 * self.height)) * self.factor
        columns, first, top = columns[hip], first[hip], top[hip]
        depth = min(self.factor // 2 + (0 if self.sprite.pixel else 2), self.shape[0] - 1)
        copied = np.minimum(top + depth, self.shape[0] - 1) * self.shape[1] + columns
        copied = np.where(self._occupied.ravel()[copied], copied, source[first])
        up = np.arange(1, rows + 1)[:, None] / self.factor
        cap_x, cap_y = np.broadcast_to(x[first], (rows, columns.size)), y[first] - up
        return (
            np.concatenate([np.tile(copied, rows), source]),
            np.concatenate([cap_x.ravel(), x]),
            np.concatenate([cap_y.ravel(), y]),
        )

    def _seam(self, limb: Limb, apart: B) -> B:
        """Trunk samples uncovered when `limb` moves away; they get a contour of their own."""
        if not self.sprite.pixel or limb.name == "head" or self._ink < 0:
            return np.zeros(self.body.shape, dtype=np.bool_)
        near = ndimage.binary_dilation(limb.mask) & self.sprite.mask & ~apart
        return np.asarray(self._expand(near).ravel()[self.body], dtype=np.bool_)

    def _with_joint(self, limb: Limb, occupied: B, legs: B) -> I:
        mask = occupied & self._expand(limb.mask)
        if limb.joint > 0 and not self._behind(limb):
            ys, xs = np.mgrid[0 : self.shape[0], 0 : self.shape[1]]
            dx = (xs + 0.5) / self.factor - limb.pivot[0]
            dy = (ys + 0.5) / self.factor - limb.pivot[1]
            mask |= occupied & (np.hypot(dx, dy) < limb.joint) & ~self._expand(legs)
        return np.flatnonzero(mask)

    def _behind(self, limb: Limb) -> bool:
        """Illustrated arms come out from behind the trunk; items must stay in front of it."""
        return not self.sprite.pixel and limb.joint > 0 and limb.angle > -20

    def _shoulder(self, limb: Limb, pose: Pose) -> list[Points]:
        """Rounds off the cut end of an arm drawn behind the trunk: contour first, then sleeve colour."""
        size = int(np.ceil((limb.joint + 1) * self.factor))
        ys, xs = np.mgrid[-size : size + 1, -size : size + 1] / self.factor
        depth = ndimage.distance_transform_edt(limb.mask & without_outline(self.sprite))
        rows, columns = np.indices(depth.shape)
        away = np.hypot(columns - limb.pivot[0], rows - limb.pivot[1])
        y, x = np.unravel_index(int((np.minimum(depth, 3) - 0.1 * away).argmax()), depth.shape)
        jx, jy = self._joint(limb, pose)
        discs = [(limb.joint - self._ink_width, self._sample(int(y), int(x)))]
        if self._ink >= 0:
            discs.insert(0, (limb.joint, self._ink))
        layers = []
        for radius, source in discs:
            inside = np.hypot(xs, ys) <= radius
            layers.append(Points(np.full(int(inside.sum()), source), xs[inside] + jx, ys[inside] + jy))
        return layers

    def _ramp_at(self, y: F) -> F:
        """How much a height follows the bending trunk: 0 at the hips, 1 from the neck up."""
        a = self.anatomy
        ramp = np.clip((a.hip_y - y) / max(1.0, a.hip_y - a.neck_y), 0.0, 1.0)
        return np.asarray(ramp**1.5 if a.kind == "blob" else ramp, dtype=np.float64)

    def _expand(self, mask: B) -> B:
        near = mask[tuple(self._nearest)]
        return np.asarray(near.repeat(self.factor, 0).repeat(self.factor, 1), dtype=np.bool_)

    def _coords(self, source: I) -> tuple[F, F]:
        ys, xs = np.divmod(source, self.shape[1])
        return (xs + 0.5) / self.factor, (ys + 0.5) / self.factor

    def _snap(self, value: float) -> float:
        """Rigid parts of pixel art move by whole pixels, otherwise faces would shimmer."""
        return float(round(value)) if self.sprite.pixel else value

    def deform(self, pose: Pose) -> list[Points]:
        if pose.spin is not None:
            layers = self._turntable(pose.spin)
        else:
            feet = pose.feet or tuple(Foot() for _ in self.legs)
            layers = [
                self._leg(leg, points, foot, pose)
                for leg, points, foot in zip(self.anatomy.legs, self.legs, feet, strict=False)
            ]
            for limb, source in self.rigid:
                if self._behind(limb):
                    layers += [*self._shoulder(limb, pose), self._part(limb, source, pose)]
            layers.append(self._trunk(pose))
            layers += [
                self._part(limb, source, pose) for limb, source in self.rigid if not self._behind(limb)
            ]
        return self._place(layers, pose)

    # --- Parts ---------------------------------------------------------------------------------------

    def _trunk(self, pose: Pose) -> Points:
        x, y = self._coords(self.body)
        for limb, weight in self.soft:
            if limb.name.startswith("wing"):
                x, y = self._flap(limb, weight, x, y, pose)
                continue
            angle = self._turn_of(limb, pose)
            if limb.name == "head" and self.sprite.pixel and abs(angle) < 8:
                y = y + weight * self._snap(
                    np.sin(np.radians(angle)) * self.anatomy.forward * 0.3 * self.height
                )
            else:
                x, y = _rotate(x, y, limb.pivot, weight * angle)
        x, y = self._follow_trunk(x, y, self._ramp, pose)
        source = self.body
        for limb, _ in self.rigid:
            wing = limb.name.startswith("wing")
            if pose.wing < 0.6 if wing else abs(self._turn_of(limb, pose)) > 25:
                source = np.where(self._seams[limb.name], self._ink, source)
        return Points(source, x, y)

    def _turn_of(self, limb: Limb, pose: Pose) -> float:
        if limb.name == "head":
            return pose.head * self.anatomy.forward
        # A limb hanging on the right goes up counter-clockwise, on the left clockwise.
        side = 1 if np.nonzero(limb.mask)[1].mean() > limb.pivot[0] else -1
        return -side * {"front": pose.front, "back": pose.back, "tail": pose.tail}[limb.name]

    def _follow_trunk(self, x: F, y: F, ramp: F, pose: Pose) -> tuple[F, F]:
        a, h = self.anatomy, self.height
        if pose.bend:
            x, y = _rotate(x, y, (a.centre_x, a.hip_y), ramp * pose.bend * a.forward)
        y = y + ramp * self._snap(pose.chest * h) + self._snap(pose.hip_y * h)
        return x + self._snap(pose.hip_x * h) * a.forward, y

    def _joint(self, limb: Limb, pose: Pose) -> tuple[float, float]:
        px, py = (np.array([v]) for v in limb.pivot)
        x, y = self._follow_trunk(px, py, self._ramp_at(py), pose)
        return float(x[0]), float(y[0])

    def _part(self, limb: Limb, source: I, pose: Pose) -> Points:
        """Head or arm: its joint follows the trunk, the part itself is never bent."""
        x, y = self._coords(source)
        jx, jy = self._joint(limb, pose)
        shift_x, shift_y = jx - limb.pivot[0], jy - limb.pivot[1]
        if limb.name.startswith("wing"):
            x, y = self._flap(limb, np.ones(x.shape), x, y, pose)
            return Points(source, x + self._snap(shift_x), y + self._snap(shift_y))
        ramp = float(self._ramp_at(np.array([limb.pivot[1]]))[0])
        angle = self._turn_of(limb, pose) + ramp * pose.bend * self.anatomy.forward
        if limb.name == "head":
            if self.sprite.pixel and abs(angle) < 22:
                # Too small a turn to be drawn cleanly at this scale: slide the head instead.
                shift_x += float(np.sin(np.radians(angle))) * 0.4 * limb.pivot[1]
                angle = 0.0
        else:
            shift_y += pose.arm_y * self.height
            if self.sprite.pixel and abs(angle) < 5:
                angle = 0.0
        x, y = _rotate(x, y, limb.pivot, angle)
        return Points(source, x + self._snap(shift_x), y + self._snap(shift_y))

    def _flap(self, limb: Limb, weight: F, x: F, y: F, pose: Pose) -> tuple[F, F]:
        px, py = limb.pivot
        if not self.anatomy.front_view:
            # Side view: the wing seen edge-on turns around the back, down to the other side of the body.
            scale = 0.18 + 0.82 * (pose.wing if pose.wing > 0 else 0.9 * pose.wing)
            lift = np.maximum(0.0, py - y)
            return x - weight * (1 - scale) * 0.12 * lift, y + weight * lift * (1 - scale)
        side = 1 if limb.name == "wing_front" else -1
        distance = np.maximum(0.0, (x - px) * side)
        tip = distance / max(1.0, float((distance * weight).max(initial=0)))
        angle = np.radians(52.0 * (pose.wing * (1 - tip) + pose.wing_lag * tip))
        fx = px + side * distance * np.cos(angle)
        fy = y - distance * np.sin(angle)
        return x + weight * (fx - x), y + weight * (fy - y)

    def _leg(self, leg: Leg, points: tuple[I, F, F], foot: Foot, pose: Pose) -> Points:
        a, h, forward = self.anatomy, self.height, self.anatomy.forward
        source, x, y = points
        length = leg.length
        gather = self._snap(pose.gather * (a.centre_x - leg.hip[0]))
        x = x + gather
        hip_dx, hip_dy = self._snap(pose.hip_x * h) * forward, self._snap(pose.hip_y * h)
        foot_dx, foot_dy = self._snap(foot.x * length) * forward, self._snap(foot.y * length)
        s = np.clip((y - leg.hip[1]) / length, 0.0, 1.0)
        if a.front_view or length < 0.09 * h or length < 3:
            return Points(source, x + hip_dx + s * (foot_dx - hip_dx), y + hip_dy + s * (foot_dy - hip_dy))
        # Two-bone inverse kinematics: the foot goes where the motion wants, the knee follows.
        half = length / 2
        hip_x = leg.hip[0] + gather
        dx = leg.ankle[0] + gather + foot_dx - hip_x - hip_dx
        dy = max(0.15 * length, length + foot_dy - hip_dy)
        reach = float(np.hypot(dx, dy))
        stretch = max(1.0, reach / length)
        folded = float(np.arccos(np.clip(reach / (length * stretch), 0.0, 1.0)))
        aim = float(np.arctan2(-dx, dy))
        upper = np.degrees(aim - folded * forward * leg.knee)
        lower = np.degrees(aim + folded * forward * leg.knee)
        ox, oy = x - hip_x, y - leg.hip[1]
        cu, su = np.cos(np.radians(upper)), np.sin(np.radians(upper))
        cl, sl = np.cos(np.radians(lower)), np.sin(np.radians(lower))
        thigh_x, thigh_y = ox * cu - oy * stretch * su, ox * su + oy * stretch * cu
        knee_x, knee_y = -half * stretch * su, half * stretch * cu
        along = (oy - half) * stretch
        shin_x, shin_y = knee_x + ox * cl - along * sl, knee_y + ox * sl + along * cl
        bent = _smooth((s - 0.38) / 0.24)
        lx = hip_x + hip_dx + thigh_x * (1 - bent) + shin_x * bent
        ly = leg.hip[1] + hip_dy + thigh_y * (1 - bent) + shin_y * bent
        # The foot keeps its shape and its own pitch.
        pitch = foot.pitch if not self.sprite.pixel or abs(foot.pitch) >= 12 else 0.0
        fx, fy = _rotate(x, y, (leg.ankle[0] + gather, leg.ankle[1]), pitch * forward)
        sole = _smooth((y - leg.ankle[1]) / max(1.0, 0.12 * length) + 0.5)
        lx = lx * (1 - sole) + (fx + foot_dx) * sole
        ly = ly * (1 - sole) + (fy + foot_dy) * sole
        return Points(source, lx, ly, leg.shaded)

    def _turntable(self, degrees: float) -> list[Points]:
        """Fake 3D: the sprite is inflated into a thin volume, then turned around its vertical axis."""
        everything = np.flatnonzero(self._occupied)
        x, y = self._coords(everything)
        depth = ndimage.distance_transform_edt(np.pad(self.sprite.mask, 1))[1:-1, 1:-1]
        radius = max(1.0, 0.11 * min(self.sprite.mask.shape))
        rim = 0.6 * radius
        level = np.clip(depth / radius, 0.0, 1.0)
        thick = rim + (radius - rim) * np.sqrt(1 - (1 - level) ** 2)
        if self.sprite.pixel:
            thick = np.maximum(1.0, np.round(thick))
        cells = tuple(np.minimum(v.astype(np.int64), n - 1) for v, n in zip((y, x), thick.shape, strict=True))
        t = thick[tuple(self._nearest)][cells]
        a = np.radians(degrees)
        c, s = float(np.cos(a)), float(np.sin(a))
        c = max(c, 0.16) if c > -1e-9 else min(c, -0.16)  # never thinner than a slice
        cx = self.anatomy.centre_x if self.anatomy.legs else self.sprite.width / 2
        dx = x - cx
        inner = ndimage.binary_erosion(self._occupied, np.ones((3, 3), bool), iterations=2)
        wall = ~inner.ravel()[everything]
        steps = max(2, int(np.ceil(2 * rim * self.factor * 0.7)))
        # The sides take the colour found just inside the contour, not the contour itself.
        plain = without_outline(self.sprite)
        deep = plain if self.sprite.pixel else ndimage.binary_erosion(plain, iterations=round(radius / 6) + 1)
        filled = ndimage.distance_transform_edt(
            ~(deep if deep.any() else plain), return_distances=False, return_indices=True
        )
        middle = self.factor // 2
        inside = (filled[0] * self.factor + middle) * self.shape[1] + filled[1] * self.factor + middle
        side = inside[tuple(self._nearest)][cells][wall]
        facing = 1.0 if c >= 0 else -1.0
        z = np.linspace(-facing, facing, steps)[:, None] * rim * s
        layers = [
            Points(everything, cx + dx * c - facing * t * s, y, True),
            # One copy of the contour per depth step, back to front: the last one written wins.
            Points(np.tile(side, steps), (cx + dx[wall] * c + z).ravel(), np.tile(y[wall], steps), True),
        ]
        # Only the face turned to the viewer is drawn, far columns first so that relief overlaps correctly.
        order = np.argsort(facing * t * c - dx * s, kind="stable")
        layers.append(Points(everything[order], (cx + dx * c + facing * t * s)[order], y[order]))
        return layers

    # --- Whole sprite --------------------------------------------------------------------------------

    def _place(self, layers: list[Points], pose: Pose) -> list[Points]:
        h, forward = self.height, self.anatomy.forward
        cx = self.anatomy.centre_x
        cy = h / 2 if pose.around_centre else h
        shift_x, shift_y = self._snap(pose.x * h) * forward, self._snap(pose.y * h)
        # On pixel art a tiny squash would only make details such as eyes flicker.
        flat = self.sprite.pixel and abs(pose.squash) < max(0.045, 1.5 / h)
        squash = 0.0 if flat else pose.squash
        turn = 0.0 if self.sprite.pixel and abs(pose.turn) < 4 else pose.turn
        wide = 1 + squash if squash >= 0 else 1 / (1 - squash)
        tall = 1 / wide
        placed = []
        for layer in layers:
            x, y = layer.x, layer.y
            if squash or pose.bulge:
                level = np.clip(y / h, 0.0, 1.0)
                x = cx + (x - cx) * wide * (1 + pose.bulge * (level - 0.4))
                y = cy + (y - cy) * tall
            if turn:
                x, y = _rotate(x, y, (cx, cy), turn * forward)
            placed.append(Points(layer.source, x + shift_x, y + shift_y, layer.dark))
        if pose.grounded:
            # Pixel centres are half a sample above the ground line.
            low = max(float(p.y.max(initial=-np.inf)) for p in placed) + 0.5 / self.factor
            lift = self._snap(h + shift_y - low)
            placed = [Points(p.source, p.x, p.y + lift, p.dark) for p in placed]
        return placed
