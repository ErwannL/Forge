"""The animations. Each one maps a time to a pose, following the classic principles: anticipation, squash and
stretch, overlapping action (head, arms and tail lag behind the hips), easing, and feet that stick to the
ground while they carry weight."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from .anatomy import Anatomy
from .pose import Effect, Foot, Pose

TAU = 2 * math.pi


@dataclass(frozen=True)
class Actor:
    """What a motion needs to know about the sprite."""

    anatomy: Anatomy
    #: User amplitude, 1 = 100 %.
    amount: float
    #: Smallest visible move: one pixel for pixel art, 0 otherwise.
    pixel: float
    #: Leg length / sprite height.
    leg: float

    @property
    def legged(self) -> bool:
        return bool(self.anatomy.legs)

    @property
    def soft(self) -> bool:
        return self.anatomy.kind == "blob"

    def aim(self, name: str, direction: float) -> float:
        """Turn that points an arm to a direction (0 forward, 90 down, -90 up), within what a joint allows."""
        for limb in self.anatomy.limbs:
            if limb.name == name:
                return min(105.0, max(-105.0, limb.angle - direction))
        return 0.0

    @property
    def front(self) -> bool:
        return self.anatomy.front_view

    def visible(self, value: float) -> float:
        """At least one pixel, so that subtle moves survive on tiny sprites."""
        return max(value * self.amount, self.pixel)

    def feet(self, place: Callable[[float], Foot]) -> tuple[Foot, ...]:
        return tuple(place(leg.phase) for leg in self.anatomy.legs)


Motion = Callable[[Actor, float], Pose]


def _ease(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def _track(t: float, *keys: tuple[float, float]) -> float:
    """Eased interpolation between (time, value) keys."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:], strict=False):
        if t <= t1:
            return v0 + (v1 - v0) * _ease((t - t0) / (t1 - t0))
    return keys[-1][1]


def _window(t: float, start: float, end: float) -> float | None:
    """Progress of an effect living between two times, None outside."""
    return (t - start) / (end - start) if start <= t < end else None


def _add(pose: Pose, name: str, progress: float | None) -> None:
    if progress is not None:
        pose.effects.append(Effect(name, progress))


def _dangle(actor: Actor, t: float, size: float) -> tuple[Foot, ...]:
    """Feet hanging in the air, slightly behind and out of step."""
    return actor.feet(
        lambda phase: Foot(
            -0.12 * size * (0 if actor.front else 1) + 0.06 * size * math.sin(TAU * (t + phase)),
            -0.12 * size - 0.08 * size * math.sin(TAU * (t + phase * 0.5)),
            18 * size,
        )
    )


# --- Loops -------------------------------------------------------------------------------------------


def idle(actor: Actor, t: float) -> Pose:
    a = actor.amount
    breath = 0.5 - 0.5 * math.cos(TAU * t)
    late = 0.5 - 0.5 * math.cos(TAU * (t - 0.12))
    if actor.soft:
        return Pose(squash=0.09 * a * math.sin(TAU * t), bulge=0.10 * a * math.sin(TAU * (t - 0.12)))
    if actor.legged:
        return Pose(
            chest=actor.visible(0.022) * breath,
            arm_y=actor.visible(0.022) * (round(late) - round(breath) if actor.pixel else late - breath),
            front=5 * a * (late - 0.5),
            back=5 * a * (late - 0.5),
            tail=9 * a * math.sin(TAU * (t - 0.15)),
            head=2.0 * a * math.sin(TAU * (t - 0.1)),
        )
    if actor.anatomy.kind == "winged":
        return _flight(actor, t, 0.6)
    return Pose(y=-actor.visible(0.03) * breath, squash=0.025 * a * math.sin(TAU * t))


def _flight(actor: Actor, t: float, strength: float) -> Pose:
    a = actor.amount
    beat = math.cos(TAU * t)
    # Up-stroke folds late, down-stroke is powerful: the tips trail the shoulders.
    return Pose(
        y=actor.visible(0.06 * strength) * math.sin(TAU * t + 0.4),
        wing=min(1.3, strength * a) * (beat if actor.front else 0.5 + 0.5 * beat if strength < 1 else beat),
        wing_lag=1.25 * min(1.3, strength * a) * math.cos(TAU * (t - 0.14)),
        squash=0.03 * strength * a * math.sin(TAU * t),
    )


def _hop(actor: Actor, t: float, height: float, lean: float) -> Pose:
    """Travelling hop for things without legs: squash, launch, float, land."""
    a = actor.amount
    soft = 1.0 if actor.soft else 0.45
    up = math.sin(math.pi * (t - 0.22) / 0.56) if 0.22 < t < 0.78 else 0.0
    squash = _track(
        t, (0, 0.10), (0.14, 0.24), (0.28, -0.22), (0.5, 0.0), (0.7, -0.14), (0.84, 0.26), (1, 0.10)
    )
    pose = Pose(
        y=-height * a * up,
        squash=squash * soft * a,
        bulge=0.5 * max(0.0, squash) * soft * a,
        bend=(lean * a * _track(t, (0, 0), (0.14, -0.6), (0.32, 1), (0.6, 0.2), (0.85, -0.4), (1, 0)))
        if actor.soft
        else 0.0,
        turn=0.0
        if actor.soft
        else lean * a * _track(t, (0, 0), (0.14, -0.5), (0.4, 0.8), (0.85, 0.2), (1, 0)),
    )
    _add(pose, "land", _window(t, 0.78, 1.0))
    return pose


def _step(phase: float, stance: float, stride: float, lift: float, kick: float) -> Foot:
    """Gait of one foot: slides back at constant speed on the ground, then swings forward in the air."""
    p = phase % 1.0
    if p < stance:
        u = p / stance
        return Foot(stride * (1 - 2 * u), 0.0, _track(u, (0, -16), (0.2, 0), (0.7, 0), (1, 26)))
    u = (p - stance) / (1 - stance)
    x = stride * (2 * _ease(u) - 1)
    high = math.sin(math.pi * u**0.85)
    return Foot(
        x - kick * math.sin(math.pi * u) * (1 - u), -lift * high, _track(u, (0, 30), (0.5, 12), (1, -16))
    )


def _gait(actor: Actor, t: float, run: bool) -> Pose:
    a = actor.amount
    animal = actor.anatomy.kind == "quadruped"
    if actor.front and not animal:
        return _front_gait(actor, t, run)
    stance = 0.38 if run else (0.62 if animal else 0.56)
    stride = min(0.9, (0.66 if run else 0.5) * a) * (0.8 if animal else 1.0)
    lift = min(0.7, (0.42 if run else 0.24) * a)
    kick = 0.35 * a if run and not animal else 0.0
    step = math.cos(2 * TAU * t)  # 1 when both feet are on the ground, -1 when they pass each other
    swing = math.sin(TAU * t + math.pi / 2)
    drop = actor.leg * stride * stride * 0.45
    if animal and run:
        return _gallop(actor, t, stance, stride, lift)
    bob = max(0.016 * a, 0.5 * actor.pixel) if not run else 0.035 * a
    pose = Pose(
        feet=actor.feet(lambda phase: _step(t + phase + (0.0 if run else 0.02), stance, stride, lift, kick)),
        hip_y=drop + bob * (step if not run else -math.cos(2 * TAU * (t + 0.12))),
        bend=((13 if run else 4) + 1.5 * step) * a if not animal else 0.0,
        gather=0.0 if animal else 0.75,
        head=(-(7 if run else 2) + 2 * math.cos(2 * TAU * (t - 0.1))) * a,
        front=(-30 if run else -14) * a * swing + (8 * a if run else 0),
        back=(38 if run else 20) * a * swing,
        tail=(20 if run else 8) * a + 9 * a * math.sin(2 * TAU * (t - 0.12)),
        y=-(0.05 * a * max(0.0, math.cos(2 * TAU * (t + 0.12)))) if run else 0.0,
    )
    if animal:
        pose.head = 6 * a * math.sin(2 * TAU * (t - 0.05))
        pose.tail = 12 * a * math.sin(TAU * t)
    if run:
        _add(pose, "dust", (2 * t + 0.1) % 1.0)
    return pose


def _gallop(actor: Actor, t: float, stance: float, stride: float, lift: float) -> Pose:
    a = actor.amount

    def foot(phase: float) -> Foot:
        # Hind legs push together, fore legs answer half a cycle later.
        fore = 0.25 <= phase % 0.5 < 0.5
        return _step(t + (0.45 if fore else 0.0) + 0.12 * (phase >= 0.5), stance, stride * 1.25, lift, 0.0)

    pose = Pose(
        feet=actor.feet(foot),
        y=-0.07 * a * max(0.0, math.sin(TAU * (t - 0.2))),
        hip_y=actor.leg * 0.12 * a,
        turn=6 * a * math.sin(TAU * (t + 0.05)),
        squash=-0.05 * a * math.sin(TAU * (t - 0.2)),
        head=-9 * a * math.sin(TAU * (t - 0.05)),
        tail=22 * a * math.sin(TAU * (t - 0.15)) + 12 * a,
    )
    _add(pose, "dust", (t + 0.05) % 1.0)
    return pose


def _front_gait(actor: Actor, t: float, run: bool) -> Pose:
    """Seen from the front, a stride shows as alternating knee lifts, hip sway and arm swing."""
    a = actor.amount
    lift = min(0.6, (0.42 if run else 0.26) * a)

    def foot(phase: float) -> Foot:
        up = max(0.0, math.sin(TAU * (t + phase)))
        return Foot(0.0, -max(lift * up, actor.pixel / max(actor.leg, 0.05) * round(up)))

    side = math.sin(TAU * t)
    swing = math.sin(TAU * (t - 0.06))
    bounce = abs(side)
    pose = Pose(
        feet=actor.feet(foot),
        hip_y=actor.visible(0.03 if run else 0.018) * (0.5 - bounce),
        y=-0.05 * a * bounce if run else 0.0,
        hip_x=-actor.visible(0.018) * side,
        bend=2.5 * a * side,
        head=-2.5 * a * swing,
        front=(26 if run else 13) * a * max(-0.35, swing),
        back=(26 if run else 13) * a * max(-0.35, -swing),
    )
    if run:
        _add(pose, "dust", (2 * t) % 1.0)
    return pose


def walk(actor: Actor, t: float) -> Pose:
    if actor.legged:
        return _gait(actor, t, run=False)
    if actor.anatomy.kind == "winged":
        return _flight(actor, t, 1.0)
    return _hop(actor, t, 0.14, 10)


def run(actor: Actor, t: float) -> Pose:
    if actor.legged:
        return _gait(actor, t, run=True)
    if actor.anatomy.kind == "winged":
        pose = _flight(actor, t, 1.2)
        pose.turn = 10 * actor.amount
        return pose
    return _hop(actor, t, 0.32, 18)


def hover(actor: Actor, t: float) -> Pose:
    a = actor.amount
    if actor.anatomy.kind == "winged":
        pose = _flight(actor, t, 1.0)
        pose.y = -0.12 * a + 0.05 * a * math.sin(TAU * t + 0.4)
        return pose
    wave, late = math.sin(TAU * t), math.sin(TAU * (t - 0.15))
    pose = Pose(y=-0.10 * a - actor.visible(0.045) * wave, turn=2.5 * a * late, around_centre=True)
    if actor.legged:
        pose.feet = _dangle(actor, t, a)
        pose.front = pose.back = 14 * a + 8 * a * late
        pose.tail = 12 * a * late
        pose.head = -3 * a * late
    elif actor.soft:
        pose.squash = 0.07 * a * math.cos(TAU * t)
    return pose


def spin(actor: Actor, t: float) -> Pose:
    return Pose(spin=360 * t, y=-actor.visible(0.02) * (0.5 - 0.5 * math.cos(2 * TAU * t)))


def celebrate(actor: Actor, t: float) -> Pose:
    a = actor.amount
    if not actor.legged:
        pose = _hop(actor, t, 0.34, 0)
        pose.turn = 14 * a * math.sin(TAU * t)
        pose.wing = pose.wing_lag = math.cos(2 * TAU * t)
        _add(pose, "sparkles", t)
        return pose
    up = math.sin(math.pi * (t - 0.24) / 0.5) if 0.24 < t < 0.74 else 0.0
    crouch = _track(t, (0, 0.12), (0.14, 0.30), (0.26, 0), (0.7, 0), (0.84, 0.30), (1, 0.12))
    raised = _track(t, (0, 0.55), (0.14, 0.15), (0.34, 1), (0.66, 1), (0.86, 0.35), (1, 0.55))
    pose = Pose(
        y=-0.20 * a * up,
        hip_y=actor.leg * crouch * a,
        squash=_track(t, (0, 0), (0.14, 0.05), (0.3, -0.07), (0.5, 0), (0.84, 0.07), (1, 0)) * a,
        front=actor.aim("front", -78) * raised * min(1.2, a),
        back=actor.aim("back", -78) * raised * min(1.2, a),
        tail=25 * a * math.sin(2 * TAU * t),
        head=6 * a * math.sin(TAU * t),
        bend=-3 * a * raised if not actor.front else 0.0,
        feet=actor.feet(lambda phase: Foot((phase - 0.25) * 0.5 * up * a, -0.30 * up * a, 20 * up)),
    )
    _add(pose, "land", _window(t, 0.76, 1.0))
    _add(pose, "sparkles", t)
    return pose


# --- One-shots ---------------------------------------------------------------------------------------


def jump(actor: Actor, t: float) -> Pose:
    a = actor.amount
    u = min(1.0, max(0.0, (t - 0.24) / 0.5))
    air = 4 * u * (1 - u)
    height = 0.55 * a * air
    squash = _track(
        t, (0, 0), (0.17, 0.16), (0.28, -0.16), (0.5, 0), (0.7, -0.10), (0.8, 0.18), (0.92, -0.03), (1, 0)
    )
    if not actor.legged:
        soft = 1.5 if actor.soft else 0.7
        pose = Pose(y=-height, squash=squash * soft * a, bulge=0.6 * max(0.0, squash) * soft * a)
        pose.wing = _track(t, (0, 0), (0.17, 1), (0.32, -1), (0.5, 0.6), (0.7, 1), (0.85, -0.5), (1, 0))
        pose.wing_lag = pose.wing
    else:
        crouch = _track(t, (0, 0), (0.17, 0.42), (0.27, -0.04), (0.7, 0), (0.80, 0.42), (1, 0)) * min(1.4, a)
        tuck = _track(t, (0.24, 0), (0.46, 1), (0.6, 0.6), (0.74, 0))

        def reach(arm: str) -> float:
            """Arms swing back with the crouch, then throw the body up."""
            throw = _track(t, (0.2, 0), (0.34, 1), (0.6, 0.75), (0.8, 0))
            back = _track(t, (0, 0), (0.17, -25), (0.28, 0), (0.7, 0), (0.82, -10), (1, 0))
            return (actor.aim(arm, -48) * throw + back) * min(1.3, a)

        pose = Pose(
            y=-height,
            hip_y=actor.leg * crouch,
            squash=squash * 0.45 * a,
            bend=_track(t, (0, 0), (0.17, 16), (0.3, -4), (0.5, 5), (0.8, 16), (1, 0))
            * a
            * (not actor.front),
            head=_track(t, (0, 0), (0.17, -5), (0.32, 6), (0.55, -4), (0.82, 8), (1, 0)) * a,
            front=reach("front"),
            back=reach("back"),
            tail=_track(t, (0, 0), (0.2, 10), (0.34, -30), (0.62, 35), (0.85, -10), (1, 0)) * a,
            feet=actor.feet(
                lambda phase: Foot(
                    tuck * (0.0 if actor.front else 0.42 * (0.35 - phase)) * a,
                    -tuck * (0.45 if phase < 0.5 else 0.28) * a,
                    _track(t, (0.2, 0), (0.3, 35), (0.6, 10), (0.74, 0)),
                )
            ),
        )
    _add(pose, "dust", _window(t, 0.22, 0.48))
    _add(pose, "land", _window(t, 0.74, 1.01))
    return pose


def attack(actor: Actor, t: float) -> Pose:
    a = actor.amount
    # -1 fully wound up, +1 fully extended; the strike is held so that it reads even with few frames.
    drive = _track(t, (0, 0), (0.28, -1), (0.43, -1), (0.5, 1), (0.68, 0.9), (1, 0))
    follow = _track(t, (0, 0), (0.3, -1), (0.44, -1), (0.53, 1.0), (0.7, 1.12), (1, 0))
    hit = max(0.0, drive)
    pose = Pose(hold=1.6 if 0.45 <= t <= 0.6 else 1.0)
    if actor.legged:
        animal = actor.anatomy.kind == "quadruped"
        pose.x = 0.14 * a * drive if drive > 0 else 0.05 * a * drive
        pose.hip_y = actor.leg * 0.20 * abs(drive) * a
        pose.bend = (0 if animal else 4 if actor.front else 13) * drive * a
        pose.head = -4 * follow * a if not animal else -16 * follow * a
        # The weapon arcs from above the head down to the target, wherever it was held at first.
        high, low = actor.aim("front", -95), actor.aim("front", 2)
        pose.front = (high * -follow if follow < 0 else low * follow) * min(1.25, 0.4 + 0.6 * a)
        pose.back = 14 * drive * a
        pose.tail = 26 * hit * a
        spread = 0.0 if actor.front else 0.34 * a
        pose.feet = actor.feet(
            lambda phase: Foot(
                spread * abs(drive) * (0.9 if phase >= 0.5 else -0.8) * (1 if drive > 0 else 0.6)
            )
        )
        if animal:
            pose.turn = -7 * a * drive
    elif actor.soft or actor.anatomy.kind == "winged":
        pose.x = 0.34 * a * hit - 0.08 * a * max(0.0, -drive)
        pose.y = -0.10 * a * hit * (1 - hit) * 4
        pose.squash = 0.20 * a * max(0.0, -drive) - 0.14 * a * hit
        pose.bend = 18 * a * drive
        pose.wing = pose.wing_lag = -drive
        pose.turn = 0.0 if actor.soft else 12 * a * drive
    else:
        pose.x = 0.16 * a * drive
        pose.y = -0.06 * a * abs(drive)
        pose.turn = 58 * a * follow if follow > 0 else 38 * a * follow
        pose.around_centre = True
    _add(pose, "slash", _window(t, 0.46, 0.82))
    if actor.legged or actor.soft:
        _add(pose, "dust", _window(t, 0.46, 0.82))
    return pose


def cast(actor: Actor, t: float) -> Pose:
    a = actor.amount
    gather = _track(t, (0, 0), (0.4, 1), (0.55, 1), (0.64, 0))
    push = _track(t, (0.54, 0), (0.64, 1), (0.8, 0.85), (1, 0))
    tremble = 0.5 * actor.pixel * math.sin(40 * t) * gather
    pose = Pose(x=tremble - 0.03 * a * gather + 0.05 * a * push, hold=1.5 if 0.6 <= t <= 0.72 else 1.0)
    if actor.legged:
        pose.hip_y = actor.leg * 0.14 * a * max(gather, push)
        pose.bend = (-9 * gather + 10 * push) * a * (not actor.front)
        pose.chest = 0.02 * a * (push - gather)
        pose.head = (5 * gather - 5 * push) * a
        pose.front = (actor.aim("front", -70) * gather + actor.aim("front", 0) * push) * min(1.2, a)
        pose.back = (actor.aim("back", -70) * gather + actor.aim("back", 0) * push) * min(1.2, a)
        pose.tail = (12 * gather + 26 * push) * a
        pose.feet = actor.feet(lambda phase: Foot((phase - 0.25) * 0.5 * push * a * (not actor.front)))
    else:
        pose.squash = (0.12 * gather - 0.14 * push) * a
        pose.wing = pose.wing_lag = gather - push
        pose.turn = (-8 * gather + 8 * push) * a
    _add(pose, "glow", _window(t, 0.08, 1.0))
    return pose


def hurt(actor: Actor, t: float) -> Pose:
    a = actor.amount
    recoil = _track(t, (0, 0.55), (0.14, 1), (0.4, 0.75), (1, 0))
    shake = math.sin(TAU * 3 * t) * math.exp(-4 * t)
    pose = Pose(
        x=-0.10 * a * recoil + 0.035 * a * shake,
        flash=1.0 if t < 0.12 else (0.45 if 0.24 <= t < 0.4 else 0.0),
        hold=1.3 if t < 0.12 else 1.0,
        squash=0.10 * a * recoil if not actor.legged else 0.03 * a * recoil,
    )
    if actor.legged:
        pose.bend = -15 * a * recoil * (0.3 if actor.front else 1)
        pose.head = -12 * a * _track(t, (0, 0.2), (0.22, 1), (0.5, 0.6), (1, 0))
        pose.front, pose.back = 38 * a * recoil, 38 * a * recoil
        pose.tail = -25 * a * recoil
        pose.hip_y = actor.leg * 0.16 * a * recoil
        pose.feet = actor.feet(
            lambda phase: Foot((0.28 if phase >= 0.5 else -0.18) * recoil * a * (not actor.front))
        )
    elif actor.soft:
        pose.bend = -16 * a * recoil
        pose.bulge = 0.12 * a * recoil
    else:
        pose.turn, pose.around_centre = -14 * a * recoil + 6 * a * shake, True
        pose.wing = pose.wing_lag = recoil
    return pose


def death(actor: Actor, t: float) -> Pose:
    a = min(1.2, actor.amount)
    pose = Pose(flash=1.0 if t < 0.08 else 0.0, hold=2.5 if t >= 1 else 1.0)
    if actor.soft:
        melt = _track(t, (0, 0), (0.15, -0.12), (0.45, 0.8), (0.6, 0.6), (1, 1.3))
        pose.squash = melt
        pose.bulge = 0.35 * max(0.0, melt)
        pose.visible = _track(t, (0.62, 1), (1, 0.12))
        return pose
    if not actor.legged:
        pose.turn, pose.around_centre = 100 * _track(t, (0, 0), (0.12, -0.08), (0.7, 1), (1, 1)), True
        pose.y = 0.04 * a * math.sin(TAU * 2 * t) * (1 - t)
        pose.wing = pose.wing_lag = _track(t, (0, 0), (0.2, 1), (0.8, 0.6))
        pose.grounded = t > 0.6
        pose.visible = _track(t, (0.6, 1), (1, 0.0))
        return pose
    if actor.anatomy.kind == "quadruped":
        # The legs give way, the head drops last.
        sink = _track(t, (0.1, 0), (0.45, 1), (0.55, 0.9), (0.65, 1))
        pose.hip_y = actor.leg * 0.78 * sink
        pose.turn = _track(t, (0, 0), (0.15, -8), (0.4, 4), (0.65, 0)) * a
        pose.head = _track(t, (0, 0), (0.15, -18), (0.75, 24), (0.88, 20), (1, 24))
        pose.tail = _track(t, (0, 0), (0.2, 25), (0.8, -35))
        pose.feet = actor.feet(lambda phase: Foot(0.45 * sink * (1 if phase % 0.5 else -1)))
        pose.squash = 0.10 * sink
        _add(pose, "land", _window(t, 0.4, 0.85))
        return pose
    # Backward fall with a small bounce on the ground.
    fall = _track(t, (0.12, 0.0), (0.24, 0.12), (0.58, 1.0), (0.7, 0.93), (0.8, 1.0))
    limp = _track(t, (0.1, 0), (0.5, 1))
    lift = _track(t, (0.58, 0), (0.68, 1), (0.8, 0))
    pose.turn = -90 * fall
    pose.grounded = True
    pose.y = -0.05 * a * lift
    pose.x = -0.05 * a * _track(t, (0, 0), (0.2, 1)) + 0.25 * fall
    pose.hip_y = actor.leg * 0.2 * _track(t, (0, 0), (0.22, 1), (0.6, 0))
    pose.bend = _track(t, (0, 0), (0.18, -14), (0.55, 10), (0.8, 0)) * a * (0.4 if actor.front else 1)
    pose.head = _track(t, (0, 0), (0.16, -14), (0.5, 16), (0.8, 0)) * a
    flail, drop = _track(t, (0, 0), (0.3, 1), (0.8, 0)), _track(t, (0.4, 0), (0.8, 1))
    pose.front = 35 * a * flail + actor.aim("front", 80) * drop
    pose.back = 25 * a * flail + actor.aim("back", 80) * drop
    pose.feet = actor.feet(lambda phase: Foot(0.18 * limp * (1 - fall) * (phase * 2 - 0.5), 0.0, 0.0))
    _add(pose, "land", _window(t, 0.55, 0.95))
    return pose


def appear(actor: Actor, t: float) -> Pose:
    a = actor.amount
    grow = _track(t, (0, 0), (0.55, 1))
    pose = Pose(
        visible=min(1.0, 0.12 + 1.1 * grow),
        flash=_track(t, (0, 0.8), (0.55, 0.5), (0.75, 0)),
        squash=_track(t, (0, -0.35), (0.5, -0.15), (0.68, 0.10), (0.84, -0.03), (1, 0)) * a,
        y=-0.05 * a * (1 - grow),
    )
    _add(pose, "sparkles", _window(t, 0.05, 0.98))
    return pose


def dissolve(actor: Actor, t: float) -> Pose:
    return Pose(
        visible=1.0 - _track(t, (0.08, 0), (1, 1)),
        flash=_track(t, (0, 0), (0.12, 0.5), (0.35, 0)),
        y=-0.02 * actor.amount * t,
    )


@dataclass(frozen=True)
class MotionSpec:
    motion: Motion
    loop: bool


MOTIONS: dict[str, MotionSpec] = {
    "idle": MotionSpec(idle, True),
    "walk": MotionSpec(walk, True),
    "run": MotionSpec(run, True),
    "jump": MotionSpec(jump, False),
    "attack": MotionSpec(attack, False),
    "cast": MotionSpec(cast, False),
    "hurt": MotionSpec(hurt, False),
    "death": MotionSpec(death, False),
    "hover": MotionSpec(hover, True),
    "spin": MotionSpec(spin, True),
    "celebrate": MotionSpec(celebrate, True),
    "appear": MotionSpec(appear, False),
    "dissolve": MotionSpec(dissolve, False),
}

#: Animations of the "pack" option: a complete, tagged sheet for a game character.
PACK = ("idle", "walk", "run", "jump", "attack", "hurt", "death")


def poses(name: str, actor: Actor, frames: int) -> list[Pose]:
    spec = MOTIONS[name]
    span = frames if spec.loop else frames - 1
    return [spec.motion(actor, i / span) for i in range(frames)]
