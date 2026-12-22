"""What a motion describes for one frame. Lengths are fractions of the sprite height unless stated."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Foot:
    """Offset from the rest position, in leg lengths (x forward, y down), and toe pitch in degrees."""

    x: float = 0.0
    y: float = 0.0
    pitch: float = 0.0


@dataclass(frozen=True)
class Effect:
    """`name` is one of slash, dust, land, sparkles, glow, trail; `progress` goes from 0 to 1."""

    name: str
    progress: float


@dataclass
class Pose:
    # Whole sprite. Angles are in degrees, positive when tipping forward; x is positive forward, y down.
    x: float = 0.0
    y: float = 0.0
    turn: float = 0.0
    around_centre: bool = False
    squash: float = 0.0  # > 0 wide and flat, < 0 tall and thin
    bulge: float = 0.0  # extra width at the base (soft bodies)
    spin: float | None = None  # rotation around the vertical axis
    grounded: bool = False  # keeps the lowest point on the ground
    # Rig.
    hip_x: float = 0.0
    hip_y: float = 0.0
    gather: float = 0.0  # side view: brings both legs under the hips, 0..1
    bend: float = 0.0
    chest: float = 0.0
    head: float = 0.0
    arm_y: float = 0.0  # arms sliding along the trunk
    front: float = 0.0  # arm angles, > 0 raises the arm forward (outward in front view)
    back: float = 0.0
    tail: float = 0.0
    wing: float = 0.0  # -1 fully down .. 1 fully up
    wing_lag: float = 0.0  # same, for the wing tips
    feet: tuple[Foot, ...] = ()
    # Look.
    flash: float = 0.0
    visible: float = 1.0
    hold: float = 1.0  # frame duration multiplier
    effects: list[Effect] = field(default_factory=list)
