"""Builds the node hierarchy and its looping animations."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .anatomy import ARM_LEFT, ARM_RIGHT, HEAD, LEG_LEFT, LEG_RIGHT, PART_NAMES, TORSO
from .gltf import Channel, Clip, Node
from .mesh import MeshData
from .terrain import BASE_PART

F = NDArray[np.float64]
I = NDArray[np.int64]  # noqa: E741
Point = tuple[float, float, float]

ANIMATIONS = ("none", "idle", "walk", "spin")
#: Part number of a model that is not split into limbs.
WHOLE = 8
_STEPS = 24


def _axis_rotation(axis: int, degrees: F) -> F:
    out = np.zeros((len(degrees), 4))
    half = np.radians(degrees) / 2
    out[:, axis], out[:, 3] = np.sin(half), np.cos(half)
    return out


def _then(first: F, second: F) -> F:
    """Quaternion product: applies `first`, then `second`."""
    x1, y1, z1, w1 = second.T
    x2, y2, z2, w2 = first.T
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        1,
    )


def _bounds(part: I, number: int) -> tuple[F, F]:
    where = np.argwhere(part == number)
    return where.min(0).astype(np.float64), (where.max(0) + 1).astype(np.float64)


def build_scene(
    meshes: dict[int, MeshData], part: I, animation: str, voxel: float
) -> tuple[Node, list[Clip]]:
    """`meshes` maps part numbers to meshes; `voxel` is the size of a voxel in metres."""
    size = np.array(part.shape, dtype=np.float64)
    ground = float(_bounds(part, BASE_PART)[1][1]) if BASE_PART in meshes else 0.0
    if ground:
        # Props stand above the surface: the ground is where the model begins.
        ground = float(min(np.argwhere((part != BASE_PART) & (part > 0))[:, 1]))
    origin = np.array([size[0] / 2, 0.0, size[2] / 2])
    standing = np.array([origin[0], ground, origin[2]])

    def offset(pivot: F, parent: F) -> Point:
        x, y, z = (float(v) for v in (pivot - parent) * voxel)
        return x, y, z

    def at(pivot: F) -> Point:
        return float(pivot[0]), float(pivot[1]), float(pivot[2])

    figure = Node("figure", offset(standing, origin))
    root = Node("voxel_model", children=[figure])
    if BASE_PART in meshes:
        root.children.append(Node("base", mesh=meshes[BASE_PART], pivot=at(origin)))
    rigged = HEAD in meshes
    if rigged:
        hips = np.array([origin[0], _bounds(part, TORSO)[0][1], origin[2]])
        body = Node("body", offset(hips, standing))
        figure.children.append(body)
        for number, name in PART_NAMES.items():
            if number not in meshes:
                continue
            low, high = _bounds(part, number)
            pivot = (low + high) / 2
            if number == HEAD:
                pivot[1] = low[1]
            elif number == TORSO:
                pivot = hips
            elif number in (ARM_LEFT, ARM_RIGHT):
                shoulder = float(_bounds(part, TORSO)[1][1])
                width = high[0] - low[0]
                pivot[1] = min(high[1], shoulder) - min(1.0, width / 2)
            else:
                pivot[1] = high[1]
            leg = number in (LEG_LEFT, LEG_RIGHT)
            parent, anchor = (figure, standing) if leg else (body, hips)
            parent.children.append(Node(name, offset(pivot, anchor), meshes[number], at(pivot)))
    else:
        figure.mesh, figure.pivot = meshes[WHOLE], at(standing)

    nodes = {
        n.name: n for n in [root, figure, *figure.children, *(c for g in figure.children for c in g.children)]
    }
    if animation == "none":
        return root, []
    if animation == "spin":
        turn = _axis_rotation(1, np.linspace(0, 360, 9))
        return root, [Clip("spin", np.linspace(0, 6, 9), [Channel("voxel_model", "rotation", turn)])]
    height = float(size[1] - ground) * voxel
    clips = [_rig_idle(nodes, voxel), _rig_walk(nodes, voxel)] if rigged else [_idle(), _hop(nodes, height)]
    # Players start the first clip: the requested one.
    return root, sorted(clips, key=lambda clip: clip.name != animation)


def _shift(node: Node, dy: F) -> F:
    still = np.zeros_like(dy)
    return np.asarray(np.stack([still, dy, still], 1) + np.array(node.translation))


def _stretch(amount: F) -> F:
    """Squash and stretch at constant volume."""
    side = 1 / np.sqrt(1 + amount)
    return np.stack([side, 1 + amount, side], 1)


def _idle() -> Clip:
    phase = np.linspace(0, 2 * np.pi, _STEPS + 1)
    return Clip(
        "idle", np.linspace(0, 1.8, _STEPS + 1), [Channel("figure", "scale", _stretch(0.03 * np.sin(phase)))]
    )


def _hop(nodes: dict[str, Node], height: float) -> Clip:
    """Whole-object walk: two small hops, leaning left then right."""
    t = np.linspace(0, 1, _STEPS + 1)
    air = np.abs(np.sin(2 * np.pi * t))
    stretch = 0.10 * (air - 0.55) * (1 - 0.3 * air)
    lean = _then(_axis_rotation(2, 6 * np.sin(2 * np.pi * t)), _axis_rotation(1, 7 * np.sin(2 * np.pi * t)))
    return Clip(
        "walk",
        t * 0.9,
        [
            Channel("figure", "translation", _shift(nodes["figure"], 0.13 * height * air)),
            Channel("figure", "rotation", lean),
            Channel("figure", "scale", _stretch(stretch)),
        ],
    )


def _rig_idle(nodes: dict[str, Node], voxel: float) -> Clip:
    phase = np.linspace(0, 2 * np.pi, _STEPS + 1)
    late = np.sin(phase - 0.6)
    channels = [
        Channel("body", "scale", _stretch(0.018 * np.sin(phase))),
        Channel("head", "rotation", _axis_rotation(0, 2.2 * late)),
    ]
    for name, side in (("arm_left", -1), ("arm_right", 1)):
        if name in nodes:
            channels.append(Channel(name, "rotation", _axis_rotation(2, side * (3.5 + 3 * late))))
    # The walk clip moves these too: hold them still so that switching clips never leaves a twist.
    still = np.zeros_like(phase)
    channels.append(Channel("figure", "translation", _shift(nodes["figure"], still * voxel)))
    channels += [Channel(name, "rotation", _axis_rotation(0, still)) for name in ("leg_left", "leg_right")]
    return Clip("idle", np.linspace(0, 2.4, _STEPS + 1), channels)


def _rig_walk(nodes: dict[str, Node], voxel: float) -> Clip:
    phase = np.linspace(0, 2 * np.pi, _STEPS + 1)
    swing = np.sin(phase)
    leg_length = nodes["leg_left"].translation[1]
    # The standing foot stays on the ground: the hips sink as the legs open.
    sink = -leg_length * (1 - np.cos(np.radians(30) * np.abs(swing)))
    channels = [
        Channel("figure", "translation", _shift(nodes["figure"], sink + 0.35 * voxel * np.abs(swing))),
        Channel("body", "rotation", _axis_rotation(1, 5 * swing)),
        Channel(
            "head", "rotation", _then(_axis_rotation(1, -5 * swing), _axis_rotation(0, 2 * np.cos(2 * phase)))
        ),
        Channel("leg_left", "rotation", _axis_rotation(0, 30 * swing)),
        Channel("leg_right", "rotation", _axis_rotation(0, -30 * swing)),
    ]
    for name, side in (("arm_left", -1), ("arm_right", 1)):
        if name in nodes:
            swung = _then(
                _axis_rotation(0, side * 28 * swing), _axis_rotation(2, np.full_like(phase, side * 4.0))
            )
            channels.append(Channel(name, "rotation", swung))
    return Clip("walk", phase / (2 * np.pi) * 0.9, channels)
