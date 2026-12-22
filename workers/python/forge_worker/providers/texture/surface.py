"""The surface description every generator returns, and weathering shared by all of them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .field import Arr, Canvas, blur, hexa, mix, smoothstep


@dataclass
class Surface:
    """`color` is sRGB 0..1; `height` is in tile units once multiplied by `depth`."""

    color: Arr
    height: Arr
    rough: Arr
    depth: float
    metal: Arr | None = None
    emissive: Arr | None = None


def flat(c: Canvas, value: float) -> Arr:
    return np.full((c.n, c.n), value, np.float32)


def cavity(height: Arr, radius: float) -> Arr:
    """Signed local relief, about -1 (hollow) to 1 (crest)."""
    d = height - blur(height, radius)
    return np.asarray(np.clip(d / (2.2 * float(d.std()) + 1e-6), -1, 1))


def weather(
    c: Canvas,
    s: Surface,
    dirt: str = "3a3128",
    dirt_amount: float = 0.6,
    edge: str | None = None,
    edge_amount: float = 0.5,
    radius: float = 0.008,
) -> Surface:
    """Dirt settles in the hollows and, when `edge` is given, exposed crests get rubbed."""
    if c.wear <= 0:
        return s
    curve = cavity(s.height, radius)
    grime = c.noise("weather/grime", 3, 60, 0.4)
    hollow = smoothstep(-0.05, 0.9, -curve + 0.18 * grime) * dirt_amount * min(1, 1.4 * c.wear)
    s.color = mix(s.color, s.color * (0.35 + np.array(hexa(dirt)[0]) * 0.9), hollow)
    s.rough = np.clip(s.rough + 0.15 * hollow, 0, 1)
    if edge:
        rub = smoothstep(0.45, 1.0, curve + 0.25 * grime) * edge_amount * min(1, 1.5 * c.wear)
        s.color = mix(s.color, hexa(edge)[0], rub)
    return s
