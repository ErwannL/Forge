"""Corner (Wang) tiles: 16 tiles, one per combination of terrain at the four corners."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .terrains import TERRAINS, U8, F, I, noise, rng_for

#: Corner bits: north-west, north-east, south-east, south-west.
NW, NE, SE, SW = 1, 2, 4, 8


@dataclass(frozen=True)
class Edge:
    #: 0 (smooth) to 1 (ragged) outline.
    ragged: float
    #: Height of the wall under the southern edges, in pixels.
    cliff: int
    outline: bool


def field(corners: int, size: int, wobble: F) -> F:
    """Positive on the upper terrain. Along a side, it only depends on the two corners of that side."""
    axis = (np.arange(size) + 0.5) / size
    ease = axis * axis * (3 - 2 * axis)
    v, u = np.meshgrid(ease, ease, indexing="ij")
    nw, ne, se, sw = (1.0 if corners & bit else -1.0 for bit in (NW, NE, SE, SW))
    return np.asarray(
        nw * (1 - u) * (1 - v) + ne * u * (1 - v) + se * u * v + sw * (1 - u) * v + wobble, dtype=np.float64
    )


def wobble(size: int, seed: int, ragged: float) -> F:
    """The same on every tile and seamless, so that neighbours agree along their common side."""
    rng = rng_for(seed, "edge")
    broad = noise(rng, size, 2.2)
    fine = noise(rng, size, 6.0 * max(1.0, size / 32))
    return np.asarray(np.clip(ragged * (0.2 * broad + 0.16 * fine), -0.85, 0.85))


def compose(upper: str, lower: str, over: I, under: I, corners: int, bend: F, edge: Edge) -> U8:
    """Draws one tile from the indices of both grounds."""
    size = len(over)
    top, bottom = TERRAINS[upper], TERRAINS[lower]
    above, below = top.palette, bottom.palette
    value = field(corners, size, bend)
    inside = value > 0
    picture = np.where(inside[..., None], above[over], below[under])
    if corners in (0, 15):
        return picture.astype(np.uint8)
    #: Value of the field one pixel away from the edge, on average.
    step = 3.0 / size

    def raised(rows: int) -> NDArray[np.bool_]:
        """The upper terrain moved down by `rows`; the top row continues upwards."""
        return np.asarray(inside[np.maximum(np.arange(size) - rows, 0)])

    unit = max(1, round(size / 24))
    if bottom.liquid:
        shore = ~inside & (value > -1.6 * step * unit)
        picture[shore] = below[5] if upper != "void" else below[4]
        calm = ~inside & (value > -4.6 * step * unit) & (value < -3.4 * step * unit)
        picture[calm] = below[4]
    if edge.cliff:
        wall = ~inside & raised(edge.cliff)
        ys = np.arange(size)[:, None]
        depth = np.zeros((size, size), dtype=np.int64)
        for rows in range(edge.cliff, 0, -1):
            depth[~inside & raised(rows)] = rows
        stone = _wall_colours(upper)
        columns = np.arange(size)[None, :]
        joint = ((ys * 3 + columns * 5 + (columns // max(3, size // 6)) * 7) % max(5, size // 3)) == 0
        tone = np.where(depth <= max(1, edge.cliff // 3), 1, 2)
        tone = np.where(joint, 0, tone)
        picture[wall] = stone[tone[wall]]
        shadow = ~inside & ~wall & raised(edge.cliff + max(1, edge.cliff // 2))
    else:
        shadow = ~inside & raised(unit) & (not bottom.liquid)
    if not (edge.cliff == 0 and bottom.liquid):
        picture[shadow] *= (0.68, 0.7, 0.8)
    # The rim: a lit line on the upper terrain, and a dark one right on the edge.
    lip = inside & (value < 2.4 * step * unit)
    picture[lip] = above[min(4, 4 if top.stones == 0 else 3)]
    if edge.outline:
        picture[inside & (value < 1.1 * step * unit)] = above[0]
    return np.clip(picture, 0, 255).astype(np.uint8)


def _wall_colours(upper: str) -> F:
    """Earth under vegetation, darker rock under everything else."""
    if upper in ("grass", "forest", "autumn"):
        return TERRAINS["dirt"].palette[[0, 2, 1]] * 0.95
    palette = TERRAINS[upper].palette
    return np.asarray(palette[[0, 1, 1]] * np.array([[0.75], [0.95], [0.78]]))
