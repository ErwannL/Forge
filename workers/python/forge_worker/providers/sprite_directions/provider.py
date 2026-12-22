"""One sprite to the same character seen from 4 or 8 directions. Geometric inference, NOT an AI model."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from ..base import JobContext, Provider, ProviderOutput
from ..cutout import srgb_to_oklab
from ..imaging import load_rgba
from ..params import BoolParam, EnumParam, IntParam, Param
from ..sprite_animate.export import Clip, fit_scale, write_preview, write_sheet
from ..voxelize.anatomy import Body, find_body
from ..voxelize.depth import build_volume, side_legs
from ..voxelize.grid import Cells
from ..voxelize.provider import read_cells
from .figure import build_figure
from .render import Painter

#: Clockwise from the viewer, as game engines usually store them.
_NAMES = ("south", "south-west", "west", "north-west", "north", "north-east", "east", "south-east")
_PITCH = {"side": 0.0, "top-down": 24.0, "isometric": 35.264}
_TURN = {"front": 0, "right": 1, "left": -1}


class SpriteDirectionsProvider(Provider):
    model_id = "forge/sprite-directions"
    version = "1.0.0"
    kind = "algorithmic"
    min_inputs = 1
    max_inputs = 1
    params: ClassVar[tuple[Param, ...]] = (
        EnumParam("directions", "8", ("4", "8")),
        EnumParam("animation", "walk", ("none", "idle", "walk")),
        IntParam("frames", 6, 2, 16),
        IntParam("fps", 8, 2, 30),
        EnumParam("view", "side", tuple(_PITCH)),
        IntParam("resolution", 40, 16, 96),
        IntParam("paletteColors", 20, 2, 64),
        IntParam("thickness", 100, 40, 200),
        IntParam("shading", 60, 0, 100),
        EnumParam("outline", "auto", ("auto", "on", "off")),
        EnumParam("facing", "auto", ("auto", *_TURN)),
        BoolParam("nativeGrid", True),
        IntParam("outputScale", 1, 1, 8),
    )

    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        params = self.validate_params(ctx.params)
        self.check_inputs(ctx)
        ctx.set_stage("preparing")
        # The drawn outline is taken off before the turn, then drawn again around every view.
        wanted = {**params, "softenOutline": False}
        drawn, _ = read_cells(ctx, load_rgba(ctx.inputs[0]), wanted)
        cells, seams = read_cells(ctx, load_rgba(ctx.inputs[0]), {**wanted, "softenOutline": True})
        body = find_body(cells, seams)
        facing = _facing(params["facing"], cells, body)
        # Four-legged animals are drawn from the side and are narrower than they are tall.
        animal = body is None and bool(side_legs(cells.mask))
        volume = build_volume(
            cells,
            body,
            "layered" if animal else "auto",
            round(params["thickness"] * (0.6 if animal else 1.0)),
            "plain" if facing == "front" else "mirror",
        )
        ctx.check()

        ctx.set_stage("processing")
        figure = build_figure(volume, _TURN[facing])
        ink = _ink(drawn, params["outline"])
        painter = Painter(
            figure,
            volume.palette,
            pitch=float(np.radians(_PITCH[params["view"]])),
            shading=params["shading"] / 100,
            ink=ink,
        )
        still = params["animation"] == "none"
        count = 1 if still else params["frames"]
        clips = []
        for number, name in enumerate(_NAMES):
            if params["directions"] == "4" and number % 2:
                continue
            frames = []
            for i in range(count):
                ctx.check()
                frames.append(painter.paint(-number * np.pi / 4, params["animation"], i / count))
            label = name if still else f"{params['animation']}-{name}"
            clips.append(Clip(label, not still, frames, [round(1000 / params["fps"])] * count))
        clips, pivot = _trimmed(clips, painter.frame.cx, painter.frame.ground)

        ctx.set_stage("finalizing")
        preview = ctx.output_dir / "sprite-directions.gif"
        sheet, atlas = ctx.output_dir / "sprite-directions.png", ctx.output_dir / "sprite-directions.json"
        write_preview(_overview(clips), preview, scale=1, pixel=True)
        ctx.check()
        scale = fit_scale(clips, params["outputScale"], "row")
        write_sheet(clips, sheet, atlas, scale=scale, pixel=True, layout="row", pivot=pivot)
        return [ProviderOutput(path=p, filename=p.name) for p in (preview, sheet, atlas)]


def _facing(wanted: str, cells: Cells, body: Body | None) -> str:
    """Characters are drawn from the front, animals and vehicles from the side, heads usually on the right."""
    if wanted != "auto":
        return wanted
    mask = cells.mask
    overlap = float((mask & mask[:, ::-1]).sum() / (mask | mask[:, ::-1]).sum())
    if body is not None or overlap > 0.8 or mask.shape[0] > 1.15 * mask.shape[1]:
        return "front"
    # The head end reaches higher than the tail end.
    height = np.where(mask.any(axis=0), mask.shape[0] - mask.argmax(axis=0), 0)
    third = max(1, mask.shape[1] // 3)
    return "right" if height[-third:].mean() >= height[:third].mean() else "left"


def _ink(cells: Cells, wanted: str) -> NDArray[np.uint8] | None:
    """Colour of the outline to draw: the one of the artwork, or a dark one when it is asked for."""
    if wanted == "off":
        return None
    mask = np.pad(cells.mask, 1)
    inner = mask & np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1)
    rim = cells.index[(mask & ~inner)[1:-1, 1:-1]]
    light = srgb_to_oklab(cells.palette)[:, 0]
    dark = light[rim] < 0.36
    if dark.mean() > 0.6:
        usual = np.bincount(rim[dark]).argmax()
        return np.asarray(cells.palette[usual], dtype=np.uint8)
    return np.array([28, 22, 34], dtype=np.uint8) if wanted == "on" else None


def _trimmed(clips: list[Clip], cx: float, ground: float) -> tuple[list[Clip], tuple[float, float]]:
    """Removes the margin no frame uses, equally on both sides of the pivot."""
    used = np.any([f[..., 3] > 0 for clip in clips for f in clip.frames], axis=0)
    rows, columns = np.flatnonzero(used.any(axis=1)), np.flatnonzero(used.any(axis=0))
    width = used.shape[1]
    side = max(0, min(int(columns[0]), width - 1 - int(columns[-1])) - 1)
    top, bottom = max(0, int(rows[0]) - 1), min(len(used), int(rows[-1]) + 2)
    box = (slice(top, bottom), slice(side, width - side))
    cut = [Clip(c.name, c.loop, [f[box] for f in c.frames], c.durations) for c in clips]
    return cut, ((cx - side) / (width - 2 * side), (ground - top) / (bottom - top))


def _overview(clips: list[Clip]) -> list[Clip]:
    """All directions side by side, playing together."""
    columns = 4
    rows = [clips[i : i + columns] for i in range(0, len(clips), columns)]
    frames = [
        np.concatenate([np.concatenate([c.frames[i] for c in row], axis=1) for row in rows])
        for i in range(len(clips[0].frames))
    ]
    return [Clip("overview", True, frames, clips[0].durations)]
