"""Turns one still sprite into a game-ready animation. Rule-based rigging, NOT an AI model."""

from __future__ import annotations

import math

from ..base import JobContext, Provider, ProviderOutput
from ..imaging import load_rgba
from ..params import SEED, BoolParam, EnumParam, IntParam
from .anatomy import analyze
from .effects import EffectPainter
from .export import Clip, fit_scale, write_preview, write_sheet
from .motions import MOTIONS, PACK, Actor, poses
from .prepare import prepare
from .render import Canvas, Renderer


class SpriteAnimateProvider(Provider):
    model_id = "forge/sprite-animate"
    version = "1.0.1"
    kind = "algorithmic"
    min_inputs = 1
    max_inputs = 1
    params = (
        EnumParam("animation", "idle", (*MOTIONS, "pack")),
        IntParam("frames", 8, 4, 24),
        IntParam("fps", 10, 2, 30),
        IntParam("amplitude", 100, 25, 200),
        BoolParam("effects", True),
        BoolParam("shadow", False),
        EnumParam("facing", "auto", ("auto", "right", "left", "front")),
        EnumParam("rig", "auto", ("auto", "humanoid", "quadruped", "winged", "blob", "object")),
        IntParam("outputScale", 1, 1, 8),
        EnumParam("layout", "row", ("row", "grid")),
        IntParam("padding", 1, 0, 32),
        EnumParam("pixelPerfect", "auto", ("auto", "on", "off")),
        EnumParam("previewFormat", "auto", ("auto", "gif", "webp")),
        SEED,
    )

    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        params = self.validate_params(ctx.params)
        self.check_inputs(ctx)
        ctx.set_stage("preparing")
        names = PACK if params["animation"] == "pack" else (params["animation"],)
        # Long sheets of illustrations are made smaller to stay loadable and within the time limit.
        total = len(names) * params["frames"]
        side = 512 if total <= 32 else 320 if total <= 80 else 224
        sprite = prepare(load_rgba(ctx.inputs[0]), params["pixelPerfect"], side)
        ctx.check()
        anatomy = analyze(sprite, params["rig"], params["facing"])
        renderer = Renderer(sprite, anatomy)
        painter = EffectPainter(sprite, anatomy.forward, anatomy.centre_x, params["seed"])
        ctx.check()

        ctx.set_stage("processing")
        leg = max((g.length for g in anatomy.legs), default=0.0) / sprite.height
        actor = Actor(anatomy, params["amplitude"] / 100, 1 / sprite.height if sprite.pixel else 0.0, leg)
        motions = {name: poses(name, actor, params["frames"]) for name in names}
        everything = [pose for motion in motions.values() for pose in motion]

        left, top, right, bottom = renderer.bounds(everything)
        bottom = max(bottom, sprite.height + (max(1.0, 0.06 * sprite.height) if params["shadow"] else 0.0))
        if params["effects"]:
            for effect in {e.name: e for pose in everything for e in pose.effects}.values():
                box = painter.reach(effect)
                left, top = min(left, box[0]), min(top, box[1])
                right, bottom = max(right, box[2]), max(bottom, box[3])
        pad = params["padding"]
        x0, y0 = math.floor(left) - pad, math.floor(top) - pad
        canvas = Canvas(x0, y0, math.ceil(right) + pad - x0, math.ceil(bottom) + pad - y0)

        clips = []
        for name, motion in motions.items():
            frames = []
            for pose in motion:
                ctx.check()
                frame = renderer.render(pose, canvas)
                frames.append(
                    painter.finish(frame, pose, canvas, effects=params["effects"], shadow=params["shadow"])
                )
            durations = [round(1000 / params["fps"] * pose.hold) for pose in motion]
            clips.append(Clip(name, MOTIONS[name].loop, frames, durations))

        ctx.set_stage("finalizing")
        label = params["animation"]
        wanted = params["previewFormat"]
        suffix = wanted if wanted != "auto" else ("gif" if sprite.pixel else "webp")
        preview = ctx.output_dir / f"sprite-{label}.{suffix}"
        sheet, atlas = ctx.output_dir / f"sprite-{label}.png", ctx.output_dir / f"sprite-{label}.json"
        scale = fit_scale(clips, params["outputScale"], params["layout"])
        write_preview(clips, preview, scale=scale, pixel=sprite.pixel)
        ctx.check()
        pivot = (
            (anatomy.centre_x - canvas.left) / canvas.width,
            (sprite.height - canvas.top) / canvas.height,
        )
        write_sheet(
            clips, sheet, atlas, scale=scale, pixel=sprite.pixel, layout=params["layout"], pivot=pivot
        )
        return [ProviderOutput(path=p, filename=p.name) for p in (preview, sheet, atlas)]
