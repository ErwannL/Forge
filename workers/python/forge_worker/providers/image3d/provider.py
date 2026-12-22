"""Image to 3D by geometric reconstruction. The unseen side and the depth are inferred, NOT by an AI."""

from __future__ import annotations

from dataclasses import replace
from typing import ClassVar

from PIL import Image

from ..base import JobContext, Provider, ProviderError, ProviderOutput
from ..imaging import load_rgba
from ..meshio import write_glb, write_obj_zip
from ..params import BoolParam, EnumParam, IntParam, Param
from .atlas import FINISHES
from .lathe import find_tilt, lathe, straighten
from .pixels import smooth_pixel_art
from .planar import MeshingError
from .render import Renderer
from .shapes import Model, Options, extrude, inflate, natural, relief, solid
from .subject import Subject, load_subject
from .surface import place, to_mesh

_BUDGETS = {"low": 2_000, "medium": 12_000, "high": 40_000}
_FRAMES = 24
_PREVIEW_SIDE = 384
_BUILDERS = {"auto": natural, "inflate": inflate, "solid": solid, "extrude": extrude}
#: Modes that give the subject a volume, as opposed to those that keep it flat.
_SCULPTED = ("auto", "inflate", "solid", "lathe")


class ImageTo3DProvider(Provider):
    model_id = "forge/image-to-3d"
    version = "1.1.0"
    kind = "algorithmic"
    min_inputs = 1
    max_inputs = 1
    params: ClassVar[tuple[Param, ...]] = (
        EnumParam("mode", "auto", ("auto", "inflate", "solid", "lathe", "extrude", "relief")),
        EnumParam("quality", "medium", ("low", "medium", "high")),
        IntParam("sizeCm", 100, 1, 10_000),
        IntParam("depth", 100, 10, 300),
        IntParam("detail", 50, 0, 100),
        EnumParam("surface", "satin", tuple(FINISHES)),
        EnumParam("back", "simplified", ("simplified", "mirror", "plain")),
        IntParam("bevel", 50, 0, 100),
        EnumParam("base", "rectangle", ("rectangle", "round", "none")),
        BoolParam("hollow", False),
        BoolParam("eraseOutline", True),
        BoolParam("removeBackground", True),
        IntParam("tolerance", 24, 0, 100),
        IntParam("smoothing", 30, 0, 100),
        EnumParam("textureSize", "1024", ("512", "1024", "2048")),
        BoolParam("lods", False),
    )

    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        params = self.validate_params(ctx.params)
        self.check_inputs(ctx)
        ctx.set_stage("preparing")
        image = load_rgba(ctx.inputs[0])
        ctx.check()

        ctx.set_stage("processing")
        budget = _BUDGETS[params["quality"]]
        options = Options(
            depth=params["depth"] / 100,
            detail=params["detail"] / 100,
            smoothing=params["smoothing"],
            bevel=params["bevel"] / 100,
            back=params["back"],
            finish=FINISHES[params["surface"]],
            texture_size=int(params["textureSize"]),
            base=params["base"],
            hollow=params["hollow"],
            budgets=(budget, budget // 3, budget // 9) if params["lods"] else (budget,),
        )
        full_frame = (
            params["mode"] == "relief" and not params["removeBackground"] and params["base"] != "none"
        )
        sculpted = params["mode"] in _SCULPTED
        if sculpted:
            smooth = smooth_pixel_art(
                image,
                cut_out=params["removeBackground"],
                tolerance=params["tolerance"],
                peel=params["eraseOutline"],
            )
            if smooth:
                image, options = smooth, replace(options, from_pixels=True)
            ctx.check()
        subject = load_subject(
            image,
            cut_out=params["removeBackground"],
            tolerance=params["tolerance"],
            # Flat shapes keep their drawn line: it is part of the design and does not stretch.
            erase_outline=params["eraseOutline"] and sculpted,
            keep_everything=full_frame,
        )
        ctx.check()
        model = _build(ctx, subject, params["mode"], options, full_frame=full_frame)
        ctx.check()
        meshes = []
        for surface in model.surfaces:
            if not surface.is_closed():
                raise ProviderError("model_error", "The outline did not give a closed mesh", retryable=False)
            meshes.append(to_mesh(place(surface, params["sizeCm"] / 100), model.crease_degrees))
            ctx.check()

        outputs = []
        for level, mesh in enumerate(meshes):
            filename = "model.glb" if level == 0 else f"model_lod{level}.glb"
            write_glb(ctx.output_dir / filename, [(mesh, model.material)], name="model")
            outputs.append(ProviderOutput(ctx.output_dir / filename, filename))
            ctx.check()
        renderer = Renderer(meshes[0], model.material, size=_PREVIEW_SIDE)
        frames: list[Image.Image] = []
        for i in range(_FRAMES):
            frames.append(renderer.render(i * 360 / _FRAMES))
            ctx.check()
        preview = ctx.output_dir / "turntable.webp"
        frames[0].save(
            preview, save_all=True, append_images=frames[1:], duration=110, loop=0, quality=88, method=4
        )
        ctx.check()
        archive = ctx.output_dir / "model_obj.zip"
        write_obj_zip(archive, [(meshes[0], model.material)], "model")
        ctx.set_stage("finalizing")
        return [
            outputs[0],
            ProviderOutput(preview, preview.name),
            ProviderOutput(archive, archive.name),
            *outputs[1:],
        ]


def _build(ctx: JobContext, subject: Subject, mode: str, options: Options, *, full_frame: bool) -> Model:
    if mode == "lathe":
        if tilt := find_tilt(subject.field):
            subject = load_subject(straighten(subject, tilt), cut_out=False, tolerance=0)
        return lathe(subject, options)
    for simplify in range(3):
        ctx.check()
        attempt = replace(options, simplify=simplify)
        try:
            if mode == "relief":
                return relief(subject, attempt, full_frame=full_frame)
            return _BUILDERS[mode](subject, attempt)
        except MeshingError:
            continue
    raise ProviderError("invalid_input", "The outline is too intricate to be meshed", retryable=False)
