"""TRELLIS.2-4B, one image to a textured PBR model (GLB), through Microsoft's trellis2 package.

Checked against commit 75fbf01 and the model card on 2026-12-22. Not yet run on a real GPU.

The stock pipeline downloads RMBG-2.0 (CC BY-NC) for background removal and bakes textures with
nvdiffrast (non-commercial licence). Neither is used here: the cut-out is done by `..cutout`, and the
baking by `.mesh_bake`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from PIL import Image

from ..base import JobContext, Provider, ProviderError, ProviderOutput
from ..cutout import has_transparency, remove_background
from ..imaging import load_rgba
from ..params import SEED, BoolParam, EnumParam, IntParam
from .mesh_bake import export_glb
from .runtime import MODELS, import_heavy, inference, require_cuda, snapshot

_REQUIREMENTS = "trellis"
_REPO = "microsoft/TRELLIS.2-4B"
_REVISION = "af44b45f2e35a493886929c6d786e563ec68364d"
_PIPELINES = {"512": "512", "1024": "1024_cascade", "1536": "1536_cascade"}
_SAMPLERS = ("sparse_structure_sampler", "shape_slat_sampler", "tex_slat_sampler")
#: The pipeline works on at most 1024 px; the cut-out is prepared slightly above that.
_WORK_SIDE = 1536


class _NoBackgroundModel:
    """Stands in for the non-commercial RMBG-2.0 network, which must not even be downloaded."""

    def __init__(self, **_config: Any) -> None:
        pass

    def to(self, _device: Any) -> None:
        pass

    def cpu(self) -> None:
        pass

    def __call__(self, _image: Any) -> Any:
        raise RuntimeError("The input must already be cut out")


def _load() -> Any:
    require_cuda(_REQUIREMENTS)
    pipelines = import_heavy("trellis2.pipelines", _REQUIREMENTS)
    rembg = import_heavy("trellis2.pipelines.rembg", _REQUIREMENTS)
    rembg.BiRefNet = _NoBackgroundModel
    folder = snapshot(_REPO, _REVISION, _REQUIREMENTS)
    pipeline = pipelines.Trellis2ImageTo3DPipeline.from_pretrained(str(folder))
    pipeline.cuda()
    return pipeline


@contextmanager
def _cancellable(ctx: JobContext, pipeline: Any) -> Iterator[None]:
    """The pipeline has no callbacks: checks the job before each step of its three samplers instead."""
    samplers = [getattr(pipeline, name) for name in _SAMPLERS]

    def checked(step: Any) -> Any:
        def sample_once(*args: Any, **kwargs: Any) -> Any:
            ctx.check()
            return step(*args, **kwargs)

        return sample_once

    for sampler in samplers:
        sampler.sample_once = checked(sampler.sample_once)
    try:
        yield
    except BaseException:
        # In low-VRAM mode the pipeline parks each network on the CPU after use; an interruption skips that.
        if pipeline.low_vram:
            for network in pipeline.models.values():
                network.cpu()
        raise
    finally:
        for sampler in samplers:
            del sampler.sample_once


def prepare_image(image: Image.Image, *, cut_out: bool) -> Image.Image:
    """Returns the subject on a transparent background, or explains what to provide."""
    image.thumbnail((_WORK_SIDE, _WORK_SIDE), Image.Resampling.LANCZOS)
    if cut_out and not has_transparency(image):
        image = remove_background(image, tolerance=24)
    solid = image.getchannel("A").point(lambda a: 255 if a > 204 else 0)
    box = solid.getbbox()
    if not has_transparency(image) or box is None or min(box[2] - box[0], box[3] - box[1]) < 16:
        raise ProviderError(
            "invalid_input",
            "The subject could not be isolated; use an image with a transparent or plain background",
            retryable=False,
        )
    return image


class TrellisProvider(Provider):
    model_id = "microsoft/trellis-2"
    version = "2.0.0"
    kind = "ai"
    min_inputs = 1
    max_inputs = 1
    params = (
        EnumParam("resolution", "1024", tuple(_PIPELINES)),
        EnumParam("textureSize", "2048", ("1024", "2048", "4096")),
        IntParam("triangleBudget", 50_000, 1_000, 500_000),
        BoolParam("removeBackground", True),
        SEED,
    )

    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        params = self.validate_params(ctx.params)
        self.check_inputs(ctx)
        image = prepare_image(load_rgba(ctx.inputs[0]), cut_out=params["removeBackground"])
        ctx.check()

        require_cuda(_REQUIREMENTS)
        path = ctx.output_dir / "model.glb"
        with inference(self.model_id):
            pipeline = MODELS.get(_REPO, _load)
            ctx.check()
            ctx.set_stage("processing")
            with _cancellable(ctx, pipeline):
                mesh = pipeline.run(
                    image, seed=params["seed"], pipeline_type=_PIPELINES[params["resolution"]]
                )[0]
            ctx.check()
            export_glb(
                ctx,
                mesh,
                path,
                triangles=params["triangleBudget"],
                texture_size=int(params["textureSize"]),
            )
        return [ProviderOutput(path=path, filename="model.glb")]
