from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from forge_worker.client import ApiError, ClaimedJob
from forge_worker.config import ConfigError, load_config
from forge_worker.providers import build_registry
from forge_worker.providers.base import JobContext, ProviderError
from forge_worker.providers.pixelate import PixelateProvider
from forge_worker.runner import Runner


def make_image(path: Path, size: tuple[int, int] = (64, 48)) -> Path:
    img = Image.new("RGB", size)
    for x in range(size[0]):
        for y in range(size[1]):
            img.putpixel((x, y), (x * 4 % 256, y * 5 % 256, 120))
    img.save(path, format="PNG")
    return path


def ctx_for(tmp_path: Path, params: dict[str, Any], inputs: list[Path]) -> JobContext:
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return JobContext(
        job_id="j", params=params, inputs=inputs, output_dir=out, deadline=time.monotonic() + 60
    )


class TestPixelate:
    def test_produces_sprite_with_bounded_palette(self, tmp_path: Path) -> None:
        src = make_image(tmp_path / "in.png")
        outputs = PixelateProvider().run(ctx_for(tmp_path, {"pixelSize": 8, "paletteColors": 4}, [src]))
        with Image.open(outputs[0].path) as result:
            assert result.format == "PNG"
            assert result.size == (8, 6)
            colors = result.convert("RGB").getcolors()
            assert colors is not None and len(colors) <= 4

    def test_output_scale_and_transparency(self, tmp_path: Path) -> None:
        src = make_image(tmp_path / "in.png")
        params = {"pixelSize": 8, "outputScale": 3, "transparentBackground": True}
        outputs = PixelateProvider().run(ctx_for(tmp_path, params, [src]))
        with Image.open(outputs[0].path) as result:
            assert result.size == (24, 18)
            assert result.convert("RGBA").getpixel((0, 0))[3] == 0  # type: ignore[index]

    @pytest.mark.parametrize(
        "params",
        [{"pixelSize": 1}, {"paletteColors": 999}, {"dither": "yes"}, {"pixelSize": True}, {"evil": 1}],
    )
    def test_rejects_invalid_params(self, params: dict[str, Any]) -> None:
        with pytest.raises(ProviderError) as exc:
            PixelateProvider().validate_params(params)
        assert exc.value.code == "invalid_input" and not exc.value.retryable

    def test_rejects_non_image_input(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.png"
        bad.write_bytes(b"not an image")
        with pytest.raises(ProviderError) as exc:
            PixelateProvider().run(ctx_for(tmp_path, {}, [bad]))
        assert exc.value.code == "invalid_input"

    def test_honours_deadline(self, tmp_path: Path) -> None:
        src = make_image(tmp_path / "in.png")
        ctx = ctx_for(tmp_path, {}, [src])
        ctx.deadline = time.monotonic() - 1
        with pytest.raises(ProviderError) as exc:
            PixelateProvider().run(ctx)
        assert exc.value.code == "timeout"


class FakeApi:
    """In-memory implementation of the worker protocol for runner tests."""

    def __init__(self, image: Path, job: ClaimedJob | None, cancel: bool = False) -> None:
        self.image = image
        self.job = job
        self.cancel = cancel
        self.calls: list[tuple[str, Any]] = []

    def claim(self, models: list[str]) -> ClaimedJob | None:
        job, self.job = self.job, None
        return job

    def heartbeat(self, job_id: str, stage: str | None) -> bool:
        return self.cancel

    def download_input(self, job_id: str, asset_id: str, dest: Path, max_bytes: int) -> None:
        dest.write_bytes(self.image.read_bytes())

    def upload_output(self, job_id: str, path: Path, filename: str) -> None:
        self.calls.append(("upload", filename))

    def complete(self, job_id: str, metrics: dict[str, Any]) -> None:
        self.calls.append(("complete", metrics))

    def fail(self, job_id: str, code: str, message: str, retryable: bool) -> None:
        self.calls.append(("fail", (code, retryable)))

    def acknowledge_cancel(self, job_id: str) -> None:
        self.calls.append(("cancelled", None))


def job(params: dict[str, Any], version: str = "1.0.0") -> ClaimedJob:
    return ClaimedJob("job-1", "forge/pixelate", version, params, ["asset-1"], 1, 60, 30)


class TestRunner:
    def test_happy_path(self, tmp_path: Path) -> None:
        api = FakeApi(make_image(tmp_path / "in.png"), job({"pixelSize": 4}))
        runner = Runner(api, build_registry(["forge/pixelate"]), 10_000_000)
        assert runner.run_once() is True
        assert [c[0] for c in api.calls] == ["upload", "complete"]
        assert runner.run_once() is False

    def test_invalid_params_fail_without_retry(self, tmp_path: Path) -> None:
        api = FakeApi(make_image(tmp_path / "in.png"), job({"pixelSize": 0}))
        Runner(api, build_registry(["forge/pixelate"]), 10_000_000).run_once()
        assert api.calls == [("fail", ("invalid_input", False))]

    def test_version_mismatch_is_retryable(self, tmp_path: Path) -> None:
        api = FakeApi(make_image(tmp_path / "in.png"), job({}, version="2.0.0"))
        Runner(api, build_registry(["forge/pixelate"]), 10_000_000).run_once()
        assert api.calls == [("fail", ("worker_error", True))]

    def test_api_error_during_upload_is_not_reported_as_failure(self, tmp_path: Path) -> None:
        api = FakeApi(make_image(tmp_path / "in.png"), job({}))

        def lost(*_: Any) -> None:
            raise ApiError(409, "lease_lost")

        api.upload_output = lost  # type: ignore[method-assign]
        Runner(api, build_registry(["forge/pixelate"]), 10_000_000).run_once()
        assert api.calls == []


class TestConfig:
    BASE = {
        "FORGE_API_URL": "http://localhost:3000",
        "FORGE_WORKER_TOKEN": "x" * 40,
        "FORGE_WORKER_ID": "local-1",
        "FORGE_WORKER_PROVIDERS": "forge/pixelate",
        "FORGE_WORKER_POLL_SECONDS": "1",
        "FORGE_WORKER_MAX_INPUT_BYTES": "1000",
        "FORGE_WORKER_MAX_IMAGE_PIXELS": "1000",
    }

    def test_valid(self) -> None:
        assert load_config(dict(self.BASE)).providers == ["forge/pixelate"]

    @pytest.mark.parametrize(
        "override",
        [
            {"FORGE_API_URL": ""},
            {"FORGE_API_URL": "file:///etc"},
            {"FORGE_WORKER_TOKEN": "short"},
            {"FORGE_WORKER_ID": "bad id!"},
            {"FORGE_WORKER_POLL_SECONDS": "-1"},
        ],
    )
    def test_invalid(self, override: dict[str, str]) -> None:
        with pytest.raises(ConfigError):
            load_config({**self.BASE, **override})

    def test_unknown_provider(self) -> None:
        with pytest.raises(ValueError):
            build_registry(["stabilityai/triposr"])
