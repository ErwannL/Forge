"""GPU adapters, exercised with fake libraries: no torch, no weights, no GPU. They prove the wiring only."""

from __future__ import annotations

import json
import re
import struct
import sys
import threading
import time
import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from forge_worker.providers import PROVIDERS, load_provider
from forge_worker.providers.ai import ace_step, audio, chatterbox, mesh_bake, runtime, trellis, z_image
from forge_worker.providers.base import JobCancelled, JobContext, Provider, ProviderError
from forge_worker.providers.meshio import Mesh, write_glb

RATE = 24_000


class FakeCuda:
    def __init__(self) -> None:
        self.available = True
        self.vram_gib = 24.0
        self.emptied = 0

    def is_available(self) -> bool:
        return self.available

    def is_bf16_supported(self) -> bool:
        return True

    def empty_cache(self) -> None:
        self.emptied += 1

    def get_device_properties(self, _index: int) -> Any:
        return SimpleNamespace(total_memory=int(self.vram_gib * 1024**3))


class FakeTorch(ModuleType):
    def __init__(self) -> None:
        super().__init__("torch")
        self.cuda = FakeCuda()
        self.bfloat16, self.float16 = "bf16", "f16"
        self.seeds: list[int] = []

    def manual_seed(self, seed: int) -> None:
        self.seeds.append(seed)

    def Generator(self, _device: str) -> Any:  # noqa: N802 - torch's own name
        return SimpleNamespace(manual_seed=lambda seed: ("generator", seed))


class FakePipe:
    """Stands in for a diffusers pipeline: records its calls and honours the step callback."""

    sample_rate = 48_000

    def __init__(self, result: Callable[[dict[str, Any]], Any]) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []
        self.placement = ""
        self.freed = 0
        self.vae = SimpleNamespace(enable_tiling=lambda: None)
        self.on_step: Callable[[int], None] = lambda _step: None

    def to(self, device: str) -> None:
        self.placement = device

    def enable_model_cpu_offload(self) -> None:
        self.placement = "offload"

    def maybe_free_model_hooks(self) -> None:
        self.freed += 1

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        for step in range(kwargs["num_inference_steps"]):
            self.on_step(step)
            kwargs["callback_on_step_end"](self, step, 0, {"latents": step})
        return self.result(kwargs)


@pytest.fixture
def torch(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeTorch]:
    module = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", module)
    runtime.MODELS.release()
    yield module
    runtime.MODELS.release()


def context(tmp_path: Path, params: dict[str, Any], *inputs: Path) -> JobContext:
    out = tmp_path / f"out-{len(list(tmp_path.iterdir()))}"
    out.mkdir()
    return JobContext("j", params, list(inputs), out, time.monotonic() + 60)


def install_diffusers(monkeypatch: pytest.MonkeyPatch, pipe: FakePipe, name: str) -> list[dict[str, Any]]:
    loads: list[dict[str, Any]] = []

    def from_pretrained(repo: str, **kwargs: Any) -> FakePipe:
        loads.append({"repo": repo, **kwargs})
        return pipe

    module = ModuleType("diffusers")
    setattr(module, name, SimpleNamespace(from_pretrained=from_pretrained))
    monkeypatch.setitem(sys.modules, "diffusers", module)
    return loads


def tone(seconds: float, rate: int, level: float = 0.1) -> audio.Samples:
    return level * np.sin(2 * np.pi * 440 * np.arange(int(seconds * rate)) / rate)


# --- audio helpers -----------------------------------------------------------------------------------


@pytest.mark.parametrize("rate", [24_000, 48_000])
def test_loudness_matches_the_reference_tone(rate: int) -> None:
    # BS.1770: a 997 Hz sine at 0 dBFS in one channel reads -3.01 LUFS.
    sine = np.sin(2 * np.pi * 997 * np.arange(rate * 2) / rate)[:, None]
    assert audio.loudness_lufs(sine, rate) == pytest.approx(-3.01, abs=0.1)
    assert audio.loudness_lufs(np.zeros((rate, 1)), rate) == float("-inf")


def test_normalize_reaches_the_target_or_the_ceiling() -> None:
    quiet = tone(2, RATE, 0.01)[:, None]
    assert audio.loudness_lufs(audio.normalize(quiet, RATE, lufs=-16), RATE) == pytest.approx(-16, abs=0.1)
    clicks = np.zeros((RATE * 2, 1))
    clicks[::6000] = 0.5
    assert audio.true_peak(audio.normalize(clicks, RATE, lufs=-5)) == pytest.approx(10 ** (-1 / 20), rel=0.01)


# --- shared behaviour --------------------------------------------------------------------------------

AI_MODELS = [model_id for model_id, target in PROVIDERS.items() if target.startswith("ai.")]
VALID: dict[str, dict[str, Any]] = {
    "ace-step/ace-step-1.5": {"prompt": "boss theme"},
    "tongyi/z-image-turbo": {"prompt": "a knight"},
    "resemble/chatterbox-multilingual": {"text": "Bonjour."},
    "microsoft/trellis-2": {},
}


def subject_image(tmp_path: Path) -> Path:
    image = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(image).ellipse((60, 40, 200, 220), fill=(200, 60, 40, 255))
    path = tmp_path / "subject.png"
    image.save(path)
    return path


def run_valid(model_id: str, tmp_path: Path) -> None:
    provider: Provider = load_provider(model_id)()
    inputs = [subject_image(tmp_path)] if provider.min_inputs else []
    provider.run(context(tmp_path, VALID[model_id], *inputs))


@pytest.mark.parametrize("model_id", AI_MODELS)
def test_reports_a_missing_library(model_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ProviderError, match="requirements-gpu") as exc:
        run_valid(model_id, tmp_path)
    assert exc.value.code == "worker_error" and not exc.value.retryable


@pytest.mark.parametrize("model_id", AI_MODELS)
def test_refuses_to_run_without_cuda(model_id: str, tmp_path: Path, torch: FakeTorch) -> None:
    torch.cuda.available = False
    with pytest.raises(ProviderError, match="CUDA") as exc:
        run_valid(model_id, tmp_path)
    assert exc.value.code == "worker_error" and not exc.value.retryable


def test_weights_are_pinned_and_every_model_has_its_requirements() -> None:
    revisions = [ace_step._VARIANTS[q][1] for q in ace_step._VARIANTS]
    revisions += [z_image._REVISION, chatterbox._REVISION, trellis._REVISION]
    assert all(re.fullmatch(r"[0-9a-f]{40}", revision) for revision in revisions)
    folder = Path(__file__).parents[1] / "requirements-gpu"
    names = {m._REQUIREMENTS for m in (ace_step, z_image, chatterbox, trellis)}
    assert names == {path.stem for path in folder.glob("*.txt")}


# --- runtime -----------------------------------------------------------------------------------------


def test_model_slot_reuses_then_evicts(torch: FakeTorch) -> None:
    slot, loads = runtime.ModelSlot(), []

    def load(name: str) -> Callable[[], str]:
        return lambda: loads.append(name) or name  # type: ignore[func-returns-value]

    assert [slot.get(name, load(name)) for name in ("a", "a", "b")] == ["a", "a", "b"]
    assert loads == ["a", "b"]


def test_load_failure_hides_details_and_leaves_the_slot_empty(torch: FakeTorch) -> None:
    slot = runtime.ModelSlot()

    def fail() -> None:
        raise OSError("https://secret-url?token=abc")

    with pytest.raises(ProviderError) as exc:
        slot.get("repo", fail)
    assert "secret" not in str(exc.value) and exc.value.code == "worker_error"
    assert slot.get("repo", lambda: "ok") == "ok"


def test_out_of_memory_evicts_and_is_not_retried(torch: FakeTorch) -> None:
    runtime.MODELS.get("a", lambda: "a")
    with pytest.raises(ProviderError, match="memory") as exc, runtime.inference("m"):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
    assert exc.value.code == "model_error" and not exc.value.retryable
    assert runtime.MODELS.get("a", lambda: "reloaded") == "reloaded"


@pytest.mark.parametrize("error", [JobCancelled(), ProviderError("timeout", "late", retryable=False)])
def test_inference_lets_job_errors_through(error: Exception) -> None:
    with pytest.raises(type(error)) as exc, runtime.inference("m"):
        raise error
    assert exc.value is error


# --- ACE-Step ----------------------------------------------------------------------------------------


@pytest.fixture
def music(monkeypatch: pytest.MonkeyPatch, torch: FakeTorch) -> SimpleNamespace:
    def render(call: dict[str, Any]) -> Any:
        mono = tone(call["audio_duration"], FakePipe.sample_rate)
        return SimpleNamespace(audios=np.stack([mono, mono * 0.5])[None])

    pipe = FakePipe(render)
    return SimpleNamespace(pipe=pipe, loads=install_diffusers(monkeypatch, pipe, "AceStepPipeline"))


def test_ace_step_instrumental(tmp_path: Path, music: SimpleNamespace) -> None:
    params = {"prompt": "boss", "duration": 10, "bpm": 150, "key": "C minor", "lyrics": "ignored", "seed": 7}
    [out] = ace_step.AceStepProvider().run(context(tmp_path, params))
    [call] = music.pipe.calls
    assert call["lyrics"] == "[Instrumental]" and call["vocal_language"] == "unknown"
    assert (call["bpm"], call["keyscale"], call["timesignature"]) == (150, "C minor", None)
    assert call["num_inference_steps"] == 8 and call["generator"] == ("generator", 7)
    assert music.pipe.placement == "cuda" and music.loads[0]["torch_dtype"] == "bf16"
    with wave.open(str(out.path)) as wav:
        assert (wav.getnchannels(), wav.getframerate(), wav.getnframes()) == (2, 48_000, 480_000)
        samples = np.frombuffer(wav.readframes(480_000), "<i2").reshape(-1, 2) / 32767
    assert audio.loudness_lufs(samples, 48_000) == pytest.approx(-14, abs=0.1)


def test_ace_step_lyrics_quality_and_offload(
    tmp_path: Path, music: SimpleNamespace, torch: FakeTorch
) -> None:
    torch.cuda.vram_gib = 16
    params = {
        "prompt": "chanson",
        "instrumental": False,
        "lyrics": "[verse]\nOh",
        "duration": 10,
        "quality": "high",
    }
    ace_step.AceStepProvider().run(context(tmp_path, params))
    [call] = music.pipe.calls
    assert (call["lyrics"], call["vocal_language"]) == ("[verse]\nOh", "fr")
    assert (call["num_inference_steps"], call["guidance_scale"]) == (50, 7.0)
    assert "sft" in music.loads[0]["repo"] and music.pipe.placement == "offload"


@pytest.mark.parametrize(
    "params",
    [{}, {"prompt": "  "}, {"prompt": "x", "instrumental": False}, {"prompt": "x", "bpm": 12}, {"evil": 1}],
)
def test_ace_step_rejects_bad_params(tmp_path: Path, params: dict[str, Any]) -> None:
    with pytest.raises(ProviderError) as exc:
        ace_step.AceStepProvider().run(context(tmp_path, params))
    assert exc.value.code == "invalid_input"


def test_ace_step_rejects_a_silent_track(tmp_path: Path, music: SimpleNamespace) -> None:
    music.pipe.result = lambda _call: SimpleNamespace(audios=np.zeros((1, 2, 1000)))
    with pytest.raises(ProviderError) as exc:
        ace_step.AceStepProvider().run(context(tmp_path, {"prompt": "x"}))
    assert exc.value.code == "model_error"


def test_cancellation_stops_between_steps(tmp_path: Path, music: SimpleNamespace) -> None:
    ctx = context(tmp_path, {"prompt": "x"})
    seen: list[int] = []

    def on_step(step: int) -> None:
        seen.append(step)
        if step == 2:
            ctx.cancel_event.set()

    music.pipe.on_step = on_step
    with pytest.raises(JobCancelled):
        ace_step.AceStepProvider().run(ctx)
    assert seen == [0, 1, 2] and music.pipe.freed == 1


# --- Z-Image -----------------------------------------------------------------------------------------


@pytest.fixture
def images(monkeypatch: pytest.MonkeyPatch, torch: FakeTorch) -> SimpleNamespace:
    def render(call: dict[str, Any]) -> Any:
        size = (call["width"], call["height"])
        image = Image.new("RGB", size, (200, 200, 200))
        box = (size[0] // 4, size[1] // 4, size[0] * 3 // 4, size[1] * 3 // 4)
        ImageDraw.Draw(image).ellipse(box, fill=(180, 30, 40))
        return SimpleNamespace(images=[image])

    pipe = FakePipe(render)
    monkeypatch.setitem(z_image._SIZES, "square", (256, 256))
    return SimpleNamespace(pipe=pipe, loads=install_diffusers(monkeypatch, pipe, "ZImagePipeline"))


def test_z_image_sprite_variants_with_pixel_art(tmp_path: Path, images: SimpleNamespace) -> None:
    params = {"prompt": "a red orb.", "variants": 2, "pixelArt": True, "spriteSize": 32, "seed": 5}
    outputs = z_image.ZImageProvider().run(context(tmp_path, params))
    assert [o.filename for o in outputs] == [
        "pixel-art-1.png",
        "pixel-art-2.png",
        "image-1.png",
        "image-2.png",
    ]
    with Image.open(outputs[0].path) as sprite:
        assert max(sprite.size) <= 32
    with Image.open(outputs[2].path) as cut:
        assert cut.getpixel((0, 0))[3] == 0 and cut.getpixel((128, 128))[3] == 255  # type: ignore[index]
    first, second = images.pipe.calls
    assert first["prompt"].startswith("a red orb, 2D video game sprite")
    assert (first["guidance_scale"], first["num_inference_steps"]) == (0.0, 9)
    assert (first["generator"][1], second["generator"][1]) == (5, 6)
    assert len(images.loads) == 1


@pytest.mark.parametrize("style", ["tile", "concept"])
def test_z_image_keeps_the_background_of_scenes(tmp_path: Path, images: SimpleNamespace, style: str) -> None:
    params = {"prompt": "stone", "style": style, "format": "landscape"}
    [out] = z_image.ZImageProvider().run(context(tmp_path, params))
    with Image.open(out.path) as image:
        assert image.size == (1216, 832) and image.mode == "RGB"


def test_z_image_free_style_adds_nothing(tmp_path: Path, images: SimpleNamespace) -> None:
    z_image.ZImageProvider().run(context(tmp_path, {"prompt": "a cat", "style": "free"}))
    assert images.pipe.calls[0]["prompt"] == "a cat"


# --- Chatterbox --------------------------------------------------------------------------------------


def test_split_text_keeps_every_word_and_sentence() -> None:
    text = "M. Dupont arrive à 3.14 heures. « Bonjour ! » dit-il.\n\nIl part… " + "un mot, " * 200
    chunks = chatterbox.split_text(text)
    assert all(0 < len(chunk) <= 280 for chunk, _ in chunks)
    assert " ".join(chunk for chunk, _ in chunks).split() == text.split()
    assert chunks[0] == ("M. Dupont arrive à 3.14 heures. « Bonjour ! » dit-il.", True)
    assert chatterbox.split_text(" \n ... \n") == []
    assert all(len(chunk) <= 280 for chunk, _ in chatterbox.split_text("a" * 1000))
    assert len(chatterbox._sentences("你好。今天天气很好。")) == 2


class FakeVoice:
    sr = RATE

    def __init__(self) -> None:
        self.conds: Any = "default"
        self.calls: list[tuple[str, Any, dict[str, Any]]] = []

    def prepare_conditionals(self, path: str, exaggeration: float) -> None:
        with wave.open(path) as wav:
            self.conds = ("cloned", wav.getframerate(), wav.getnframes(), exaggeration)

    def generate(self, text: str, **kwargs: Any) -> Any:
        self.calls.append((text, self.conds, kwargs))
        clip = np.concatenate([np.zeros(RATE), tone(1, RATE), np.zeros(RATE)])[None].astype(np.float32)
        tensor = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: clip[0]))
        return SimpleNamespace(squeeze=lambda _dim: tensor)


@pytest.fixture
def voice(monkeypatch: pytest.MonkeyPatch, torch: FakeTorch) -> FakeVoice:
    model = FakeVoice()

    def from_local(_folder: Path, _device: str, t3_model: str) -> FakeVoice:
        assert t3_model == "v3"
        return model

    library = ModuleType("chatterbox.mtl_tts")
    library.ChatterboxMultilingualTTS = SimpleNamespace(from_local=from_local)  # type: ignore[attr-defined]
    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = lambda **_kwargs: "/cache"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "chatterbox", ModuleType("chatterbox"))
    monkeypatch.setitem(sys.modules, "chatterbox.mtl_tts", library)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return model


def voice_sample(tmp_path: Path, seconds: float) -> Path:
    path = tmp_path / "sample"
    audio.write_wav(path, tone(seconds, 44_100, 0.5), 44_100)
    return path


def test_chatterbox_joins_chunks_with_pauses(tmp_path: Path, voice: FakeVoice, torch: FakeTorch) -> None:
    params = {"text": "Un.\n\nDeux.", "pauseMs": 500, "exaggeration": 70, "cfgWeight": 30, "seed": 9}
    [out] = chatterbox.ChatterboxProvider().run(context(tmp_path, params))
    assert [text for text, _, _ in voice.calls] == ["Un.", "Deux."] and torch.seeds == [9]
    options = voice.calls[0][2]
    assert (options["language_id"], options["exaggeration"], options["cfg_weight"]) == ("fr", 0.7, 0.3)
    with wave.open(str(out.path)) as wav:
        # Two 1 s tones with their 40 ms margins, around one doubled (paragraph) pause of 1 s.
        assert wav.getnframes() / RATE == pytest.approx(3.16, abs=0.02)


def test_chatterbox_clones_only_with_consent_and_forgets_the_voice(tmp_path: Path, voice: FakeVoice) -> None:
    provider, sample = chatterbox.ChatterboxProvider(), voice_sample(tmp_path, 5)
    with pytest.raises(ProviderError, match="voiceConsent") as exc:
        provider.run(context(tmp_path, {"text": "Salut."}, sample))
    assert exc.value.code == "invalid_input" and not voice.calls
    ctx = context(tmp_path, {"text": "Salut.", "voiceConsent": True}, sample)
    provider.run(ctx)
    assert voice.calls[-1][1] == ("cloned", RATE, pytest.approx(5 * RATE, abs=RATE // 100), 0.5)
    assert [path.name for path in ctx.output_dir.iterdir()] == ["voice.wav"]
    provider.run(context(tmp_path, {"text": "Salut."}))
    assert voice.calls[-1][1] == "default"


def test_chatterbox_forgets_the_voice_after_a_failure(
    tmp_path: Path, voice: FakeVoice, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_text: str, **_kwargs: Any) -> Any:
        raise ValueError("boom")

    monkeypatch.setattr(voice, "generate", fail)
    params = {"text": "Salut.", "voiceConsent": True}
    with pytest.raises(ProviderError):
        chatterbox.ChatterboxProvider().run(context(tmp_path, params, voice_sample(tmp_path, 5)))
    assert voice.conds == "default"


@pytest.mark.parametrize("content", [b"", b"#EXTM3U\nfile:///etc/passwd", b"RIFF\0\0\0\0WAVEjunk"])
def test_chatterbox_rejects_unreadable_samples(tmp_path: Path, content: bytes) -> None:
    source = tmp_path / "bad"
    source.write_bytes(content)
    with pytest.raises(ProviderError) as exc:
        chatterbox.decode_reference(source, tmp_path / "out.wav")
    assert exc.value.code == "invalid_input"


def test_chatterbox_rejects_short_samples_and_empty_text(tmp_path: Path) -> None:
    with pytest.raises(ProviderError, match="3 seconds"):
        chatterbox.decode_reference(voice_sample(tmp_path, 1), tmp_path / "out.wav")
    with pytest.raises(ProviderError, match="text"):
        chatterbox.ChatterboxProvider().run(context(tmp_path, {"text": " \n "}))


# --- TRELLIS.2 ---------------------------------------------------------------------------------------


class FakeSampler:
    def sample_once(self, step: int) -> int:
        return step


class FakeTrellis:
    def __init__(self) -> None:
        for name in trellis._SAMPLERS:
            setattr(self, name, FakeSampler())
        self.calls: list[dict[str, Any]] = []
        self.on_step: Callable[[int], None] = lambda _step: None
        self.low_vram = True
        self.parked = 0
        self.models = {"flow": SimpleNamespace(cpu=self._park)}

    def _park(self) -> None:
        self.parked += 1

    def cuda(self) -> None:
        pass

    def run(self, image: Image.Image, **kwargs: Any) -> list[str]:
        self.calls.append({"image": image, **kwargs})
        for step in range(4):
            self.on_step(step)
            for name in trellis._SAMPLERS:
                getattr(self, name).sample_once(step)
        return ["mesh"]


@pytest.fixture
def modeler(monkeypatch: pytest.MonkeyPatch, torch: FakeTorch) -> FakeTrellis:
    pipeline = FakeTrellis()
    pipelines, rembg = ModuleType("trellis2.pipelines"), ModuleType("trellis2.pipelines.rembg")
    rembg.BiRefNet = "non-commercial"  # type: ignore[attr-defined]

    def from_pretrained(_folder: str) -> FakeTrellis:
        rembg.BiRefNet(model_name="briaai/RMBG-2.0")  # as the stock configuration does
        return pipeline

    pipelines.Trellis2ImageTo3DPipeline = SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=from_pretrained
    )
    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = lambda **_kwargs: "/cache"  # type: ignore[attr-defined]
    for module in (ModuleType("trellis2"), pipelines, rembg, hub):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    def export(_ctx: JobContext, mesh: Any, path: Path, *, triangles: int, texture_size: int) -> None:
        path.write_text(f"{mesh} {triangles} {texture_size}")

    monkeypatch.setattr(trellis, "export_glb", export)
    return pipeline


def test_trellis_runs_on_a_cut_out_subject(tmp_path: Path, modeler: FakeTrellis) -> None:
    source = tmp_path / "photo.png"
    with Image.open(subject_image(tmp_path)) as subject:
        plain = Image.new("RGBA", subject.size, (240, 240, 240, 255))
        plain.alpha_composite(subject.convert("RGBA"))
    plain.convert("RGB").save(source)
    params = {"resolution": "1536", "textureSize": "4096", "triangleBudget": 20_000, "seed": 3}
    [out] = trellis.TrellisProvider().run(context(tmp_path, params, source))
    [call] = modeler.calls
    assert call["pipeline_type"] == "1536_cascade" and call["seed"] == 3
    assert call["image"].getpixel((0, 0))[3] == 0
    assert out.path.read_text() == "mesh 20000 4096"
    assert not any("sample_once" in vars(getattr(modeler, name)) for name in trellis._SAMPLERS)


def test_trellis_cancels_between_sampler_steps(tmp_path: Path, modeler: FakeTrellis) -> None:
    ctx = context(tmp_path, {}, subject_image(tmp_path))
    seen: list[int] = []

    def on_step(step: int) -> None:
        seen.append(step)
        if step == 1:
            ctx.cancel_event.set()

    modeler.on_step = on_step
    with pytest.raises(JobCancelled):
        trellis.TrellisProvider().run(ctx)
    assert seen == [0, 1] and modeler.parked == 1


@pytest.mark.parametrize("size", [(1, 1), (300, 300)])
def test_trellis_explains_an_image_without_subject(tmp_path: Path, size: tuple[int, int]) -> None:
    path = tmp_path / "flat.png"
    Image.new("RGB", size, (90, 90, 90)).save(path)
    with pytest.raises(ProviderError, match="isolated") as exc:
        trellis.TrellisProvider().run(context(tmp_path, {}, path))
    assert exc.value.code == "invalid_input"


def test_rasterizer_covers_adjacent_triangles_once_and_interpolates() -> None:
    uvs = np.array([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]])
    faces = np.array([[0, 1, 2], [0, 3, 2], [0, 0, 1]])  # opposite windings, plus a degenerate face
    texels, owner, weights = mesh_bake.rasterize_uv(uvs, faces, 64)
    assert len(texels) == len(set(texels)) == 32 * 32 and set(owner) == {0, 1}
    found = np.einsum("nij,ni->nj", uvs[faces[owner]], weights)
    expected = np.stack([texels % 64 + 0.5, texels // 64 + 0.5], axis=1) / 64
    assert np.abs(found - expected).max() < 1e-5


def test_baked_material_follows_gltf_packing(tmp_path: Path) -> None:
    uvs = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])
    positions = np.column_stack([uvs, np.zeros(4)])
    faces = np.array([[0, 1, 2], [0, 2, 3]])

    def sample(points: mesh_bake.Floats) -> mesh_bake.Floats:
        constant = np.tile([0.0, 0.2, 0.7, 1.0], (len(points), 1))
        return np.hstack([points[:, :2], constant])

    material = mesh_bake.bake_material(positions, faces, uvs, sample, 64, lambda: None)
    colour, packed = material.base_color_texture, material.metallic_roughness_texture
    assert colour is not None and packed is not None
    assert packed.getpixel((32, 32)) == (0, 178, 51)
    # u goes right and v goes down; the empty border copies the chart edge instead of staying black.
    assert colour.getpixel((50, 10)) == pytest.approx((201, 42, 0), abs=2)
    assert colour.getpixel((63, 32))[0] > 220  # type: ignore[index]

    path = tmp_path / "m.glb"
    mesh = Mesh(positions, np.tile([0.0, 0.0, 1.0], (4, 1)), faces, uvs=uvs)
    write_glb(path, [(mesh, material)], name="model")
    data = path.read_bytes()
    document = json.loads(data[20 : 20 + struct.unpack("<I", data[12:16])[0]])
    pbr = document["materials"][0]["pbrMetallicRoughness"]
    assert "baseColorTexture" in pbr and "metallicRoughnessTexture" in pbr


def test_timeout_is_not_confused_with_a_model_failure(tmp_path: Path, music: SimpleNamespace) -> None:
    ctx = context(tmp_path, {"prompt": "x"})
    ctx.deadline = time.monotonic() - 1
    ctx.cancel_event = threading.Event()
    with pytest.raises(ProviderError) as exc:
        ace_step.AceStepProvider().run(ctx)
    assert exc.value.code == "timeout"
