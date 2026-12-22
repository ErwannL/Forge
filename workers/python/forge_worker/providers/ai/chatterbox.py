"""Chatterbox Multilingual V3, text to speech with an optional reference voice.

Checked against the archived repository (commit ab55923) and the model card on 2026-12-22. Not yet run
on a real GPU. Every clip carries the PerTh watermark that the library embeds: it is never removed.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from ..base import JobContext, Provider, ProviderError, ProviderOutput
from ..params import SEED, BoolParam, EnumParam, IntParam, TextParam
from . import audio
from .runtime import MODELS, import_heavy, inference, require_cuda, snapshot

_REQUIREMENTS = "chatterbox"
_REPO = "ResembleAI/chatterbox"
_REVISION = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"
_T3 = "t3_mtl23ls_v3.safetensors"
_FILES = ["ve.pt", _T3, "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json"]

LANGUAGES = tuple("fr en es de it pt nl pl ru ja ko zh ar da el fi he hi ms no sv sw tr".split())

#: The official demo cuts its input at 300 characters; longer text is split below that.
_MAX_CHUNK = 280
_LUFS = -16.0
_MIN_REFERENCE_S, _MAX_REFERENCE_S = 3, 20

_ABBREVIATION = re.compile(r"(?:^|\s)(?:[A-Z]|MM|Mme|Mlle|Dr|Pr|Ste?|cf|Mrs?|Ms|vs)\.$")
_SENTENCE_END = re.compile(r"(?<=[.!?…])(?:\s?[\"'»”’)\]])*\s+|(?<=[。！？])")
_SOFT_BREAK = re.compile(r"(?<=[,;:，、；：])\s*|\s+(?=[—–-]\s)")


def split_text(text: str, limit: int = _MAX_CHUNK) -> list[tuple[str, bool]]:
    """Splits text into speakable chunks of whole sentences; the flag marks the end of a paragraph.

    Short sentences are grouped, because the model keeps a more natural prosody on longer inputs.
    """
    chunks: list[tuple[str, bool]] = []
    for paragraph in re.split(r"\n\s*\n|\n", text):
        sentences = _sentences(" ".join(paragraph.split()))
        pieces = [part for sentence in sentences for part in _shorten(sentence, limit)]
        grouped: list[str] = []
        for piece in pieces:
            if grouped and len(grouped[-1]) + 1 + len(piece) <= limit:
                grouped[-1] += " " + piece
            else:
                grouped.append(piece)
        chunks += [(piece, i == len(grouped) - 1) for i, piece in enumerate(grouped)]
    return chunks


def _sentences(paragraph: str) -> list[str]:
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(paragraph):
        candidate = paragraph[start : match.end()].strip()
        if _ABBREVIATION.search(candidate):
            continue
        sentences.append(candidate)
        start = match.end()
    sentences.append(paragraph[start:].strip())
    return [sentence for sentence in sentences if re.search(r"\w", sentence)]


def _shorten(sentence: str, limit: int) -> list[str]:
    """Breaks an over-long sentence at punctuation, then between words, then anywhere."""
    if len(sentence) <= limit:
        return [sentence]
    breaks = [m.end() for m in _SOFT_BREAK.finditer(sentence) if limit // 4 <= m.end() <= limit]
    cut = breaks[-1] if breaks else sentence.rfind(" ", 1, limit)
    if cut <= 0:
        cut = limit
    return [sentence[:cut].strip(), *_shorten(sentence[cut:].strip(), limit)]


def _demuxer(path: Path) -> str:
    """Names the container from its magic bytes, so that ffmpeg never guesses on an untrusted file."""
    with path.open("rb") as file:
        head = file.read(12)
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"OggS":
        return "ogg"
    if head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "mp3"
    raise ProviderError("invalid_input", "The voice sample must be a WAV, MP3 or OGG file", retryable=False)


def decode_reference(source: Path, target: Path, rate: int = 24_000) -> None:
    """Decodes the untrusted voice sample to a clean mono WAV of bounded duration."""
    command = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file"]
    command += ["-f", _demuxer(source), "-i", str(source), "-map", "0:a:0", "-t", str(_MAX_REFERENCE_S + 10)]
    command += ["-ac", "1", "-ar", str(rate), "-f", "f32le", "-"]
    try:
        done = subprocess.run(command, capture_output=True, timeout=60, check=True)  # noqa: S603
    except FileNotFoundError as exc:
        raise ProviderError("worker_error", "ffmpeg is missing on this worker", retryable=False) from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ProviderError("invalid_input", "Unreadable voice sample", retryable=False) from exc
    samples = np.frombuffer(done.stdout, dtype="<f4").astype(np.float64)
    if not np.isfinite(samples).all():
        raise ProviderError("invalid_input", "Unreadable voice sample", retryable=False)
    voice = audio.trim_silence(samples, rate)[: _MAX_REFERENCE_S * rate]
    if len(voice) < _MIN_REFERENCE_S * rate:
        raise ProviderError(
            "invalid_input",
            f"The voice sample needs at least {_MIN_REFERENCE_S} seconds of speech",
            retryable=False,
        )
    audio.write_wav(target, voice / max(1.0, np.abs(voice).max()), rate)


def _load() -> Any:
    require_cuda(_REQUIREMENTS)
    library = import_heavy("chatterbox.mtl_tts", _REQUIREMENTS)
    folder = snapshot(_REPO, _REVISION, _REQUIREMENTS, allow=_FILES)
    model = library.ChatterboxMultilingualTTS.from_local(folder, "cuda", t3_model="v3")
    return model, model.conds


class ChatterboxProvider(Provider):
    model_id = "resemble/chatterbox-multilingual"
    version = "3.0.0"
    kind = "ai"
    min_inputs = 0
    max_inputs = 1
    params = (
        TextParam("text", "", 5000),
        EnumParam("language", "fr", LANGUAGES),
        BoolParam("voiceConsent", False),
        IntParam("exaggeration", 50, 25, 200),
        IntParam("cfgWeight", 50, 0, 100),
        IntParam("pauseMs", 350, 0, 2000),
        IntParam("temperature", 80, 30, 150),
        SEED,
    )

    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        params = self.validate_params(ctx.params)
        self.check_inputs(ctx)
        chunks = split_text(params["text"])
        if not chunks:
            raise ProviderError("invalid_input", "Write the text to speak", retryable=False)
        reference: Path | None = None
        if ctx.inputs:
            if not params["voiceConsent"]:
                raise ProviderError(
                    "invalid_input",
                    "Confirm that you have the right to use this voice (voiceConsent)",
                    retryable=False,
                )
            reference = ctx.output_dir / "reference.wav"
            decode_reference(ctx.inputs[0], reference)

        torch = require_cuda(_REQUIREMENTS)
        with inference(self.model_id):
            model, default_voice = MODELS.get(_REPO, _load)
            ctx.check()
            ctx.set_stage("processing")
            try:
                if reference is None:
                    model.conds = default_voice
                else:
                    model.prepare_conditionals(str(reference), exaggeration=params["exaggeration"] / 100)
                speech = self._speak(ctx, torch, model, chunks, params)
            finally:
                # The model object outlives the job: never let one user's voice leak into the next one.
                model.conds = default_voice
                if reference is not None:
                    reference.unlink()
        path = ctx.output_dir / "voice.wav"
        audio.write_wav(path, speech, int(model.sr))
        return [ProviderOutput(path=path, filename="voice.wav")]

    @staticmethod
    def _speak(
        ctx: JobContext, torch: Any, model: Any, chunks: list[tuple[str, bool]], params: dict[str, Any]
    ) -> audio.Samples:
        rate = int(model.sr)
        torch.manual_seed(params["seed"])
        parts: list[audio.Samples] = []
        for index, (text, ends_paragraph) in enumerate(chunks):
            ctx.check()
            wav = model.generate(
                text,
                language_id=params["language"],
                exaggeration=params["exaggeration"] / 100,
                cfg_weight=params["cfgWeight"] / 100,
                temperature=params["temperature"] / 100,
            )
            clip = np.asarray(wav.squeeze(0).cpu().numpy(), dtype=np.float64)
            parts.append(audio.fade_edges(audio.trim_silence(clip, rate), rate))
            if index < len(chunks) - 1:
                pause_ms = params["pauseMs"] * (2 if ends_paragraph else 1)
                parts.append(np.zeros(rate * pause_ms // 1000))
        speech = np.concatenate(parts)
        if not np.isfinite(speech).all() or not np.abs(speech).max(initial=0.0) > 1e-4:
            raise ProviderError("model_error", "The model produced a silent or invalid clip", retryable=False)
        # One constant gain: it does not alter the embedded watermark.
        return audio.normalize(speech[:, None], rate, lufs=_LUFS)[:, 0]
