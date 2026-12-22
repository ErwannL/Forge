"""Shared runtime of the GPU providers: lazy imports, device choice, VRAM management, error mapping.

One worker process runs one job at a time, so nothing here needs a lock. Weights are fetched by
huggingface_hub, which honours the standard HF_HOME, HF_TOKEN and HF_HUB_OFFLINE variables.
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any

from ..base import JobCancelled, JobContext, ProviderError

log = logging.getLogger("forge_worker.ai")

_GIB = 1024**3


def import_heavy(module: str, requirements: str) -> Any:
    """Imports a GPU library, or explains which requirements file this worker is missing."""
    try:
        return import_module(module)
    except ImportError as exc:
        log.exception("cannot import %s", module)
        raise ProviderError(
            "worker_error",
            f"This worker cannot import '{module}'; install requirements-gpu/{requirements}.txt",
            retryable=False,
        ) from exc


def require_cuda(requirements: str) -> Any:
    """Returns the torch module once a CUDA device is confirmed. There is no silent CPU fallback."""
    torch = import_heavy("torch", requirements)
    if not torch.cuda.is_available():
        raise ProviderError("worker_error", "This model needs an NVIDIA GPU with CUDA", retryable=False)
    return torch


def pick_dtype(torch: Any) -> Any:
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def total_vram_gib() -> float:
    torch = import_module("torch")
    return float(torch.cuda.get_device_properties(0).total_memory) / _GIB


def snapshot(repo: str, revision: str, requirements: str, *, allow: list[str] | None = None) -> Path:
    """Downloads (or finds in the cache) one pinned revision of a model repository."""
    hub = import_heavy("huggingface_hub", requirements)
    return Path(hub.snapshot_download(repo_id=repo, revision=revision, allow_patterns=allow))


class ModelSlot:
    """Keeps the last model loaded between jobs. Loading another one evicts it first."""

    def __init__(self) -> None:
        self._key: str | None = None
        self._model: Any = None

    def get(self, key: str, load: Callable[[], Any]) -> Any:
        if self._key == key:
            return self._model
        self.release()
        log.info("loading %s", key)
        try:
            self._model = load()
        except ProviderError:
            raise
        except Exception as exc:
            if is_out_of_memory(exc):
                raise
            log.exception("loading %s failed", key)
            # Hub messages may hold URLs or local paths: the details stay in the worker log.
            raise ProviderError(
                "worker_error",
                f"Could not load {key} ({type(exc).__name__}); see the worker log and docs/gpu-worker.md",
                retryable=False,
            ) from exc
        self._key = key
        return self._model

    def release(self) -> None:
        self._key = None
        self._model = None
        gc.collect()
        torch = import_module("torch")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


#: The single model held in VRAM by this process.
MODELS = ModelSlot()


def is_out_of_memory(exc: BaseException) -> bool:
    """torch and the CUDA extensions all raise RuntimeError subclasses for exhausted memory."""
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


@contextmanager
def inference(model_id: str) -> Iterator[None]:
    """Maps failures of third-party code to normalized errors. Memory exhaustion is never retried."""
    try:
        yield
    except (ProviderError, JobCancelled):
        raise
    except Exception as exc:
        if is_out_of_memory(exc):
            MODELS.release()
            raise ProviderError(
                "model_error",
                "Not enough GPU memory for these settings; lower the size or duration",
                retryable=False,
            ) from None
        log.exception("%s failed", model_id)
        raise ProviderError(
            "model_error", f"{model_id} failed: {type(exc).__name__}", retryable=False
        ) from exc


def place_diffusers(pipe: Any, *, full_vram_gib: float) -> Any:
    """Puts the whole pipeline on the GPU when it fits, otherwise swaps its parts in and out."""
    if total_vram_gib() >= full_vram_gib:
        pipe.to("cuda")
    else:
        pipe.enable_model_cpu_offload()
    return pipe


def run_diffusers(ctx: JobContext, pipe: Any, **kwargs: Any) -> Any:
    """Calls a diffusers pipeline, checking for cancellation and timeout after every denoising step."""

    def on_step(_pipe: Any, _step: int, _timestep: Any, tensors: dict[str, Any]) -> dict[str, Any]:
        ctx.check()
        return tensors

    try:
        return pipe(callback_on_step_end=on_step, **kwargs)
    except BaseException:
        # An interrupted call skips the pipeline's own cleanup and would leave a part in VRAM.
        pipe.maybe_free_model_hooks()
        raise
