"""Common provider interface. Every model or tool is isolated behind one of these adapters."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Stage = Literal["preparing", "processing", "uploading", "finalizing"]
ErrorCode = Literal["invalid_input", "model_error", "timeout", "worker_error", "no_output"]


class ProviderError(Exception):
    """Normalized failure. `retryable` tells the API whether another attempt may succeed."""

    def __init__(self, code: ErrorCode, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.code: ErrorCode = code
        self.retryable = retryable


class JobCancelled(Exception):
    """Raised by `JobContext.check()` once the user asked to cancel the job."""


@dataclass
class JobContext:
    """Execution context handed to providers. Providers must call `check()` between steps."""

    job_id: str
    params: dict[str, Any]
    inputs: list[Path]
    output_dir: Path
    deadline: float
    cancel_event: threading.Event = field(default_factory=threading.Event)
    stage: Stage = "preparing"

    def set_stage(self, stage: Stage) -> None:
        self.stage = stage

    def check(self) -> None:
        if self.cancel_event.is_set():
            raise JobCancelled()
        if time.monotonic() > self.deadline:
            raise ProviderError("timeout", "Job exceeded its time limit", retryable=False)


@dataclass(frozen=True)
class ProviderOutput:
    path: Path
    filename: str


class Provider(ABC):
    """A model adapter. `model_id`/`version` must match the API catalog entry exactly."""

    model_id: str
    version: str
    kind: Literal["algorithmic", "ai"]

    @abstractmethod
    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Re-validates parameters (defense in depth; the API validated them first)."""

    @abstractmethod
    def run(self, ctx: JobContext) -> list[ProviderOutput]:
        """Executes the job and returns files written under `ctx.output_dir`."""
