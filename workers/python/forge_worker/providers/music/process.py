"""Cancellable subprocesses for FluidSynth and FFmpeg."""

from __future__ import annotations

import os
import shutil
import subprocess  # noqa: S404
from collections.abc import Callable, Sequence
from pathlib import Path

from ..base import ProviderError

SOUNDFONT_ENV = "FORGE_SOUNDFONT"
SOUNDFONTS = (
    "/usr/share/sounds/sf3/MuseScore_General_Full.sf3",
    "/usr/share/sounds/sf3/MuseScore_General.sf3",
    "/usr/share/sounds/sf2/MuseScore_General.sf2",
    "/usr/local/share/soundfonts/MuseScore_General_Full.sf3",
    "/usr/local/share/soundfonts/MuseScore_General.sf3",
)


def find_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise ProviderError("worker_error", f"{name} is not installed on this worker", retryable=False)
    return path


def find_soundfont() -> Path:
    """FORGE_SOUNDFONT wins; a wrong value is reported instead of silently falling back."""
    configured = os.environ.get(SOUNDFONT_ENV)
    if configured:
        if Path(configured).is_file():
            return Path(configured)
        raise ProviderError(
            "worker_error", f"{SOUNDFONT_ENV} does not point to an existing file", retryable=False
        )
    for candidate in SOUNDFONTS:
        if Path(candidate).is_file():
            return Path(candidate)
    raise ProviderError(
        "worker_error",
        f"MuseScore General SoundFont not found: install musescore-general-soundfont or set {SOUNDFONT_ENV}",
        retryable=False,
    )


def run_all(commands: Sequence[list[str]], check: Callable[[], None], *, parallel: int = 2) -> None:
    """Runs commands, at most `parallel` at once. `check` raises on cancel or timeout; children are killed."""
    pending = list(commands)
    running: list[subprocess.Popen[bytes]] = []
    try:
        while pending or running:
            while pending and len(running) < parallel:
                command = pending.pop(0)
                running.append(
                    subprocess.Popen(  # noqa: S603 - fixed argument lists, no shell
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                )
            check()
            try:
                running[0].wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                pass
            for process in [p for p in running if p.poll() is not None]:
                running.remove(process)
                if process.returncode != 0:
                    tool = Path(str(process.args[0])).name  # type: ignore[index]
                    raise ProviderError(
                        "model_error", f"{tool} failed (exit code {process.returncode})", retryable=True
                    )
    finally:
        for process in running:
            process.kill()
            process.wait()
