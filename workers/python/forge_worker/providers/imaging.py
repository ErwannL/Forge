"""Shared helpers for providers that read user images."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from .base import ProviderError


def load_rgba(path: Path) -> Image.Image:
    """Opens an untrusted image as RGBA, honouring EXIF orientation. First frame for animations."""
    try:
        with Image.open(path) as src:
            src.load()
            return ImageOps.exif_transpose(src).convert("RGBA")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ProviderError("invalid_input", f"Unreadable image: {exc}", retryable=False) from exc
