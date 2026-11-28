"""Provider registry. Add new adapters here; the worker advertises exactly these model ids."""

from __future__ import annotations

from .base import Provider
from .pixelate import PixelateProvider


def build_registry(enabled: list[str]) -> dict[str, Provider]:
    """Instantiates the providers named in `enabled`. Unknown names are a configuration error."""
    available: dict[str, type[Provider]] = {PixelateProvider.model_id: PixelateProvider}
    unknown = [name for name in enabled if name not in available]
    if unknown:
        raise ValueError(f"Unknown providers in FORGE_WORKER_PROVIDERS: {unknown}")
    return {name: available[name]() for name in enabled}
