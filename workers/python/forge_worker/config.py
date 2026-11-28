"""Worker configuration from environment variables. Everything is required: no silent defaults."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from urllib.parse import urlparse


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class WorkerConfig:
    api_url: str
    token: str
    worker_id: str
    providers: list[str]
    poll_interval_seconds: float
    max_input_bytes: int
    max_image_pixels: int


def _require(env: dict[str, str], name: str) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise ConfigError(f"Missing required environment variable {name}")
    return value


def load_config(env: dict[str, str] | None = None) -> WorkerConfig:
    env = dict(os.environ) if env is None else env
    api_url = _require(env, "FORGE_API_URL").rstrip("/")
    parsed = urlparse(api_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ConfigError("FORGE_API_URL must be an http(s) URL")
    token = _require(env, "FORGE_WORKER_TOKEN")
    if len(token) < 32:
        raise ConfigError("FORGE_WORKER_TOKEN must be at least 32 characters")
    worker_id = _require(env, "FORGE_WORKER_ID")
    if not re.fullmatch(r"[A-Za-z0-9._:-]{1,100}", worker_id):
        raise ConfigError("FORGE_WORKER_ID has invalid characters")
    providers = [p.strip() for p in _require(env, "FORGE_WORKER_PROVIDERS").split(",") if p.strip()]
    try:
        poll = float(_require(env, "FORGE_WORKER_POLL_SECONDS"))
        max_bytes = int(_require(env, "FORGE_WORKER_MAX_INPUT_BYTES"))
        max_pixels = int(_require(env, "FORGE_WORKER_MAX_IMAGE_PIXELS"))
    except ValueError as exc:
        raise ConfigError(f"Invalid numeric worker setting: {exc}") from exc
    if poll <= 0 or max_bytes <= 0 or max_pixels <= 0:
        raise ConfigError("Numeric worker settings must be positive")
    return WorkerConfig(api_url, token, worker_id, providers, poll, max_bytes, max_pixels)
