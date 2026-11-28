"""Entry point: `python -m forge_worker`."""

from __future__ import annotations

import json
import logging
import signal
import sys
import threading

from PIL import Image

from .client import HttpWorkerApi
from .config import ConfigError, load_config
from .providers import build_registry
from .runner import Runner


class JsonFormatter(logging.Formatter):
    """Structured logs. Secrets are never passed to the logger."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {"level": record.levelname.lower(), "msg": record.getMessage(), "logger": record.name}
        job_id = getattr(record, "job_id", None)
        if job_id:
            entry["jobId"] = job_id
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def main() -> int:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    try:
        config = load_config()
        providers = build_registry(config.providers)
    except (ConfigError, ValueError) as exc:
        logging.getLogger("forge_worker").error(str(exc))
        return 2
    # Guard against decompression bombs in untrusted inputs.
    Image.MAX_IMAGE_PIXELS = config.max_image_pixels
    api = HttpWorkerApi(config.api_url, config.token, config.worker_id)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    logging.getLogger("forge_worker").info("worker started with providers %s", sorted(providers))
    Runner(api, providers, config.max_input_bytes).loop(config.poll_interval_seconds, stop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
