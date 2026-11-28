"""HTTP client for the internal worker protocol (docs/worker-protocol.md). Standard library only."""

from __future__ import annotations

import json
import secrets
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote, urlencode


class ApiError(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"API returned {status}: {body[:300]}")
        self.status = status


@dataclass(frozen=True)
class ClaimedJob:
    id: str
    model_id: str
    model_version: str
    params: dict[str, Any]
    input_asset_ids: list[str]
    attempt: int
    timeout_seconds: int
    lease_seconds: int


class WorkerApi(Protocol):
    """Interface used by the runner; implemented over HTTP here and by fakes in tests."""

    def claim(self, models: list[str]) -> ClaimedJob | None: ...
    def heartbeat(self, job_id: str, stage: str | None) -> bool: ...
    def download_input(self, job_id: str, asset_id: str, dest: Path, max_bytes: int) -> None: ...
    def upload_output(self, job_id: str, path: Path, filename: str) -> None: ...
    def complete(self, job_id: str, metrics: dict[str, Any]) -> None: ...
    def fail(self, job_id: str, code: str, message: str, retryable: bool) -> None: ...
    def acknowledge_cancel(self, job_id: str) -> None: ...


class HttpWorkerApi:
    def __init__(self, base_url: str, token: str, worker_id: str, timeout: float = 30.0) -> None:
        self._base = f"{base_url}/internal/v1/worker"
        self._token = token
        self._worker_id = worker_id
        self._timeout = timeout

    def _request(
        self, method: str, path: str, body: bytes | None = None, content_type: str | None = None
    ) -> tuple[int, bytes]:
        req = urllib.request.Request(self._base + path, data=body, method=method)  # noqa: S310 (http(s) enforced by config)
        req.add_header("Authorization", f"Bearer {self._token}")
        if content_type:
            req.add_header("Content-Type", content_type)
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as res:  # noqa: S310
                return res.status, res.read()
        except urllib.error.HTTPError as err:
            raise ApiError(err.code, err.read().decode("utf-8", "replace")) from err

    def _post_json(self, path: str, payload: dict[str, Any]) -> tuple[int, Any]:
        payload = {"workerId": self._worker_id, **payload}
        status, raw = self._request("POST", path, json.dumps(payload).encode(), "application/json")
        return status, (json.loads(raw) if raw else None)

    def claim(self, models: list[str]) -> ClaimedJob | None:
        status, data = self._post_json("/claim", {"models": models})
        if status == 204 or data is None:
            return None
        return ClaimedJob(
            id=data["id"],
            model_id=data["modelId"],
            model_version=data["modelVersion"],
            params=data["params"],
            input_asset_ids=data["inputAssetIds"],
            attempt=data["attempt"],
            timeout_seconds=data["timeoutSeconds"],
            lease_seconds=data["leaseSeconds"],
        )

    def heartbeat(self, job_id: str, stage: str | None) -> bool:
        _, data = self._post_json(f"/jobs/{quote(job_id)}/heartbeat", {"stage": stage})
        return bool(data["cancelRequested"])

    def download_input(self, job_id: str, asset_id: str, dest: Path, max_bytes: int) -> None:
        query = urlencode({"workerId": self._worker_id})
        _, raw = self._request("GET", f"/jobs/{quote(job_id)}/inputs/{quote(asset_id)}?{query}")
        if len(raw) > max_bytes:
            raise ValueError(f"Input exceeds {max_bytes} bytes")
        dest.write_bytes(raw)

    def upload_output(self, job_id: str, path: Path, filename: str) -> None:
        boundary = "forge-" + secrets.token_hex(12)
        safe_name = filename.replace('"', "_").replace("\r", "_").replace("\n", "_")
        body = b"".join(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'.encode(),
                b"Content-Type: application/octet-stream\r\n\r\n",
                path.read_bytes(),
                f"\r\n--{boundary}--\r\n".encode(),
            ]
        )
        query = urlencode({"workerId": self._worker_id})
        self._request(
            "POST",
            f"/jobs/{quote(job_id)}/outputs?{query}",
            body,
            f"multipart/form-data; boundary={boundary}",
        )

    def complete(self, job_id: str, metrics: dict[str, Any]) -> None:
        self._post_json(f"/jobs/{quote(job_id)}/complete", {"metrics": metrics})

    def fail(self, job_id: str, code: str, message: str, retryable: bool) -> None:
        self._post_json(
            f"/jobs/{quote(job_id)}/fail",
            {"error": {"code": code, "message": message, "retryable": retryable}},
        )

    def acknowledge_cancel(self, job_id: str) -> None:
        self._post_json(f"/jobs/{quote(job_id)}/cancelled", {})
