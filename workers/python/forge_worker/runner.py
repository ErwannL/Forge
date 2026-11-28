"""Job execution loop: claim → download → run provider → upload → complete, with heartbeats."""

from __future__ import annotations

import logging
import tempfile
import threading
import time
from pathlib import Path

from .client import ApiError, ClaimedJob, WorkerApi
from .providers.base import JobCancelled, JobContext, Provider, ProviderError

log = logging.getLogger("forge_worker")


class Heartbeat(threading.Thread):
    """Extends the lease periodically and surfaces cancel requests through `ctx.cancel_event`."""

    def __init__(self, api: WorkerApi, ctx: JobContext, interval: float) -> None:
        super().__init__(daemon=True)
        self._api = api
        self._ctx = ctx
        self._interval = interval
        self._stop = threading.Event()
        self.lease_lost = False

    def run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                if self._api.heartbeat(self._ctx.job_id, self._ctx.stage):
                    self._ctx.cancel_event.set()
            except ApiError as err:
                if err.status == 409:
                    # Another actor (reaper, user) finalized the job: stop working on it.
                    self.lease_lost = True
                    self._ctx.cancel_event.set()
                    return
                log.warning("heartbeat failed", extra={"job_id": self._ctx.job_id, "status": err.status})
            except OSError as err:
                log.warning("heartbeat network error: %s", err)

    def stop(self) -> None:
        self._stop.set()


class Runner:
    def __init__(self, api: WorkerApi, providers: dict[str, Provider], max_input_bytes: int) -> None:
        self._api = api
        self._providers = providers
        self._max_input_bytes = max_input_bytes

    def run_once(self) -> bool:
        """Claims and processes at most one job. Returns False when the queue was empty."""
        job = self._api.claim(sorted(self._providers))
        if job is None:
            return False
        self._process(job)
        return True

    def _process(self, job: ClaimedJob) -> None:
        provider = self._providers.get(job.model_id)
        if provider is None or provider.version != job.model_version:
            self._api.fail(
                job.id, "worker_error", "Worker does not provide this model version", retryable=True
            )
            return
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="forge-job-") as tmp:
            work = Path(tmp)
            (work / "in").mkdir()
            (work / "out").mkdir()
            ctx = JobContext(
                job_id=job.id,
                params=job.params,
                inputs=[],
                output_dir=work / "out",
                deadline=started + job.timeout_seconds,
            )
            heartbeat = Heartbeat(self._api, ctx, interval=max(1.0, job.lease_seconds / 3))
            heartbeat.start()
            try:
                for i, asset_id in enumerate(job.input_asset_ids):
                    dest = work / "in" / f"input-{i}"
                    self._api.download_input(job.id, asset_id, dest, self._max_input_bytes)
                    ctx.inputs.append(dest)
                ctx.check()
                outputs = provider.run(ctx)
                if not outputs:
                    raise ProviderError("no_output", "Provider produced no output", retryable=False)
                ctx.set_stage("uploading")
                for out in outputs:
                    ctx.check()
                    self._api.upload_output(job.id, out.path, out.filename)
                ctx.set_stage("finalizing")
                self._api.complete(job.id, {"durationMs": round((time.monotonic() - started) * 1000)})
                log.info("job succeeded", extra={"job_id": job.id})
            except JobCancelled:
                if not heartbeat.lease_lost:
                    self._api.acknowledge_cancel(job.id)
                log.info("job cancelled", extra={"job_id": job.id})
            except ProviderError as err:
                self._safe_fail(job.id, err.code, str(err), err.retryable, heartbeat)
            except ApiError as err:
                # Typically 409 lease_lost: the API already decided the job's fate.
                log.warning("API rejected job update: %s", err, extra={"job_id": job.id})
            except Exception as err:  # noqa: BLE001 - any unexpected crash must be reported, not swallowed
                log.exception("unexpected worker error", extra={"job_id": job.id})
                self._safe_fail(job.id, "worker_error", type(err).__name__, True, heartbeat)
            finally:
                heartbeat.stop()

    def _safe_fail(self, job_id: str, code: str, message: str, retryable: bool, hb: Heartbeat) -> None:
        if hb.lease_lost:
            return
        try:
            self._api.fail(job_id, code, message, retryable)
        except ApiError as err:
            log.warning("could not report failure: %s", err, extra={"job_id": job_id})

    def loop(self, poll_interval: float, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                busy = self.run_once()
            except (ApiError, OSError) as err:
                log.warning("claim failed: %s", err)
                busy = False
            if not busy:
                stop.wait(poll_interval)
