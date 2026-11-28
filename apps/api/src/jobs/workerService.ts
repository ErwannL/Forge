import type { JobErrorCode, JobStage } from '@forge/shared';
import type pg from 'pg';
import { storeImageAsset } from '../assets/assetService.js';
import type { Config } from '../config.js';
import type { Db } from '../db/pool.js';
import { withTransaction } from '../db/pool.js';
import { AppError, conflict, notFound } from '../lib/errors.js';
import type { AssetRow, JobRow } from '../lib/mappers.js';
import type { Storage } from '../storage/storage.js';
import { finalPatch, refund, transition } from './transitions.js';

/**
 * Worker-facing job operations. Workers never touch the database or storage directly: they go
 * through this HTTP-backed protocol, so remote GPU workers need only a worker token.
 */
export class WorkerService {
  constructor(
    private readonly db: Db,
    private readonly storage: Storage,
    private readonly config: Config,
  ) {}

  private leaseUntil(): Date {
    return new Date(Date.now() + this.config.JOB_LEASE_SECONDS * 1000);
  }

  /** Claims the oldest queued job for one of `models`. SKIP LOCKED lets workers claim concurrently. */
  async claim(workerId: string, models: string[]): Promise<JobRow | null> {
    return withTransaction(this.db, async (c) => {
      const { rows } = await c.query<JobRow>(
        `SELECT * FROM jobs WHERE status = 'queued' AND model_id = ANY($1)
          ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1`,
        [models],
      );
      const job = rows[0];
      if (!job) return null;
      return transition(
        c,
        job,
        'running',
        {
          attempts: job.attempts + 1,
          worker_id: workerId,
          lease_expires_at: this.leaseUntil(),
          started_at: new Date(),
          stage: 'preparing',
          error_code: null,
          error_message: null,
        },
        { workerId, attempt: job.attempts + 1 },
      );
    });
  }

  /** Locks a running job owned by `workerId`, or rejects with 409 if the lease was lost. */
  private async lockOwned(c: pg.PoolClient, jobId: string, workerId: string): Promise<JobRow> {
    const { rows } = await c.query<JobRow>('SELECT * FROM jobs WHERE id = $1 FOR UPDATE', [jobId]);
    const job = rows[0];
    if (!job) throw notFound('Job');
    if (job.status !== 'running' || job.worker_id !== workerId) {
      throw conflict('lease_lost', 'This worker no longer holds the job');
    }
    return job;
  }

  async heartbeat(
    jobId: string,
    workerId: string,
    stage: JobStage | null,
  ): Promise<{ cancelRequested: boolean }> {
    return withTransaction(this.db, async (c) => {
      const job = await this.lockOwned(c, jobId, workerId);
      await c.query(
        'UPDATE jobs SET lease_expires_at = $2, stage = COALESCE($3, stage) WHERE id = $1',
        [job.id, this.leaseUntil(), stage],
      );
      return { cancelRequested: job.cancel_requested_at !== null };
    });
  }

  async readInput(jobId: string, workerId: string, assetId: string): Promise<AssetRow> {
    const { rows } = await this.db.query<AssetRow>(
      `SELECT a.* FROM jobs j JOIN assets a ON a.id = $3 AND a.id = ANY(j.input_asset_ids)
        WHERE j.id = $1 AND j.status = 'running' AND j.worker_id = $2 AND a.deleted_at IS NULL`,
      [jobId, workerId, assetId],
    );
    const row = rows[0];
    if (!row) throw notFound('Input');
    return row;
  }

  async addOutput(
    jobId: string,
    workerId: string,
    data: Buffer,
    filename: string | undefined,
  ): Promise<AssetRow> {
    return withTransaction(this.db, async (c) => {
      const job = await this.lockOwned(c, jobId, workerId);
      return storeImageAsset(c, this.storage, this.config, {
        projectId: job.project_id,
        ownerId: job.owner_id,
        kind: 'output',
        data,
        originalName: filename,
        sourceJobId: job.id,
        parentAssetId: job.input_asset_ids[0] ?? null,
        externalRef: job.external_ref,
      });
    });
  }

  async complete(
    jobId: string,
    workerId: string,
    metrics: Record<string, unknown>,
  ): Promise<JobRow> {
    return withTransaction(this.db, async (c) => {
      const job = await this.lockOwned(c, jobId, workerId);
      const out = await c.query(
        `SELECT 1 FROM assets WHERE source_job_id = $1 AND kind = 'output' AND deleted_at IS NULL`,
        [job.id],
      );
      if (out.rowCount === 0)
        throw new AppError(409, 'no_output', 'Cannot complete a job without outputs');
      return transition(c, job, 'succeeded', finalPatch({ stage: null }), { workerId, metrics });
    });
  }

  /** Records a failure. Retryable failures re-queue the job while attempts remain. */
  async fail(
    jobId: string,
    workerId: string,
    error: { code: JobErrorCode; message: string; retryable: boolean },
  ): Promise<JobRow> {
    return withTransaction(this.db, async (c) => {
      const job = await this.lockOwned(c, jobId, workerId);
      return this.failLocked(c, job, error.code, error.message.slice(0, 1000), error.retryable, {
        workerId,
      });
    });
  }

  /** Worker acknowledges a cancel request after stopping its work. */
  async acknowledgeCancel(jobId: string, workerId: string): Promise<JobRow> {
    return withTransaction(this.db, async (c) => {
      const job = await this.lockOwned(c, jobId, workerId);
      if (!job.cancel_requested_at)
        throw conflict('no_cancel_request', 'Job has no pending cancel request');
      return this.cancelLocked(c, job, { workerId });
    });
  }

  private async cancelLocked(
    c: pg.PoolClient,
    job: JobRow,
    detail: Record<string, unknown>,
  ): Promise<JobRow> {
    await discardOutputs(c, job.id);
    const done = await transition(c, job, 'cancelled', finalPatch({ stage: null }), detail);
    await refund(c, done);
    return done;
  }

  private async failLocked(
    c: pg.PoolClient,
    job: JobRow,
    code: JobErrorCode,
    message: string,
    retryable: boolean,
    detail: Record<string, unknown>,
  ): Promise<JobRow> {
    await discardOutputs(c, job.id);
    if (retryable && job.attempts < job.max_attempts && !job.cancel_requested_at) {
      return transition(
        c,
        job,
        'queued',
        {
          worker_id: null,
          lease_expires_at: null,
          stage: null,
          error_code: code,
          error_message: message,
        },
        { ...detail, retry: true, code },
      );
    }
    const done = await transition(
      c,
      job,
      'failed',
      finalPatch({ stage: null, error_code: code, error_message: message }),
      { ...detail, code },
    );
    await refund(c, done);
    return done;
  }

  /**
   * Recovers stuck jobs: expired leases (worker crashed or vanished) and jobs exceeding their
   * model's hard timeout. Returns the number of jobs handled.
   */
  async reap(): Promise<number> {
    return withTransaction(this.db, async (c) => {
      const { rows } = await c.query<JobRow>(
        `SELECT * FROM jobs WHERE status = 'running'
           AND (lease_expires_at < now() OR started_at + make_interval(secs => timeout_seconds) < now())
         FOR UPDATE SKIP LOCKED LIMIT 100`,
      );
      const now = Date.now();
      for (const job of rows) {
        const timedOut =
          job.started_at !== null && job.started_at.getTime() + job.timeout_seconds * 1000 < now;
        if (job.cancel_requested_at) {
          await this.cancelLocked(c, job, { by: 'reaper' });
        } else if (timedOut) {
          await this.failLocked(c, job, 'timeout', 'Job exceeded its time limit', false, {
            by: 'reaper',
          });
        } else {
          await this.failLocked(c, job, 'lease_expired', 'Worker stopped responding', true, {
            by: 'reaper',
          });
        }
      }
      return rows.length;
    });
  }
}

/** Soft-deletes outputs from an attempt that did not succeed so they never surface as results. */
async function discardOutputs(c: pg.PoolClient, jobId: string): Promise<void> {
  await c.query(
    `UPDATE assets SET deleted_at = now() WHERE source_job_id = $1 AND kind = 'output' AND deleted_at IS NULL`,
    [jobId],
  );
}
