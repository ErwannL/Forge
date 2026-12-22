import { createHash } from 'node:crypto';
import type { Config } from '../config.js';
import { findModel } from '../catalog/catalog.js';
import type { Db } from '../db/pool.js';
import { withTransaction } from '../db/pool.js';
import { AppError, badRequest, conflict, notFound } from '../lib/errors.js';
import { JOB_SELECT, type JobRow } from '../lib/mappers.js';
import { getUsage } from '../quotas/quotas.js';
import { finalPatch, refund, transition } from './transitions.js';

export interface CreateJobInput {
  ownerId: string;
  projectId: string;
  modelId: string;
  params: Record<string, unknown>;
  inputAssetIds: string[];
  externalRef: string | null;
  idempotencyKey: string | null;
}

function requestHash(i: CreateJobInput): string {
  const canonical = JSON.stringify([
    i.projectId,
    i.modelId,
    i.params,
    i.inputAssetIds,
    i.externalRef,
  ]);
  return createHash('sha256').update(canonical).digest('hex');
}

export async function getJob(db: Db, ownerId: string, jobId: string): Promise<JobRow> {
  const { rows } = await db.query<JobRow>(
    `SELECT ${JOB_SELECT} FROM jobs j WHERE j.id = $1 AND j.owner_id = $2`,
    [jobId, ownerId],
  );
  const row = rows[0];
  if (!row) throw notFound('Job');
  return row;
}

/**
 * Creates a job and debits its cost atomically. Per-user serialization (advisory lock) makes
 * quota checks race-free. A repeated request with the same Idempotency-Key returns the original
 * job without a second debit; reusing the key for a different request is a conflict.
 */
export async function createJob(
  db: Db,
  config: Config,
  input: CreateJobInput,
): Promise<{ job: JobRow; replayed: boolean }> {
  const model = findModel(input.modelId);
  if (!model) throw badRequest('unknown_model', `Unknown model ${input.modelId}`);
  if (model.availability === 'planned') {
    throw badRequest('model_unavailable', `Model ${model.id} is planned and cannot be used yet`);
  }
  if (model.kind === 'ai' && config.SPENDING_KILL_SWITCH) {
    throw new AppError(503, 'spending_disabled', 'Paid inference is disabled by the kill switch');
  }
  const parsed = model.paramsSchema.safeParse(input.params);
  if (!parsed.success)
    throw badRequest('invalid_params', 'Invalid model parameters', parsed.error.issues);
  const params = parsed.data;
  const hash = requestHash({ ...input, params });

  return withTransaction(db, async (c) => {
    await c.query('SELECT pg_advisory_xact_lock(hashtext($1))', [`user:${input.ownerId}`]);

    if (input.idempotencyKey) {
      const { rows } = await c.query<JobRow>(
        `SELECT ${JOB_SELECT} FROM jobs j WHERE j.owner_id = $1 AND j.idempotency_key = $2`,
        [input.ownerId, input.idempotencyKey],
      );
      const existing = rows[0];
      if (existing) {
        if (existing.request_hash !== hash) {
          throw conflict(
            'idempotency_key_reused',
            'Idempotency-Key was used with a different request',
          );
        }
        return { job: existing, replayed: true };
      }
    }

    const project = await c.query(
      'SELECT 1 FROM projects WHERE id = $1 AND owner_id = $2 AND deleted_at IS NULL',
      [input.projectId, input.ownerId],
    );
    if (project.rowCount === 0) throw notFound('Project');

    const unique = [...new Set(input.inputAssetIds)];
    if (unique.length < model.minInputs || unique.length > model.maxInputs) {
      const expected =
        model.minInputs === model.maxInputs
          ? `exactly ${model.minInputs}`
          : `between ${model.minInputs} and ${model.maxInputs}`;
      throw badRequest('invalid_inputs', `Model expects ${expected} input asset(s)`);
    }
    const assets = await c.query<{ id: string; mime_type: string }>(
      `SELECT id, mime_type FROM assets WHERE id = ANY($1) AND project_id = $2 AND owner_id = $3 AND deleted_at IS NULL`,
      [unique, input.projectId, input.ownerId],
    );
    if (assets.rowCount !== unique.length) throw notFound('Input asset');
    for (const a of assets.rows) {
      if (!model.inputMimeTypes.includes(a.mime_type)) {
        throw badRequest('unsupported_input', `Model does not accept ${a.mime_type}`);
      }
    }

    const usage = await getUsage(c, config, input.ownerId);
    if (usage.activeJobs >= usage.activeJobsLimit) {
      throw new AppError(429, 'too_many_active_jobs', 'Too many queued or running jobs');
    }
    if (usage.unitsUsed + model.costUnits > usage.unitsLimit) {
      throw new AppError(429, 'quota_exceeded', 'Daily usage quota exceeded');
    }

    const { rows } = await c.query<JobRow>(
      `INSERT INTO jobs (project_id, owner_id, model_id, model_version, status, params, input_asset_ids,
         max_attempts, timeout_seconds, cost_units, idempotency_key, request_hash, external_ref)
       VALUES ($1,$2,$3,$4,'queued',$5,$6,$7,$8,$9,$10,$11,$12) RETURNING *`,
      [
        input.projectId,
        input.ownerId,
        model.id,
        model.version,
        params,
        unique,
        config.JOB_MAX_ATTEMPTS,
        model.timeoutSeconds,
        model.costUnits,
        input.idempotencyKey,
        hash,
        input.externalRef,
      ],
    );
    const job = rows[0] as JobRow;
    await c.query(
      `INSERT INTO usage_ledger (user_id, job_id, kind, units) VALUES ($1, $2, 'debit', $3)`,
      [input.ownerId, job.id, job.cost_units],
    );
    await c.query(
      `INSERT INTO job_events (job_id, from_status, to_status) VALUES ($1, NULL, 'queued')`,
      [job.id],
    );
    return { job: { ...job, output_asset_ids: [] }, replayed: false };
  });
}

/**
 * Cancels a job. Queued jobs are cancelled immediately and refunded. Running jobs get a cancel
 * request that the worker observes on its next heartbeat; the reaper finalizes it if the worker
 * disappears.
 */
export async function cancelJob(db: Db, ownerId: string, jobId: string): Promise<JobRow> {
  await withTransaction(db, async (c) => {
    const { rows } = await c.query<JobRow>(
      'SELECT * FROM jobs WHERE id = $1 AND owner_id = $2 FOR UPDATE',
      [jobId, ownerId],
    );
    const job = rows[0];
    if (!job) throw notFound('Job');
    if (job.status === 'queued') {
      const done = await transition(c, job, 'cancelled', finalPatch(), { by: 'user' });
      await refund(c, done);
    } else if (job.status === 'running') {
      if (!job.cancel_requested_at) {
        await c.query('UPDATE jobs SET cancel_requested_at = now() WHERE id = $1', [job.id]);
        await c.query(
          `INSERT INTO job_events (job_id, from_status, to_status, detail) VALUES ($1, 'running', 'running', $2)`,
          [job.id, { cancelRequested: true }],
        );
      }
    } else {
      throw conflict('job_finished', `Job is already ${job.status}`);
    }
  });
  return getJob(db, ownerId, jobId);
}
