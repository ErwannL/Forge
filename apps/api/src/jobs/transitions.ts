import { canTransition, type JobStatus } from '@forge/shared';
import type pg from 'pg';
import { conflict } from '../lib/errors.js';
import type { JobRow } from '../lib/mappers.js';

/** Columns a transition may patch. Whitelisted because names are interpolated into SQL. */
const PATCHABLE = new Set([
  'stage',
  'attempts',
  'worker_id',
  'lease_expires_at',
  'cancel_requested_at',
  'error_code',
  'error_message',
  'started_at',
  'finished_at',
]);

/**
 * Applies a server-controlled state transition. The UPDATE is guarded on the current status
 * so concurrent actors (worker, reaper, user) cannot both win. Every transition is journaled.
 */
export async function transition(
  c: pg.PoolClient,
  job: Pick<JobRow, 'id' | 'status'>,
  to: JobStatus,
  patch: Record<string, unknown>,
  detail: Record<string, unknown> = {},
): Promise<JobRow> {
  if (!canTransition(job.status, to)) {
    throw conflict('invalid_transition', `Job cannot go from ${job.status} to ${to}`);
  }
  const cols = Object.keys(patch);
  for (const col of cols) {
    if (!PATCHABLE.has(col)) throw new Error(`Column not patchable: ${col}`);
  }
  const sets = ['status = $3', ...cols.map((col, i) => `${col} = $${i + 4}`)];
  const { rows } = await c.query<JobRow>(
    `UPDATE jobs SET ${sets.join(', ')} WHERE id = $1 AND status = $2 RETURNING *`,
    [job.id, job.status, to, ...cols.map((k) => patch[k])],
  );
  const row = rows[0];
  if (!row) throw conflict('concurrent_update', 'Job state changed concurrently');
  await c.query(
    'INSERT INTO job_events (job_id, from_status, to_status, detail) VALUES ($1, $2, $3, $4)',
    [job.id, job.status, to, detail],
  );
  return row;
}

/** Refunds the job's debit once; the UNIQUE(job_id, kind) constraint makes this idempotent. */
export async function refund(
  c: pg.PoolClient,
  job: Pick<JobRow, 'id' | 'owner_id' | 'cost_units'>,
): Promise<void> {
  await c.query(
    `INSERT INTO usage_ledger (user_id, job_id, kind, units) VALUES ($1, $2, 'refund', $3)
     ON CONFLICT (job_id, kind) DO NOTHING`,
    [job.owner_id, job.id, job.cost_units],
  );
}

/** Patch that ends a job: releases the worker lease and stamps the finish time. */
export function finalPatch(extra: Record<string, unknown> = {}): Record<string, unknown> {
  return { worker_id: null, lease_expires_at: null, finished_at: new Date(), ...extra };
}
