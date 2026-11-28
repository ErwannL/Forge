import type { UsageDto } from '@forge/shared';
import type { Config } from '../config.js';
import type { DbClient } from '../db/pool.js';

/** Quota periods are UTC days. */
export function periodStart(now = new Date()): Date {
  return new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate()));
}

/** Net units consumed by jobs debited in the current period (debits minus their refunds). */
export async function getUsage(db: DbClient, config: Config, userId: string): Promise<UsageDto> {
  const start = periodStart();
  const { rows } = await db.query<{ used: string; active: string }>(
    `SELECT
       COALESCE((SELECT SUM(CASE l.kind WHEN 'debit' THEN l.units ELSE -l.units END)
         FROM usage_ledger l
         WHERE l.user_id = $1 AND l.job_id IN (SELECT job_id FROM usage_ledger
           WHERE user_id = $1 AND kind = 'debit' AND created_at >= $2)), 0) AS used,
       (SELECT COUNT(*) FROM jobs WHERE owner_id = $1 AND status IN ('queued', 'running')) AS active`,
    [userId, start],
  );
  const r = rows[0] ?? { used: '0', active: '0' };
  return {
    periodStart: start.toISOString(),
    unitsUsed: Number(r.used),
    unitsLimit: config.QUOTA_DAILY_UNITS,
    activeJobs: Number(r.active),
    activeJobsLimit: config.QUOTA_MAX_ACTIVE_JOBS,
  };
}
