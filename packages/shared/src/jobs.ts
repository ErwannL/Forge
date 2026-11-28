/**
 * Job lifecycle shared by the API, the web client and (by documentation) the workers.
 *
 *   queued ──claim──▶ running ──complete──▶ succeeded
 *     │                 │ ├──fail (final)──▶ failed
 *     │                 │ └──fail (retryable, attempts left) / lease expired──▶ queued
 *     └──cancel──▶ cancelled ◀──cancel ack / cancel during run──┘
 */
export const JOB_STATUSES = ['queued', 'running', 'succeeded', 'failed', 'cancelled'] as const;
export type JobStatus = (typeof JOB_STATUSES)[number];

export const TERMINAL_STATUSES: readonly JobStatus[] = ['succeeded', 'failed', 'cancelled'];

const ALLOWED: Record<JobStatus, readonly JobStatus[]> = {
  queued: ['running', 'cancelled', 'failed'],
  running: ['succeeded', 'failed', 'cancelled', 'queued'],
  succeeded: [],
  failed: [],
  cancelled: [],
};

export function isTerminal(status: JobStatus): boolean {
  return TERMINAL_STATUSES.includes(status);
}

export function canTransition(from: JobStatus, to: JobStatus): boolean {
  return ALLOWED[from].includes(to);
}

/** Coarse, honest stages reported by workers. Never a percentage unless the worker measures it. */
export const JOB_STAGES = ['preparing', 'processing', 'uploading', 'finalizing'] as const;
export type JobStage = (typeof JOB_STAGES)[number];

/** Normalized error codes exposed to clients. */
export const JOB_ERROR_CODES = [
  'invalid_input',
  'model_error',
  'timeout',
  'lease_expired',
  'worker_error',
  'no_output',
  'internal',
] as const;
export type JobErrorCode = (typeof JOB_ERROR_CODES)[number];
