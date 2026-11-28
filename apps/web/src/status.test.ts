import { describe, expect, it } from 'vitest';
import { describeJob, formatBytes } from './status.js';

const base = { cancelRequested: false, attempts: 0, error: null, stage: null } as const;

describe('describeJob', () => {
  it('uses honest stage labels and no percentage', () => {
    expect(describeJob({ ...base, status: 'running', stage: 'processing' }).label).toBe('En cours');
    expect(describeJob({ ...base, status: 'running', stage: 'finalizing' }).label).toBe(
      'Finalisation',
    );
  });
  it('explains retries and failures', () => {
    const retry = describeJob({
      ...base,
      status: 'queued',
      attempts: 1,
      error: { code: 'worker_error', message: 'oom' },
    });
    expect(retry.label).toContain('nouvelle tentative');
    expect(retry.hint).toContain('oom');
    const failed = describeJob({
      ...base,
      status: 'failed',
      error: { code: 'timeout', message: 'x' },
    });
    expect(failed.tone).toBe('danger');
    expect(failed.hint).toContain('durée maximale');
  });
  it('reports pending cancellation', () => {
    expect(describeJob({ ...base, status: 'running', cancelRequested: true }).label).toBe(
      'Annulation en cours',
    );
  });
});

describe('formatBytes', () => {
  it('formats sizes', () => {
    expect(formatBytes(512)).toBe('512 o');
    expect(formatBytes(2048)).toBe('2.0 Ko');
  });
});
