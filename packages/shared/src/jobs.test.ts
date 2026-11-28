import { describe, expect, it } from 'vitest';
import { JOB_STATUSES, canTransition, isTerminal } from './jobs.js';

describe('job lifecycle', () => {
  it('forbids any transition out of a terminal state', () => {
    for (const from of JOB_STATUSES.filter(isTerminal)) {
      for (const to of JOB_STATUSES) expect(canTransition(from, to)).toBe(false);
    }
  });
  it('allows the nominal path and retries', () => {
    expect(canTransition('queued', 'running')).toBe(true);
    expect(canTransition('running', 'succeeded')).toBe(true);
    expect(canTransition('running', 'queued')).toBe(true);
    expect(canTransition('queued', 'succeeded')).toBe(false);
  });
});
