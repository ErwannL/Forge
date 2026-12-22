import { describe, expect, it } from 'vitest';
import { ApiError } from '../api.js';
import { mergeJobs } from '../hooks/useProjectData.js';
import { makeJob, makeModel } from '../testing/fixtures.js';
import { describeError, isSpendingDisabled } from './errors.js';
import { formatDuration, formatName, formatWhen, isViewable } from './format.js';
import { parseStudio, pickModel, studioModels } from './studios.js';

describe('studios', () => {
  it('reads the studio from the URL and ignores unknown values', () => {
    expect(parseStudio('music')).toBe('music');
    expect(parseStudio('nope')).toBeNull();
    expect(parseStudio(null)).toBeNull();
  });
  it('prefers the model of the URL, then one that works out of the box', () => {
    const ai = makeModel({ id: 'ai', kind: 'ai', availability: 'experimental' });
    const algo = makeModel({ id: 'algo' });
    const planned = makeModel({ id: 'later', availability: 'planned' });
    const { usable, planned: later } = studioModels([ai, planned, algo], 'sprite');
    expect(usable.map((m) => m.id)).toEqual(['ai', 'algo']);
    expect(later.map((m) => m.id)).toEqual(['later']);
    expect(pickModel(usable, 'ai')?.id).toBe('ai');
    expect(pickModel(usable, 'later')?.id).toBe('algo');
    expect(pickModel([], null)).toBeUndefined();
  });
});

describe('errors', () => {
  it('translates known codes and keeps unknown messages', () => {
    const blocked = new ApiError(503, 'spending_disabled', 'Paid inference is disabled');
    expect(isSpendingDisabled(blocked)).toBe(true);
    expect(describeError(blocked)).toContain('désactivés');
    expect(describeError(new ApiError(429, 'whatever', 'slow down'))).toContain('Patientez');
    expect(describeError(new ApiError(500, 'odd', 'Panne'))).toBe('Panne');
  });
});

describe('formats', () => {
  it('names files in plain words', () => {
    expect(formatName('model/gltf-binary')).toBe('Modèle 3D GLB');
    expect(formatName('application/x-odd')).toBe('Fichier');
    expect(isViewable('audio/midi')).toBe(false);
    expect(isViewable('image/gif')).toBe(true);
  });
  it('writes durations and dates', () => {
    expect(formatDuration(3400)).toBe('3,4 s');
    expect(formatDuration(75_000)).toBe('1 min 15 s');
    const now = Date.parse('2026-01-01T12:00:00Z');
    expect(formatWhen('2026-01-01T11:59:50Z', now)).toBe('à l’instant');
    expect(formatWhen('2026-01-01T09:00:00Z', now)).toBe('il y a 3 h');
  });
});

describe('mergeJobs', () => {
  it('updates known jobs, keeps older pages and sorts by date', () => {
    const old = makeJob({ id: 'old', createdAt: '2025-12-01T00:00:00Z' });
    const running = makeJob({ id: 'new', status: 'running' });
    const merged = mergeJobs([old, running], [makeJob({ id: 'new' })]);
    expect(merged.map((j) => [j.id, j.status])).toEqual([
      ['new', 'succeeded'],
      ['old', 'succeeded'],
    ]);
  });
});
