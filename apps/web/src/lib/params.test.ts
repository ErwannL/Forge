import type { ModelDto, ModelParamDto } from '@forge/shared';
import { describe, expect, it } from 'vitest';
import { makeModel, seed } from '../testing/fixtures.js';
import {
  applyPreset,
  defaultValues,
  displayValue,
  fitValues,
  isDefault,
  matchesPreset,
  parseInteger,
  resetValues,
  rollSeed,
  summarize,
  withNewSeed,
} from './params.js';

const model: ModelDto = makeModel();
const size = model.params.find((p) => p.name === 'size') as ModelParamDto;

describe('defaults and presets', () => {
  it('starts from catalog defaults', () => {
    expect(defaultValues(model)).toEqual({
      size: 64,
      palette: 'auto',
      outline: false,
      title: '',
      seed: 1,
    });
  });

  it('fills what a preset omits with defaults, but keeps the seed and typed text', () => {
    const current = { ...defaultValues(model), outline: true, title: 'Héros', seed: 42 };
    const next = applyPreset(model, { name: 'Rétro', params: { size: 32 } }, current);
    expect(next).toEqual({ size: 32, palette: 'auto', outline: false, title: 'Héros', seed: 42 });
    expect(matchesPreset(model, { name: 'Rétro', params: { size: 32 } }, next)).toBe(true);
    expect(matchesPreset(model, { name: 'Autre', params: {} }, next)).toBe(false);
  });

  it('resets everything except the seed', () => {
    const changed = { ...defaultValues(model), size: 12, title: 'x', seed: 9 };
    expect(isDefault(model, changed)).toBe(false);
    expect(resetValues(model, changed)).toEqual({ ...defaultValues(model), seed: 9 });
    expect(isDefault(model, resetValues(model, changed))).toBe(true);
  });
});

describe('seed', () => {
  it('always draws a different whole number inside the bounds', () => {
    const tiny = { ...seed, min: 3, max: 4 };
    for (let i = 0; i < 50; i++) {
      expect(rollSeed(tiny, 3)).toBe(4);
      const n = rollSeed(seed);
      expect(Number.isInteger(n) && n >= 0 && n <= 999_999).toBe(true);
    }
  });
  it('leaves a model without seed untouched', () => {
    const values = { size: 1 };
    expect(withNewSeed({ ...model, params: [size] }, values)).toBe(values);
  });
});

describe('parseInteger', () => {
  it('reads, rounds and clamps typed numbers', () => {
    expect(parseInteger(size, ' 1 00 ')).toBe(100);
    expect(parseInteger(size, '20,6')).toBe(21);
    expect(parseInteger(size, '9999')).toBe(256);
    expect(parseInteger(size, '-5')).toBe(8);
    expect(parseInteger(size, '')).toBeNull();
    expect(parseInteger(size, 'abc')).toBeNull();
  });
});

describe('fitValues', () => {
  it('repairs parameters stored by an older model version', () => {
    const old = { size: 1000, palette: 'gone', outline: 'yes', seed: 5, removed: true };
    expect(fitValues(model, old)).toEqual({
      size: 256,
      palette: 'auto',
      outline: false,
      title: '',
      seed: 5,
    });
  });
});

describe('summary', () => {
  it('uses labels, and lists what the user changed first', () => {
    const items = summarize(model, { size: 64, palette: 'gb', outline: true, seed: 12345, x: 1 });
    expect(items.map((i) => `${i.label} ${i.value}`)).toEqual([
      'Palette Console portable',
      'Contour oui',
      'Graine 12345',
      'Taille 64',
    ]);
    expect(displayValue(size, 64)).toBe('64');
  });
});
