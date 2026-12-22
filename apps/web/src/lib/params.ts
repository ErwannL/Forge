import type { ModelDto, ModelParamDto, ModelPresetDto } from '@forge/shared';

export type ParamValue = number | boolean | string;
export type Values = Record<string, ParamValue>;

export const isSeed = (p: ModelParamDto): boolean => p.control === 'seed';
export const seedOf = (m: ModelDto): ModelParamDto | undefined => m.params.find(isSeed);

export function defaultValues(m: ModelDto): Values {
  return Object.fromEntries(m.params.map((p) => [p.name, p.default]));
}

/** Short enough to read aloud or retype, wide enough to never repeat by accident. */
const MAX_ROLLED_SEED = 999_999;

export function rollSeed(p: ModelParamDto, previous?: ParamValue): number {
  const min = p.min ?? 0;
  const max = Math.min(p.max ?? MAX_ROLLED_SEED, Math.max(MAX_ROLLED_SEED, min));
  const span = max - min + 1;
  const draw = crypto.getRandomValues(new Uint32Array(1))[0] ?? 0;
  const seed = min + (draw % span);
  return seed === previous && span > 1 ? min + ((seed - min + 1) % span) : seed;
}

export function withNewSeed(m: ModelDto, values: Values): Values {
  const seed = seedOf(m);
  return seed ? { ...values, [seed.name]: rollSeed(seed, values[seed.name]) } : values;
}

/** Reads a typed number, or returns null when it is not one. The result respects the bounds. */
export function parseInteger(p: ModelParamDto, text: string): number | null {
  const cleaned = text.replace(/\s/g, '').replace(',', '.');
  if (cleaned === '' || !Number.isFinite(Number(cleaned))) return null;
  return clamp(p, Math.round(Number(cleaned)));
}

function clamp(p: ModelParamDto, n: number): number {
  return Math.min(p.max ?? n, Math.max(p.min ?? n, n));
}

function valid(p: ModelParamDto, v: unknown): ParamValue | null {
  switch (p.type) {
    case 'integer':
      return typeof v === 'number' && Number.isFinite(v) ? clamp(p, Math.round(v)) : null;
    case 'boolean':
      return typeof v === 'boolean' ? v : null;
    case 'enum':
      return typeof v === 'string' && (p.options ?? []).includes(v) ? v : null;
    case 'text':
      return typeof v === 'string' ? v.slice(0, p.maxLength) : null;
  }
}

/**
 * Fits stored parameters to the current catalog: a job made with an older model version may hold
 * parameters that were since removed, renamed or bounded differently.
 */
export function fitValues(m: ModelDto, params: Record<string, unknown>): Values {
  return Object.fromEntries(m.params.map((p) => [p.name, valid(p, params[p.name]) ?? p.default]));
}

const isPersonal = (p: ModelParamDto) => isSeed(p) || p.type === 'text';

/** Applies a preset but keeps the seed and any typed text the preset does not set itself. */
export function applyPreset(m: ModelDto, preset: ModelPresetDto, current: Values): Values {
  const kept = m.params
    .filter((p) => isPersonal(p) && current[p.name] !== undefined)
    .map((p) => [p.name, current[p.name] as ParamValue]);
  return { ...defaultValues(m), ...Object.fromEntries(kept), ...preset.params };
}

export function matchesPreset(m: ModelDto, preset: ModelPresetDto, values: Values): boolean {
  return m.params.every((p) => {
    const wanted = preset.params[p.name];
    if (wanted === undefined && isPersonal(p)) return true;
    return values[p.name] === (wanted ?? p.default);
  });
}

/** Restores defaults without touching the seed, which has its own controls. */
export function resetValues(m: ModelDto, current: Values): Values {
  const seed = seedOf(m);
  const kept = seed && current[seed.name];
  return { ...defaultValues(m), ...(seed && kept !== undefined ? { [seed.name]: kept } : {}) };
}

export function isDefault(m: ModelDto, values: Values): boolean {
  return m.params.every((p) => isSeed(p) || values[p.name] === p.default);
}

export function optionLabel(p: ModelParamDto, option: string): string {
  return p.optionLabels?.[(p.options ?? []).indexOf(option)] ?? option;
}

export function displayValue(p: ModelParamDto, v: unknown): string {
  if (typeof v === 'boolean') return v ? 'oui' : 'non';
  if (typeof v === 'number') return isSeed(p) ? String(v) : v.toLocaleString('fr-FR');
  const text = String(v ?? '');
  if (p.type === 'enum') return optionLabel(p, text);
  return text || 'vide';
}

export interface SummaryItem {
  name: string;
  label: string;
  value: string;
  changed: boolean;
}

/** Readable settings of a job, those the user changed first. */
export function summarize(m: ModelDto, params: Record<string, unknown>): SummaryItem[] {
  const items = m.params
    .filter((p) => params[p.name] !== undefined)
    .map((p) => ({
      name: p.name,
      label: p.label,
      value: displayValue(p, params[p.name]),
      changed: isSeed(p) || params[p.name] !== p.default,
    }));
  return [...items.filter((i) => i.changed), ...items.filter((i) => !i.changed)];
}
