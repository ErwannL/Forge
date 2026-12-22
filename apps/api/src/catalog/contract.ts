import { fileURLToPath } from 'node:url';
import { CATALOG } from './catalog.js';

/** Committed snapshot that the Python worker tests compare their providers against. */
export const CONTRACT_PATH = fileURLToPath(
  new URL('../../../../contracts/catalog.json', import.meta.url),
);

export function catalogContract(): string {
  const models = CATALOG.filter((m) => m.availability !== 'planned').map((m) => ({
    id: m.id,
    version: m.version,
    kind: m.kind,
    minInputs: m.minInputs,
    maxInputs: m.maxInputs,
    params: m.params.map(({ name, type, default: value, min, max, options, maxLength }) => ({
      name,
      type,
      default: value,
      min,
      max,
      options,
      maxLength,
    })),
  }));
  return JSON.stringify(models, null, 2) + '\n';
}
