import { readFile } from 'node:fs/promises';
import { describe, expect, it } from 'vitest';
import { CATALOG } from '../src/catalog/catalog.js';
import { catalogContract, CONTRACT_PATH } from '../src/catalog/contract.js';

describe('catalog', () => {
  it('matches the committed worker contract (run `pnpm --filter @forge/api catalog:export`)', async () => {
    expect(catalogContract()).toBe(await readFile(CONTRACT_PATH, 'utf8'));
  });

  it('has unique ids, valid defaults and labelled options', () => {
    expect(new Set(CATALOG.map((m) => m.id)).size).toBe(CATALOG.length);
    for (const m of CATALOG) {
      const parsed = m.paramsSchema.parse({});
      for (const p of m.params) {
        expect(parsed[p.name], `${m.id}.${p.name}`).toEqual(p.default);
        if (p.type === 'enum') expect(p.options).toContain(p.default);
        if (p.optionLabels) expect(p.optionLabels).toHaveLength(p.options?.length ?? -1);
      }
    }
  });
});
