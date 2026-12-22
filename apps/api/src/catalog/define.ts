import type { ModelDto, ModelParamDto } from '@forge/shared';
import { z } from 'zod';

export interface CatalogModel extends ModelDto {
  paramsSchema: z.ZodType<Record<string, unknown>>;
}

export const IMAGE_INPUTS = ['image/png', 'image/jpeg', 'image/webp', 'image/gif'];

/** Shared definition of the reproducibility seed. */
export const seedParam: ModelParamDto = {
  name: 'seed',
  type: 'integer',
  label: 'Graine',
  description: 'Même graine et mêmes réglages : même résultat.',
  default: 1,
  min: 0,
  max: 2_147_483_647,
  control: 'seed',
};

function paramSchema(p: ModelParamDto): z.ZodType {
  switch (p.type) {
    case 'integer': {
      if (p.min === undefined || p.max === undefined)
        throw new Error(`Integer parameter ${p.name} needs min and max`);
      return z.number().int().min(p.min).max(p.max).default(Number(p.default));
    }
    case 'boolean':
      return z.boolean().default(p.default === true);
    case 'enum':
      return z.enum(p.options ?? []).default(String(p.default));
    case 'text': {
      if (p.maxLength === undefined) throw new Error(`Text parameter ${p.name} needs maxLength`);
      return z.string().trim().max(p.maxLength).default(String(p.default));
    }
  }
}

/** Builds a catalog entry; the strict validation schema is derived from the declared params. */
export function defineModel(m: ModelDto): CatalogModel {
  const shape = Object.fromEntries(m.params.map((p) => [p.name, paramSchema(p)]));
  const paramsSchema = z.object(shape).strict();
  for (const preset of m.presets) paramsSchema.parse(preset.params);
  return { ...m, paramsSchema };
}

/** Informational entry: listed in the catalog, rejected at submission. */
export function definePlanned(
  m: Omit<
    ModelDto,
    | 'availability'
    | 'version'
    | 'params'
    | 'presets'
    | 'costUnits'
    | 'timeoutSeconds'
    | 'minInputs'
    | 'maxInputs'
  >,
): CatalogModel {
  return defineModel({
    ...m,
    version: 'planned',
    availability: 'planned',
    params: [],
    presets: [],
    costUnits: 0,
    timeoutSeconds: 0,
    minInputs: 0,
    maxInputs: 0,
  });
}
