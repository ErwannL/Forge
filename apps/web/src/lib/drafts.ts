import type { AssetDto, ModelDto } from '@forge/shared';
import { acceptsAsset } from './inputs.js';
import { defaultValues, type Values, withNewSeed } from './params.js';

/** What the user has prepared for one model; kept while they visit other models. */
export interface Draft {
  values: Values;
  /** null until the user picks something here: the last source used elsewhere is then offered. */
  inputIds: string[] | null;
  /** When locked, the seed is reused; otherwise a new one is drawn after each generation. */
  seedLocked: boolean;
}

export function createDraft(m: ModelDto): Draft {
  return { values: withNewSeed(m, defaultValues(m)), inputIds: null, seedLocked: false };
}

/** Inputs to send: the user's own choice, or the last source when this model needs one. */
export function resolveInputs(
  m: ModelDto,
  draft: Draft,
  lastSource: string[],
  assets: ReadonlyMap<string, AssetDto>,
): string[] {
  const wanted = draft.inputIds ?? (m.minInputs > 0 ? lastSource : []);
  return wanted
    .filter((id) => {
      const asset = assets.get(id);
      return asset !== undefined && acceptsAsset(m, asset);
    })
    .slice(0, m.maxInputs);
}
