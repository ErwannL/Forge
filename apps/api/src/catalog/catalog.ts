import type { ModelDto } from '@forge/shared';
import type { CatalogModel } from './define.js';
import { aiModels } from './models/ai.js';
import { image3dModels } from './models/image3d.js';
import { musicModels } from './models/music.js';
import { pixelateModels } from './models/pixelate.js';
import { sfxModels } from './models/sfx.js';
import { spriteAnimateModels } from './models/spriteAnimate.js';
import { spriteDirectionsModels } from './models/spriteDirections.js';
import { textureModels } from './models/texture.js';
import { tilesetModels } from './models/tileset.js';
import { voxelizeModels } from './models/voxelize.js';

/**
 * Model catalog. The API is the source of truth for which models exist and which parameters
 * they accept; workers advertise the model ids they can execute when claiming jobs.
 * Only `available`/`experimental` models can be submitted.
 */
export const CATALOG: readonly CatalogModel[] = [
  ...pixelateModels,
  ...spriteAnimateModels,
  ...spriteDirectionsModels,
  ...tilesetModels,
  ...textureModels,
  ...image3dModels,
  ...voxelizeModels,
  ...musicModels,
  ...sfxModels,
  ...aiModels,
];

export function findModel(id: string): CatalogModel | undefined {
  return CATALOG.find((m) => m.id === id);
}

export function toModelDto(m: CatalogModel): ModelDto {
  const { paramsSchema, ...dto } = m;
  return dto;
}
