import type { ModelDto, ModelParamDto } from '@forge/shared';
import { z } from 'zod';

/**
 * Model catalog. The API is the source of truth for which models exist and which parameters
 * they accept; workers advertise the model ids they can execute when claiming jobs.
 * Only `available`/`experimental` models can be submitted.
 */
export interface CatalogModel extends ModelDto {
  paramsSchema: z.ZodType<Record<string, unknown>>;
}

const pixelateParams: ModelParamDto[] = [
  {
    name: 'pixelSize',
    type: 'integer',
    label: 'Taille de pixel',
    description: 'Taille d’un pixel de sortie en pixels source.',
    default: 8,
    min: 2,
    max: 64,
  },
  {
    name: 'paletteColors',
    type: 'integer',
    label: 'Couleurs',
    description: 'Nombre de couleurs de la palette quantifiée.',
    default: 16,
    min: 2,
    max: 256,
  },
  {
    name: 'outputScale',
    type: 'integer',
    label: 'Agrandissement',
    description: 'Facteur d’agrandissement (plus proche voisin) du sprite final.',
    default: 1,
    min: 1,
    max: 8,
  },
  {
    name: 'dither',
    type: 'boolean',
    label: 'Tramage',
    description: 'Active le tramage Floyd–Steinberg.',
    default: false,
  },
  {
    name: 'transparentBackground',
    type: 'boolean',
    label: 'Fond transparent',
    description: 'Rend transparents les pixels de la couleur du coin supérieur gauche.',
    default: false,
  },
];

const pixelate: CatalogModel = {
  id: 'forge/pixelate',
  version: '1.0.0',
  name: 'Pixel art (algorithmique)',
  description:
    'Convertit une image en sprite pixel art par sous-échantillonnage et quantification de palette. ' +
    'Traitement déterministe sur CPU — ce n’est PAS un modèle d’IA.',
  kind: 'algorithmic',
  availability: 'available',
  task: 'image-to-pixel-art',
  inputMimeTypes: ['image/png', 'image/jpeg', 'image/webp', 'image/gif'],
  outputMimeTypes: ['image/png'],
  params: pixelateParams,
  costUnits: 1,
  timeoutSeconds: 120,
  license: {
    code: 'Forge (code propriétaire du projet) + Pillow (MIT-CMU)',
    weights: null,
    notes: 'Aucun poids de modèle.',
  },
  paramsSchema: z
    .object({
      pixelSize: z.number().int().min(2).max(64).default(8),
      paletteColors: z.number().int().min(2).max(256).default(16),
      outputScale: z.number().int().min(1).max(8).default(1),
      dither: z.boolean().default(false),
      transparentBackground: z.boolean().default(false),
    })
    .strict(),
};

const planned = (
  m: Omit<
    CatalogModel,
    'availability' | 'paramsSchema' | 'params' | 'costUnits' | 'timeoutSeconds'
  >,
): CatalogModel => ({
  ...m,
  availability: 'planned',
  params: [],
  costUnits: 0,
  timeoutSeconds: 0,
  paramsSchema: z.object({}).strict(),
});

/** Planned entries are informational: listed in the catalog, rejected at submission. */
const triposr = planned({
  id: 'stabilityai/triposr',
  version: 'planned',
  name: 'TripoSR (image → 3D)',
  description: 'Reconstruction 3D mono-image. Nécessite un worker GPU — non intégré.',
  kind: 'ai',
  task: 'image-to-3d',
  inputMimeTypes: ['image/png', 'image/jpeg'],
  outputMimeTypes: ['model/gltf-binary'],
  license: {
    code: 'MIT',
    weights: 'MIT (à re-vérifier avant intégration)',
    notes: 'Voir docs/models.md.',
  },
});

const sf3d = planned({
  id: 'stabilityai/stable-fast-3d',
  version: 'planned',
  name: 'Stable Fast 3D (image → 3D)',
  description: 'Mesh texturé UV depuis une image. Nécessite GPU — non intégré.',
  kind: 'ai',
  task: 'image-to-3d',
  inputMimeTypes: ['image/png', 'image/jpeg'],
  outputMimeTypes: ['model/gltf-binary'],
  license: {
    code: 'Stability AI Community License',
    weights: 'Stability AI Community License (seuil de revenus pour usage commercial)',
    notes: 'Voir docs/models.md.',
  },
});

export const CATALOG: readonly CatalogModel[] = [pixelate, triposr, sf3d];

export function findModel(id: string): CatalogModel | undefined {
  return CATALOG.find((m) => m.id === id);
}

export function toModelDto(m: CatalogModel): ModelDto {
  const { paramsSchema, ...dto } = m;
  return dto;
}
