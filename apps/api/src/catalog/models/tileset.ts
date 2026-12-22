import type { ModelParamDto } from '@forge/shared';
import { type CatalogModel, defineModel, seedParam } from '../define.js';

const TERRAINS: readonly (readonly [string, string])[] = [
  ['grass', 'Herbe'],
  ['forest', 'Sous-bois'],
  ['autumn', 'Herbe d’automne'],
  ['dirt', 'Terre'],
  ['sand', 'Sable'],
  ['snow', 'Neige'],
  ['ice', 'Glace'],
  ['rock', 'Roche'],
  ['cobblestone', 'Pavés'],
  ['dungeon', 'Dalles de donjon'],
  ['water', 'Eau'],
  ['deep-water', 'Eau profonde'],
  ['swamp', 'Marécage'],
  ['lava', 'Lave'],
  ['void', 'Vide'],
];

const terrain = {
  type: 'enum' as const,
  options: TERRAINS.map(([id]) => id),
  optionLabels: TERRAINS.map(([, label]) => label),
};

const tilesetParams: ModelParamDto[] = [
  {
    ...terrain,
    name: 'upper',
    label: 'Terrain du dessus',
    description: 'Celui qui recouvre l’autre et porte la bordure.',
    default: 'grass',
  },
  {
    ...terrain,
    name: 'lower',
    label: 'Terrain du dessous',
    description: 'Il doit être différent du premier. Eau, marécage et lave reçoivent un rivage.',
    default: 'water',
  },
  {
    name: 'tileSize',
    type: 'enum',
    label: 'Taille des tuiles',
    description: 'Côté d’une tuile, en pixels.',
    default: '16',
    options: ['16', '32', '48', '64'],
    optionLabels: ['16 px', '32 px', '48 px', '64 px'],
  },
  {
    name: 'cliff',
    type: 'integer',
    label: 'Hauteur de falaise (%)',
    description:
      'Ajoute une paroi sous les bords tournés vers le bas. 0 : terrains au même niveau.',
    default: 0,
    min: 0,
    max: 100,
  },
  {
    name: 'ragged',
    type: 'integer',
    label: 'Irrégularité des bords',
    description: 'De la courbe nette au bord déchiqueté.',
    default: 50,
    min: 0,
    max: 100,
  },
  {
    name: 'decoration',
    type: 'integer',
    label: 'Détails (%)',
    description: 'Quantité de touffes, fleurs, cailloux ou vagues.',
    default: 100,
    min: 0,
    max: 250,
  },
  {
    name: 'outline',
    type: 'boolean',
    label: 'Contour',
    description: 'Trait sombre le long de la bordure.',
    default: true,
  },
  {
    name: 'hue',
    type: 'integer',
    label: 'Teinte (degrés)',
    description: 'Décale toutes les couleurs, pour un monde étrange.',
    default: 0,
    min: -180,
    max: 180,
    advanced: true,
  },
  {
    name: 'saturation',
    type: 'integer',
    label: 'Saturation (%)',
    description: '0 : noir et blanc.',
    default: 100,
    min: 0,
    max: 200,
    advanced: true,
  },
  {
    ...seedParam,
    description: 'Fait varier la forme des bords, les détails et la carte d’exemple.',
  },
];

const tileset = defineModel({
  id: 'forge/tileset',
  version: '1.0.0',
  name: 'Tileset raccordable',
  description:
    'Dessine en pixel art 32 tuiles qui relient deux terrains : les 16 raccords par les coins et 8 variantes ' +
    'de chaque sol. Fournit une carte d’exemple, la planche PNG et un ZIP avec le tileset Tiled (terrains ' +
    'déjà configurés), sa carte et une description JSON. Dessin procédural sur CPU — ce n’est PAS un modèle d’IA.',
  kind: 'algorithmic',
  availability: 'available',
  studio: 'sprite',
  task: 'tileset',
  minInputs: 0,
  maxInputs: 0,
  inputMimeTypes: [],
  outputMimeTypes: ['image/png', 'application/zip'],
  params: tilesetParams,
  presets: [
    { name: 'Île', params: { upper: 'grass', lower: 'water' } },
    { name: 'Plage', params: { upper: 'sand', lower: 'water', ragged: 30 } },
    { name: 'Chemin de terre', params: { upper: 'grass', lower: 'dirt', ragged: 70 } },
    { name: 'Plateau', params: { upper: 'grass', lower: 'dirt', cliff: 90, tileSize: '32' } },
    { name: 'Volcan', params: { upper: 'rock', lower: 'lava', cliff: 60, tileSize: '32' } },
    { name: 'Banquise', params: { upper: 'snow', lower: 'deep-water', cliff: 40 } },
    { name: 'Donjon', params: { upper: 'dungeon', lower: 'void', cliff: 100, tileSize: '32' } },
    { name: 'Place de village', params: { upper: 'cobblestone', lower: 'grass', ragged: 20 } },
  ],
  costUnits: 1,
  timeoutSeconds: 60,
  license: {
    code: 'Forge (code propriétaire du projet) + NumPy, SciPy (BSD), Pillow (MIT-CMU)',
    weights: null,
    notes: 'Aucun poids de modèle.',
  },
});

export const tilesetModels: readonly CatalogModel[] = [tileset];
