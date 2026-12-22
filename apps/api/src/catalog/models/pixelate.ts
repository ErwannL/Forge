import type { ModelParamDto } from '@forge/shared';
import { type CatalogModel, defineModel, IMAGE_INPUTS } from '../define.js';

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

const pixelate = defineModel({
  id: 'forge/pixelate',
  version: '1.0.0',
  name: 'Pixel art (algorithmique)',
  description:
    'Convertit une image en sprite pixel art par sous-échantillonnage et quantification de palette. ' +
    'Traitement déterministe sur CPU — ce n’est PAS un modèle d’IA.',
  kind: 'algorithmic',
  availability: 'available',
  studio: 'sprite',
  task: 'image-to-pixel-art',
  minInputs: 1,
  maxInputs: 1,
  inputMimeTypes: IMAGE_INPUTS,
  outputMimeTypes: ['image/png'],
  params: pixelateParams,
  presets: [],
  costUnits: 1,
  timeoutSeconds: 120,
  license: {
    code: 'Forge (code propriétaire du projet) + Pillow (MIT-CMU)',
    weights: null,
    notes: 'Aucun poids de modèle.',
  },
});

export const pixelateModels: readonly CatalogModel[] = [pixelate];
