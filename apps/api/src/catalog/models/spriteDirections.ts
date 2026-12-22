import type { ModelParamDto } from '@forge/shared';
import { type CatalogModel, defineModel, IMAGE_INPUTS } from '../define.js';

const spriteDirectionsParams: ModelParamDto[] = [
  {
    name: 'directions',
    type: 'enum',
    label: 'Directions',
    description: 'Quatre points cardinaux, ou huit avec les diagonales.',
    default: '8',
    options: ['4', '8'],
    optionLabels: ['4 directions', '8 directions'],
  },
  {
    name: 'animation',
    type: 'enum',
    label: 'Animation',
    description:
      'Jouée dans chaque direction. La marche articule bras et jambes d’un personnage vu de face ; ' +
      'les autres sujets avancent par petits bonds.',
    default: 'walk',
    options: ['none', 'idle', 'walk'],
    optionLabels: ['Aucune (pose fixe)', 'Repos (respiration)', 'Marche'],
  },
  {
    name: 'frames',
    type: 'integer',
    label: 'Images',
    description: 'Nombre d’images par direction, sans effet sur une pose fixe.',
    default: 6,
    min: 2,
    max: 16,
  },
  {
    name: 'fps',
    type: 'integer',
    label: 'Images par seconde',
    description: 'Vitesse de lecture.',
    default: 8,
    min: 2,
    max: 30,
  },
  {
    name: 'view',
    type: 'enum',
    label: 'Caméra',
    description: 'Hauteur de la caméra dans votre jeu.',
    default: 'side',
    options: ['side', 'top-down', 'isometric'],
    optionLabels: ['À hauteur du personnage', 'Vue de dessus (RPG)', 'Isométrique'],
  },
  {
    name: 'resolution',
    type: 'integer',
    label: 'Résolution (pixels)',
    description: 'Plus grand côté du personnage, pour une image qui n’est pas déjà du pixel art.',
    default: 40,
    min: 16,
    max: 96,
  },
  {
    name: 'paletteColors',
    type: 'integer',
    label: 'Couleurs',
    description: 'Taille maximale de la palette, avant les tons d’ombre et de lumière.',
    default: 20,
    min: 2,
    max: 64,
  },
  {
    name: 'thickness',
    type: 'integer',
    label: 'Épaisseur (%)',
    description: 'Profondeur donnée au sujet : baissez-la si le profil paraît trop large.',
    default: 100,
    min: 40,
    max: 200,
  },
  {
    name: 'shading',
    type: 'integer',
    label: 'Ombrage (%)',
    description: 'Force des ombres et des lumières ajoutées selon la direction. 0 : aplats.',
    default: 60,
    min: 0,
    max: 100,
  },
  {
    name: 'outline',
    type: 'enum',
    label: 'Contour',
    description: 'Automatique : redessiné seulement si l’image d’origine en a un.',
    default: 'auto',
    options: ['auto', 'on', 'off'],
    optionLabels: ['Automatique', 'Toujours', 'Jamais'],
  },
  {
    name: 'facing',
    type: 'enum',
    label: 'Orientation du sujet',
    description:
      'Côté vers lequel le sujet regarde dans l’image. À préciser si les directions sont décalées.',
    default: 'auto',
    options: ['auto', 'front', 'right', 'left'],
    optionLabels: ['Détection automatique', 'De face', 'Vers la droite', 'Vers la gauche'],
  },
  {
    name: 'nativeGrid',
    type: 'boolean',
    label: 'Garder la grille du pixel art',
    description: 'Un pixel du sprite d’origine reste un pixel.',
    default: true,
    advanced: true,
  },
  {
    name: 'outputScale',
    type: 'integer',
    label: 'Agrandissement',
    description:
      'Facteur appliqué à la planche, réduit si elle dépasse 8192 pixels de côté. L’aperçu est toujours agrandi.',
    default: 1,
    min: 1,
    max: 8,
    advanced: true,
  },
];

const spriteDirections = defineModel({
  id: 'forge/sprite-directions',
  version: '1.0.0',
  name: 'Sprite en 8 directions',
  description:
    'Tourne un personnage dessiné de face (ou un animal de profil) dans 4 ou 8 directions, avec repos ou marche. ' +
    'Fournit un aperçu animé, une planche PNG et un atlas JSON avec une étiquette par direction. Le volume, le ' +
    'profil et le dos sont déduits par la géométrie : ce n’est PAS un modèle d’IA, il ne dessine pas ce que ' +
    'l’image ne montre pas.',
  kind: 'algorithmic',
  availability: 'available',
  studio: 'sprite',
  task: 'sprite-directions',
  minInputs: 1,
  maxInputs: 1,
  inputMimeTypes: IMAGE_INPUTS,
  outputMimeTypes: ['image/gif', 'image/png', 'application/json'],
  params: spriteDirectionsParams,
  presets: [
    { name: 'Marche en 8 directions', params: { directions: '8', animation: 'walk', frames: 6 } },
    {
      name: 'RPG vu de dessus',
      params: { directions: '4', animation: 'walk', frames: 4, view: 'top-down' },
    },
    {
      name: 'Jeu isométrique',
      params: { directions: '8', animation: 'walk', frames: 8, view: 'isometric', outline: 'on' },
    },
    { name: 'Poses fixes', params: { directions: '8', animation: 'none' } },
    { name: 'Repos', params: { directions: '8', animation: 'idle', frames: 6, fps: 6 } },
  ],
  costUnits: 1,
  timeoutSeconds: 180,
  license: {
    code: 'Forge (code propriétaire du projet) + NumPy, SciPy (BSD), Pillow (MIT-CMU)',
    weights: null,
    notes: 'Aucun poids de modèle.',
  },
});

export const spriteDirectionsModels: readonly CatalogModel[] = [spriteDirections];
