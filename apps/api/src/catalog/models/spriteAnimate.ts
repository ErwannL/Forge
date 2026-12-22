import type { ModelParamDto } from '@forge/shared';
import { type CatalogModel, defineModel, IMAGE_INPUTS, seedParam } from '../define.js';

const spriteAnimateParams: ModelParamDto[] = [
  {
    name: 'animation',
    type: 'enum',
    label: 'Animation',
    description:
      'Mouvement à produire. « Pack complet » réunit repos, marche, course, saut, attaque, coup reçu et ' +
      'mort dans une seule planche, une ligne et une étiquette par animation (illustrations alors réduites).',
    default: 'idle',
    options: [
      'idle',
      'walk',
      'run',
      'jump',
      'attack',
      'cast',
      'hurt',
      'death',
      'hover',
      'spin',
      'celebrate',
      'appear',
      'dissolve',
      'pack',
    ],
    optionLabels: [
      'Repos (respiration)',
      'Marche',
      'Course',
      'Saut',
      'Attaque',
      'Sort magique',
      'Coup reçu',
      'Mort',
      'Vol / lévitation',
      'Rotation 3D',
      'Victoire',
      'Apparition',
      'Désintégration',
      'Pack complet (7 animations)',
    ],
  },
  {
    name: 'frames',
    type: 'integer',
    label: 'Images',
    description: 'Nombre d’images par animation. 8 convient à la plupart des jeux.',
    default: 8,
    min: 4,
    max: 24,
  },
  {
    name: 'fps',
    type: 'integer',
    label: 'Images par seconde',
    description:
      'Vitesse de lecture. Certaines images clés (impact) sont tenues un peu plus longtemps.',
    default: 10,
    min: 2,
    max: 30,
  },
  {
    name: 'amplitude',
    type: 'integer',
    label: 'Amplitude (%)',
    description: 'Ampleur du mouvement : 50 pour un jeu sobre, 150 pour un style cartoon.',
    default: 100,
    min: 25,
    max: 200,
  },
  {
    name: 'effects',
    type: 'boolean',
    label: 'Effets',
    description:
      'Ajoute flash d’impact, arc de lame, poussière, étincelles ou boule d’énergie selon l’animation.',
    default: true,
  },
  {
    name: 'shadow',
    type: 'boolean',
    label: 'Ombre au sol',
    description: 'Dessine une ombre portée qui rétrécit quand le sprite quitte le sol.',
    default: false,
  },
  {
    name: 'facing',
    type: 'enum',
    label: 'Orientation du sprite',
    description:
      'Côté vers lequel le personnage regarde dans l’image fournie. Corrigez-la s’il marche à reculons.',
    default: 'auto',
    options: ['auto', 'right', 'left', 'front'],
    optionLabels: ['Détection automatique', 'Vers la droite', 'Vers la gauche', 'De face'],
  },
  {
    name: 'rig',
    type: 'enum',
    label: 'Type de sujet',
    description:
      'Squelette utilisé. À préciser si la détection se trompe, par exemple « Créature ailée » pour un oiseau de profil.',
    default: 'auto',
    options: ['auto', 'humanoid', 'quadruped', 'winged', 'blob', 'object'],
    optionLabels: [
      'Détection automatique',
      'Humanoïde (2 jambes)',
      'Quadrupède',
      'Créature ailée',
      'Créature molle (slime)',
      'Objet rigide',
    ],
  },
  {
    name: 'outputScale',
    type: 'integer',
    label: 'Agrandissement',
    description:
      'Facteur appliqué à la planche. En pixel art, 1 garde la résolution native et l’aperçu est agrandi ' +
      'automatiquement. Le facteur est réduit si la planche dépasse 8192 pixels de côté.',
    default: 1,
    min: 1,
    max: 8,
  },
  {
    name: 'layout',
    type: 'enum',
    label: 'Disposition de la planche',
    description:
      'Une ligne, ou une grille proche du carré. Le pack complet a toujours une ligne par animation.',
    default: 'row',
    options: ['row', 'grid'],
    optionLabels: ['Une ligne', 'Grille'],
    advanced: true,
  },
  {
    name: 'padding',
    type: 'integer',
    label: 'Marge',
    description:
      'Pixels transparents ajoutés autour de chaque image, contre les bavures de texture.',
    default: 1,
    min: 0,
    max: 32,
    advanced: true,
  },
  {
    name: 'pixelPerfect',
    type: 'enum',
    label: 'Rendu pixel art',
    description:
      'Activé : pixels nets et palette d’origine conservée. Désactivé : bords lissés pour les illustrations.',
    default: 'auto',
    options: ['auto', 'on', 'off'],
    optionLabels: ['Détection automatique', 'Activé', 'Désactivé'],
    advanced: true,
  },
  {
    name: 'previewFormat',
    type: 'enum',
    label: 'Format de l’aperçu animé',
    description:
      'Automatique : GIF pour le pixel art, WebP (transparence progressive) pour les illustrations.',
    default: 'auto',
    options: ['auto', 'gif', 'webp'],
    optionLabels: ['Automatique', 'GIF', 'WebP'],
    advanced: true,
  },
  {
    ...seedParam,
    description: 'Fait varier poussière, étincelles et désintégration.',
    advanced: true,
  },
];

const spriteAnimate = defineModel({
  id: 'forge/sprite-animate',
  version: '1.0.1',
  name: 'Animation de sprite',
  description:
    'Anime un sprite fixe : la silhouette est découpée (tête, bras, jambes, ailes, queue) puis déformée par un ' +
    'squelette, sans flou ni nouvelle couleur en pixel art. Fournit un aperçu animé, une planche PNG et un atlas ' +
    'JSON au format Aseprite / TexturePacker pour Unity, Godot et Phaser. Traitement algorithmique sur CPU — ' +
    'ce n’est PAS un modèle d’IA.',
  kind: 'algorithmic',
  availability: 'available',
  studio: 'sprite',
  task: 'sprite-animation',
  minInputs: 1,
  maxInputs: 1,
  inputMimeTypes: IMAGE_INPUTS,
  outputMimeTypes: ['image/gif', 'image/webp', 'image/png', 'application/json'],
  params: spriteAnimateParams,
  presets: [
    { name: 'Repos discret', params: { animation: 'idle', frames: 8, fps: 8 } },
    { name: 'Cycle de marche', params: { animation: 'walk', frames: 8, fps: 10 } },
    { name: 'Course nerveuse', params: { animation: 'run', frames: 8, fps: 14, amplitude: 115 } },
    { name: 'Coup d’épée', params: { animation: 'attack', frames: 10, fps: 14 } },
    { name: 'Ennemi touché', params: { animation: 'hurt', frames: 6, fps: 12 } },
    { name: 'Mort', params: { animation: 'death', frames: 12, fps: 12 } },
    { name: 'Objet à ramasser', params: { animation: 'spin', frames: 12, fps: 12, shadow: true } },
    {
      name: 'Créature volante',
      params: { animation: 'hover', rig: 'winged', fps: 12, shadow: true },
    },
    { name: 'Personnage de jeu complet', params: { animation: 'pack', frames: 8, fps: 10 } },
  ],
  costUnits: 1,
  timeoutSeconds: 120,
  license: {
    code: 'Forge (code propriétaire du projet) + NumPy, SciPy (BSD), Pillow (MIT-CMU)',
    weights: null,
    notes: 'Aucun poids de modèle.',
  },
});

export const spriteAnimateModels: readonly CatalogModel[] = [spriteAnimate];
