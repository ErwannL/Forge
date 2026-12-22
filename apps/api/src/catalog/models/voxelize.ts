import type { ModelParamDto } from '@forge/shared';
import { type CatalogModel, defineModel, IMAGE_INPUTS, seedParam } from '../define.js';

const voxelizeParams: ModelParamDto[] = [
  {
    name: 'resolution',
    type: 'integer',
    label: 'Résolution',
    description:
      'Nombre de voxels sur le plus grand côté du sujet. Ignorée quand la grille native d’un pixel art est utilisée.',
    default: 32,
    min: 8,
    max: 96,
  },
  {
    name: 'depthMode',
    type: 'enum',
    label: 'Mode de profondeur',
    description:
      'Façon de déduire l’épaisseur à partir de la silhouette et des couleurs. « Automatique » reconnaît aussi les personnages de face.',
    default: 'auto',
    options: ['auto', 'flat', 'rounded', 'body', 'layered'],
    optionLabels: [
      'Automatique',
      'Plat (découpe)',
      'Gonflé (formes organiques)',
      'Tourné (arbres, vases)',
      'Par parties (bâtiments, véhicules)',
    ],
  },
  {
    name: 'thickness',
    type: 'integer',
    label: 'Épaisseur (%)',
    description: 'Multiplie la profondeur déduite : 100 garde les proportions naturelles.',
    default: 100,
    min: 20,
    max: 200,
  },
  {
    name: 'paletteColors',
    type: 'integer',
    label: 'Couleurs',
    description: 'Nombre maximal de couleurs du modèle, hors socle.',
    default: 24,
    min: 2,
    max: 64,
  },
  {
    name: 'animation',
    type: 'enum',
    label: 'Animation',
    description:
      'Boucle intégrée au GLB. Un personnage debout de face est articulé (tête, torse, bras, jambes) ; tout autre sujet est animé d’un seul bloc.',
    default: 'none',
    options: ['none', 'idle', 'walk', 'spin'],
    optionLabels: ['Aucune', 'Repos', 'Marche', 'Rotation sur place'],
  },
  {
    name: 'base',
    type: 'enum',
    label: 'Socle',
    description: 'Ajoute une tuile de terrain ou un présentoir en voxels sous le modèle.',
    default: 'none',
    options: ['none', 'grass', 'sand', 'snow', 'stone', 'plinth'],
    optionLabels: ['Aucun', 'Herbe', 'Sable', 'Neige', 'Pavés', 'Présentoir'],
  },
  {
    name: 'bevel',
    type: 'enum',
    label: 'Biseau des cubes',
    description:
      'Arrondit chaque cube, façon brique. Fichier beaucoup plus lourd ; ignoré au-delà de 30 000 faces visibles.',
    default: 'none',
    options: ['none', 'soft', 'strong'],
    optionLabels: ['Aucun', 'Léger', 'Marqué'],
  },
  {
    name: 'ambientOcclusion',
    type: 'boolean',
    label: 'Ombrage des creux',
    description: 'Intègre l’occlusion ambiante dans les couleurs des sommets du GLB.',
    default: true,
  },
  {
    name: 'nativeGrid',
    type: 'boolean',
    label: 'Respecter le pixel art',
    description:
      'Si l’image est un vrai pixel art, même agrandi, un pixel donne exactement un voxel (sujet de 96 pixels au plus).',
    default: true,
    advanced: true,
  },
  {
    name: 'softenOutline',
    type: 'boolean',
    label: 'Effacer le contour noir',
    description:
      'Repeint le contour sombre du dessin avec les couleurs voisines, pour que les côtés du modèle ne soient pas noirs.',
    default: true,
    advanced: true,
  },
  {
    name: 'backSide',
    type: 'enum',
    label: 'Dos du modèle',
    description:
      'Le dos n’est pas visible sur l’image : il est soit une copie de l’avant, soit une version sans détails (ni yeux, ni bouche).',
    default: 'auto',
    options: ['auto', 'mirror', 'plain'],
    optionLabels: ['Automatique', 'Copie de l’avant', 'Sans détails'],
    advanced: true,
  },
  {
    name: 'voxelSize',
    type: 'integer',
    label: 'Taille d’un voxel (cm)',
    description:
      'Échelle du modèle exporté : 5 cm donne un personnage de 32 voxels haut de 1,60 m.',
    default: 5,
    min: 1,
    max: 100,
    advanced: true,
  },
  {
    ...seedParam,
    description: 'Fait varier le décor du socle. Même graine et mêmes réglages : même résultat.',
  },
];

const voxelize = defineModel({
  id: 'forge/voxelize',
  version: '1.1.0',
  name: 'Voxel art 3D (algorithmique)',
  description:
    'Transforme un sprite ou une image en modèle voxel 3D prêt pour un moteur de jeu : GLB optimisé, ' +
    'aperçu, fichiers MagicaVoxel et OBJ. Les personnages debout de face peuvent être articulés et animés. ' +
    'Calcul géométrique sur CPU — ce n’est PAS un modèle d’IA : la profondeur et le dos sont déduits de la ' +
    'silhouette et des couleurs, pas reconnus.',
  kind: 'algorithmic',
  availability: 'available',
  studio: 'model3d',
  task: 'image-to-voxel',
  minInputs: 1,
  maxInputs: 1,
  inputMimeTypes: IMAGE_INPUTS,
  outputMimeTypes: ['model/gltf-binary', 'image/png', 'application/zip'],
  params: voxelizeParams,
  presets: [
    { name: 'Personnage qui marche', params: { animation: 'walk' } },
    { name: 'Personnage au repos sur herbe', params: { animation: 'idle', base: 'grass' } },
    {
      name: 'Figurine de collection',
      params: { base: 'plinth', bevel: 'soft', animation: 'spin' },
    },
    { name: 'Tuile de décor', params: { resolution: 40, base: 'grass' } },
    {
      name: 'Bâtiment ou véhicule',
      params: { depthMode: 'layered', resolution: 40, base: 'stone' },
    },
    { name: 'Objet à ramasser', params: { resolution: 20, animation: 'spin' } },
    {
      name: 'Icône plate',
      params: { depthMode: 'flat', resolution: 32, thickness: 80, backSide: 'mirror' },
    },
    { name: 'Haute définition', params: { resolution: 80, paletteColors: 48, nativeGrid: false } },
  ],
  costUnits: 1,
  timeoutSeconds: 180,
  license: {
    code: 'Forge (code propriétaire du projet) + NumPy/SciPy (BSD) + Pillow (MIT-CMU)',
    weights: null,
    notes: 'Aucun poids de modèle.',
  },
});

export const voxelizeModels: readonly CatalogModel[] = [voxelize];
