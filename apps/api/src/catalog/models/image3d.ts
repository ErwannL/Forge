import type { ModelParamDto } from '@forge/shared';
import { type CatalogModel, defineModel, IMAGE_INPUTS } from '../define.js';

const imageTo3dParams: ModelParamDto[] = [
  {
    name: 'mode',
    type: 'enum',
    label: 'Type de volume',
    description:
      'Automatique : construit pour une maison ou un véhicule, gonflé pour le reste. Tourné pour un vase ou une ' +
      'bouteille, extrudé pour un logo, bas-relief pour une pièce ou une plaque.',
    default: 'auto',
    options: ['auto', 'inflate', 'solid', 'lathe', 'extrude', 'relief'],
    optionLabels: [
      'Automatique',
      'Gonflé (personnage)',
      'Construit (murs droits)',
      'Tourné (révolution)',
      'Extrudé',
      'Bas-relief',
    ],
  },
  {
    name: 'quality',
    type: 'enum',
    label: 'Finesse du maillage',
    description: 'Nombre de triangles visé : environ 2 000, 12 000 ou 40 000.',
    default: 'medium',
    options: ['low', 'medium', 'high'],
    optionLabels: ['Basse (mobile)', 'Moyenne', 'Haute'],
  },
  {
    name: 'sizeCm',
    type: 'integer',
    label: 'Taille (cm)',
    description: 'Plus grande dimension du modèle. Le fichier GLB est en mètres.',
    default: 100,
    min: 1,
    max: 10_000,
  },
  {
    name: 'depth',
    type: 'integer',
    label: 'Épaisseur (%)',
    description:
      'Profondeur par rapport à l’épaisseur naturelle de la forme. Baissez-la pour une lame ou une feuille.',
    default: 100,
    min: 10,
    max: 300,
  },
  {
    name: 'detail',
    type: 'integer',
    label: 'Relief des détails',
    description:
      'Relief déduit des couleurs et des ombres de l’image, dans le maillage et la carte de normales.',
    default: 50,
    min: 0,
    max: 100,
  },
  {
    name: 'surface',
    type: 'enum',
    label: 'Matière',
    description:
      'Satiné, mat, brillant et métallisé gardent les couleurs de l’image ; les autres les remplacent.',
    default: 'satin',
    options: ['satin', 'matte', 'glossy', 'metallic', 'gold', 'silver', 'bronze', 'stone', 'clay'],
    optionLabels: [
      'Satiné',
      'Mat',
      'Brillant',
      'Métallisé',
      'Or',
      'Argent',
      'Bronze',
      'Pierre',
      'Argile',
    ],
  },
  {
    name: 'back',
    type: 'enum',
    label: 'Dos',
    description:
      'Le dos n’est pas visible sur l’image. Simplifié : sans les petits détails (yeux, bouche, texte). ' +
      'Sans effet en bas-relief.',
    default: 'simplified',
    options: ['simplified', 'mirror', 'plain'],
    optionLabels: ['Simplifié', 'Miroir de la face', 'Uni'],
  },
  {
    name: 'bevel',
    type: 'integer',
    label: 'Biseau',
    description: 'Arrondi des arêtes, pour les modes construit, extrudé et bas-relief.',
    default: 50,
    min: 0,
    max: 100,
  },
  {
    name: 'base',
    type: 'enum',
    label: 'Support du bas-relief',
    description: 'Plaque, médaille, ou sujet seul avec un dos plat.',
    default: 'rectangle',
    options: ['rectangle', 'round', 'none'],
    optionLabels: ['Plaque', 'Médaille', 'Aucun'],
  },
  {
    name: 'hollow',
    type: 'boolean',
    label: 'Creux',
    description: 'Mode tourné : ouvre le haut et ajoute une paroi intérieure (vase, bol, tasse).',
    default: false,
  },
  {
    name: 'eraseOutline',
    type: 'boolean',
    label: 'Effacer le trait de contour',
    description:
      'Retire le trait sombre dessiné autour du sujet, qui s’étirerait sur les côtés (sauf en extrudé et bas-relief).',
    default: true,
  },
  {
    name: 'removeBackground',
    type: 'boolean',
    label: 'Détourer le sujet',
    description:
      'Retire le fond si l’image n’est pas déjà transparente. Désactivé en bas-relief, toute l’image est sculptée.',
    default: true,
  },
  {
    name: 'tolerance',
    type: 'integer',
    label: 'Tolérance du détourage',
    description: 'Augmentez-la si du fond reste visible, baissez-la si le sujet est entamé.',
    default: 24,
    min: 0,
    max: 100,
    advanced: true,
  },
  {
    name: 'smoothing',
    type: 'integer',
    label: 'Lissage du contour',
    description: 'Adoucit la silhouette en conservant les angles francs.',
    default: 30,
    min: 0,
    max: 100,
    advanced: true,
  },
  {
    name: 'textureSize',
    type: 'enum',
    label: 'Taille des textures',
    description:
      'Hauteur de l’atlas en pixels ; il est deux fois plus large si le sujet le demande.',
    default: '1024',
    options: ['512', '1024', '2048'],
    optionLabels: ['512 px', '1024 px', '2048 px'],
    advanced: true,
  },
  {
    name: 'lods',
    type: 'boolean',
    label: 'Niveaux de détail',
    description: 'Ajoute deux GLB allégés (un tiers et un neuvième des triangles) pour les jeux.',
    default: false,
    advanced: true,
  },
];

const imageTo3d = defineModel({
  id: 'forge/image-to-3d',
  version: '1.1.0',
  name: 'Image vers 3D (algorithmique)',
  description:
    'Transforme une image en maillage 3D fermé et texturé (GLB et OBJ) : personnage gonflé, bâtiment aux murs ' +
    'droits, objet tourné, logo extrudé ou bas-relief, avec carte de normales et matière PBR. La profondeur et le dos sont déduits par la ' +
    'géométrie à partir d’une seule vue — ce n’est PAS un modèle d’IA et il ne devine pas les parties cachées.',
  kind: 'algorithmic',
  availability: 'available',
  studio: 'model3d',
  task: 'image-to-3d',
  minInputs: 1,
  maxInputs: 1,
  inputMimeTypes: IMAGE_INPUTS,
  outputMimeTypes: ['model/gltf-binary', 'image/webp', 'application/zip'],
  params: imageTo3dParams,
  presets: [
    { name: 'Personnage', params: { mode: 'inflate', sizeCm: 170, depth: 100, detail: 50 } },
    {
      name: 'Figurine d’argile',
      params: { mode: 'inflate', sizeCm: 15, detail: 80, surface: 'clay' },
    },
    { name: 'Maison ou véhicule', params: { mode: 'solid', sizeCm: 400, detail: 60, bevel: 35 } },
    { name: 'Épée ou outil', params: { mode: 'inflate', sizeCm: 110, depth: 40, detail: 35 } },
    { name: 'Potion', params: { mode: 'lathe', sizeCm: 20, surface: 'glossy' } },
    { name: 'Vase creux', params: { mode: 'lathe', sizeCm: 40, hollow: true } },
    { name: 'Logo 3D', params: { mode: 'extrude', sizeCm: 100, bevel: 45, surface: 'glossy' } },
    {
      name: 'Pièce d’or',
      params: { mode: 'relief', base: 'round', sizeCm: 4, surface: 'gold', detail: 70 },
    },
    {
      name: 'Plaque de pierre',
      params: {
        mode: 'relief',
        base: 'rectangle',
        sizeCm: 60,
        surface: 'stone',
        removeBackground: false,
      },
    },
    {
      name: 'Prêt pour un jeu mobile',
      params: { mode: 'inflate', quality: 'low', textureSize: '512', lods: true },
    },
  ],
  costUnits: 2,
  timeoutSeconds: 300,
  license: {
    code: 'Forge (code propriétaire du projet) + NumPy et SciPy (BSD-3-Clause), Pillow (MIT-CMU)',
    weights: null,
    notes: 'Aucun poids de modèle.',
  },
});

export const image3dModels: readonly CatalogModel[] = [imageTo3d];
