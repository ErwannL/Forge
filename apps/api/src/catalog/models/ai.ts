import type { ModelParamDto } from '@forge/shared';
import {
  type CatalogModel,
  defineModel,
  definePlanned,
  IMAGE_INPUTS,
  seedParam,
} from '../define.js';

/** Shown on every GPU model: they were written against the official docs but never run on a real GPU. */
const NOT_VALIDATED =
  'Expérimental : cette intégration n’a pas encore été validée sur un vrai GPU, sa qualité et sa ' +
  'vitesse n’ont donc pas été mesurées. Nécessite un worker NVIDIA (voir docs/gpu-worker.md).';

const LANGUAGE_NAMES: Record<string, string> = {
  fr: 'Français',
  en: 'Anglais',
  es: 'Espagnol',
  de: 'Allemand',
  it: 'Italien',
  pt: 'Portugais',
  nl: 'Néerlandais',
  pl: 'Polonais',
  ru: 'Russe',
  ja: 'Japonais',
  ko: 'Coréen',
  zh: 'Chinois',
  ar: 'Arabe',
  da: 'Danois',
  el: 'Grec',
  fi: 'Finnois',
  he: 'Hébreu',
  hi: 'Hindi',
  ms: 'Malais',
  no: 'Norvégien',
  sv: 'Suédois',
  sw: 'Swahili',
  tr: 'Turc',
};

function languageParam(codes: string[], description: string): ModelParamDto {
  return {
    name: 'language',
    type: 'enum',
    label: 'Langue',
    description,
    default: 'fr',
    options: codes,
    optionLabels: codes.map((code) => LANGUAGE_NAMES[code] ?? code),
  };
}

const TONICS: [string, string][] = [
  ['C', 'Do'],
  ['C#', 'Do ♯'],
  ['D', 'Ré'],
  ['Eb', 'Mi ♭'],
  ['E', 'Mi'],
  ['F', 'Fa'],
  ['F#', 'Fa ♯'],
  ['G', 'Sol'],
  ['Ab', 'La ♭'],
  ['A', 'La'],
  ['Bb', 'Si ♭'],
  ['B', 'Si'],
];

const aceStep = defineModel({
  id: 'ace-step/ace-step-1.5',
  version: '1.5.0',
  name: 'ACE-Step 1.5 XL (musique IA)',
  description:
    'Compose un morceau stéréo 48 kHz à partir d’une description et, si vous le souhaitez, de ' +
    'paroles chantées. ' +
    NOT_VALIDATED,
  kind: 'ai',
  availability: 'experimental',
  studio: 'music',
  task: 'text-to-music',
  minInputs: 0,
  maxInputs: 0,
  inputMimeTypes: [],
  outputMimeTypes: ['audio/wav'],
  params: [
    {
      name: 'prompt',
      type: 'text',
      label: 'Description',
      description: 'Style, instruments, ambiance. Des mots-clés en anglais sont conseillés.',
      default: '',
      maxLength: 600,
      placeholder: 'epic orchestral boss battle, taiko drums, low brass, dark choir',
      control: 'multiline',
    },
    {
      name: 'instrumental',
      type: 'boolean',
      label: 'Instrumental',
      description: 'Aucune voix : les paroles sont alors ignorées.',
      default: true,
    },
    {
      name: 'lyrics',
      type: 'text',
      label: 'Paroles',
      description:
        'Obligatoires pour un morceau chanté. Balises utiles : [verse], [chorus], [bridge].',
      default: '',
      maxLength: 4000,
      placeholder: '[verse]\nSous la lune de cendre…\n[chorus]\nOn se relève encore',
      control: 'multiline',
    },
    languageParam(
      ['fr', 'en', 'es', 'de', 'it', 'pt', 'nl', 'pl', 'ru', 'ja', 'ko', 'zh'],
      'Langue du chant. Sans effet sur un morceau instrumental.',
    ),
    {
      name: 'duration',
      type: 'integer',
      label: 'Durée (secondes)',
      description: 'Durée du morceau.',
      default: 60,
      min: 10,
      max: 300,
    },
    {
      name: 'quality',
      type: 'enum',
      label: 'Qualité',
      description: 'Rapide : 8 étapes. Haute : 50 étapes avec guidage, donc nettement plus long.',
      default: 'fast',
      options: ['fast', 'high'],
      optionLabels: ['Rapide (XL Turbo)', 'Haute (XL SFT)'],
    },
    {
      name: 'bpm',
      type: 'integer',
      label: 'Tempo (BPM)',
      description: '0 laisse le modèle choisir ; sinon, entre 30 et 300.',
      default: 0,
      min: 0,
      max: 300,
      advanced: true,
    },
    {
      name: 'key',
      type: 'enum',
      label: 'Tonalité',
      description: 'Indication donnée au modèle, pas une garantie.',
      default: 'auto',
      options: [
        'auto',
        ...['major', 'minor'].flatMap((mode) => TONICS.map(([t]) => `${t} ${mode}`)),
      ],
      optionLabels: [
        'Automatique',
        ...['majeur', 'mineur'].flatMap((mode) => TONICS.map(([, name]) => `${name} ${mode}`)),
      ],
      advanced: true,
    },
    {
      name: 'timeSignature',
      type: 'enum',
      label: 'Mesure',
      description: 'Indication donnée au modèle, pas une garantie.',
      default: 'auto',
      options: ['auto', '2', '3', '4', '6'],
      optionLabels: ['Automatique', '2/4', '3/4', '4/4', '6/8'],
      advanced: true,
    },
    seedParam,
  ],
  presets: [
    {
      name: 'Combat de boss',
      params: {
        prompt:
          'epic orchestral boss battle, taiko drums, low brass, fast strings, dark choir, intense',
        bpm: 150,
        key: 'C minor',
        duration: 120,
      },
    },
    {
      name: 'Exploration',
      params: {
        prompt: 'calm fantasy exploration, harp, flute, soft strings, open landscape, hopeful',
        bpm: 85,
        key: 'D major',
        duration: 120,
      },
    },
    {
      name: 'Donjon',
      params: {
        prompt: 'dark dungeon ambient, low drones, distant bells, sparse piano, mysterious, tense',
        duration: 120,
      },
    },
    {
      name: 'Chiptune',
      params: {
        prompt:
          'energetic 8-bit chiptune, square wave lead, arpeggios, noise drums, retro platformer',
        bpm: 160,
      },
    },
    {
      name: 'Taverne',
      params: {
        prompt: 'cheerful medieval tavern folk, lute, fiddle, hand drum, dance',
        bpm: 120,
        timeSignature: '6',
      },
    },
    {
      name: 'Chanson de générique',
      params: {
        prompt: 'cinematic pop rock, female vocal, piano, electric guitar, emotional, end credits',
        instrumental: false,
        lyrics:
          '[verse]\nLes braises dorment sous la pierre\nLe vent rapporte nos prénoms\n\n' +
          '[chorus]\nOn forge demain dans la lumière\nOn forge demain, et nous chantons',
        quality: 'high',
        duration: 90,
      },
    },
  ],
  costUnits: 10,
  timeoutSeconds: 1200,
  license: {
    code: 'MIT (ACE-Step 1.5) + Apache-2.0 (diffusers)',
    weights: 'MIT ; encodeur de texte Qwen3-Embedding-0.6B : Apache-2.0',
    notes:
      'Licences indiquées sur les fiches officielles, vérifiées le 2026-12-22. Voir docs/models.md.',
  },
});

const zImage = defineModel({
  id: 'tongyi/z-image-turbo',
  version: '1.0.0',
  name: 'Z-Image Turbo (image IA)',
  description:
    'Génère sprites, icônes, planches de personnage, décors et textures à partir d’un texte, avec ' +
    'détourage et conversion en pixel art par les outils de Forge. ' +
    NOT_VALIDATED,
  kind: 'ai',
  availability: 'experimental',
  studio: 'sprite',
  task: 'text-to-image',
  minInputs: 0,
  maxInputs: 0,
  inputMimeTypes: [],
  outputMimeTypes: ['image/png'],
  params: [
    {
      name: 'prompt',
      type: 'text',
      label: 'Description',
      description: 'Décrivez le sujet, ses couleurs et sa matière. L’anglais est conseillé.',
      default: '',
      maxLength: 1200,
      placeholder: 'a small fire dragon with bronze scales and glowing orange eyes',
      control: 'multiline',
    },
    {
      name: 'style',
      type: 'enum',
      label: 'Type d’image',
      description:
        'Ajoute des consignes adaptées à votre description. Le raccord d’une texture n’est pas ' +
        'garanti : passez-la ensuite dans le studio Textures.',
      default: 'sprite',
      options: ['sprite', 'icon', 'characterSheet', 'concept', 'tile', 'free'],
      optionLabels: [
        'Sprite',
        'Icône d’objet',
        'Planche de personnage',
        'Concept art',
        'Texture',
        'Libre (aucune consigne ajoutée)',
      ],
    },
    {
      name: 'format',
      type: 'enum',
      label: 'Format',
      description: 'Dimensions de l’image générée.',
      default: 'square',
      options: ['square', 'portrait', 'landscape'],
      optionLabels: ['Carré (1024 × 1024)', 'Portrait (832 × 1216)', 'Paysage (1216 × 832)'],
    },
    {
      name: 'variants',
      type: 'integer',
      label: 'Variantes',
      description: 'Nombre d’images, avec des graines successives.',
      default: 1,
      min: 1,
      max: 4,
    },
    {
      name: 'removeBackground',
      type: 'boolean',
      label: 'Détourer',
      description: 'Rend le fond transparent. Sans effet sur les concepts et les textures.',
      default: true,
    },
    {
      name: 'pixelArt',
      type: 'boolean',
      label: 'Convertir en pixel art',
      description: 'Ajoute une version passée dans l’outil Pixel art de Forge (non-IA).',
      default: false,
    },
    {
      name: 'spriteSize',
      type: 'integer',
      label: 'Taille du sprite',
      description: 'Plus grand côté du pixel art, en pixels. Sert seulement avec la conversion.',
      default: 64,
      min: 16,
      max: 256,
      advanced: true,
    },
    {
      name: 'paletteColors',
      type: 'integer',
      label: 'Couleurs du pixel art',
      description: 'Nombre de couleurs du pixel art. Sert seulement avec la conversion.',
      default: 16,
      min: 2,
      max: 64,
      advanced: true,
    },
    seedParam,
  ],
  presets: [
    {
      name: 'Sprite pixel art',
      params: {
        prompt: 'a brave knight with a blue cape and a round shield, side view',
        pixelArt: true,
      },
    },
    {
      name: 'Objet d’inventaire',
      params: {
        prompt: 'a health potion, round glass bottle, glowing red liquid, cork',
        style: 'icon',
      },
    },
    {
      name: 'Icône pixel art 32 px',
      params: {
        prompt: 'a golden key with a ruby in its handle',
        style: 'icon',
        pixelArt: true,
        spriteSize: 32,
        paletteColors: 12,
      },
    },
    {
      name: 'Planche de personnage',
      params: {
        prompt: 'a young female blacksmith, leather apron, short red hair, heavy hammer',
        style: 'characterSheet',
        format: 'landscape',
      },
    },
    {
      name: 'Décor',
      params: {
        prompt: 'an underground dwarven forge, rivers of lava, giant anvils, stone bridges',
        style: 'concept',
        format: 'landscape',
      },
    },
    {
      name: 'Texture de pierre',
      params: { prompt: 'mossy cobblestone pavement, hand-painted', style: 'tile' },
    },
    {
      name: 'Image source pour la 3D',
      params: {
        prompt: 'a wooden treasure chest with iron bands, three-quarter view, whole object visible',
        style: 'icon',
      },
    },
  ],
  costUnits: 5,
  timeoutSeconds: 900,
  license: {
    code: 'Apache-2.0 (Z-Image et diffusers)',
    weights: 'Apache-2.0',
    notes:
      'Licences indiquées sur les pages officielles, vérifiées le 2026-12-22. Voir docs/models.md.',
  },
});

const chatterbox = defineModel({
  id: 'resemble/chatterbox-multilingual',
  version: '3.0.0',
  name: 'Chatterbox Multilingual V3 (voix IA)',
  description:
    'Lit un texte en 23 langues, avec la voix intégrée ou d’après un court extrait vocal que vous ' +
    'avez le droit d’utiliser. Chaque fichier contient le filigrane inaudible PerTh du modèle. ' +
    NOT_VALIDATED,
  kind: 'ai',
  availability: 'experimental',
  studio: 'voice',
  task: 'text-to-speech',
  minInputs: 0,
  maxInputs: 1,
  inputMimeTypes: ['audio/wav', 'audio/mpeg', 'audio/ogg'],
  outputMimeTypes: ['audio/wav'],
  params: [
    {
      name: 'text',
      type: 'text',
      label: 'Texte à dire',
      description: 'Un saut de ligne marque une pause plus longue.',
      default: '',
      maxLength: 5000,
      placeholder: 'Approche, voyageur. La forge est encore chaude.',
      control: 'multiline',
    },
    languageParam(
      Object.keys(LANGUAGE_NAMES),
      'Langue du texte, et de préférence de l’extrait vocal.',
    ),
    {
      name: 'voiceConsent',
      type: 'boolean',
      label: 'J’ai le droit d’utiliser cette voix',
      description:
        'Obligatoire avec un extrait vocal : c’est votre voix, ou la personne a donné son accord ' +
        'explicite pour cet usage.',
      default: false,
    },
    {
      name: 'exaggeration',
      type: 'integer',
      label: 'Expressivité (%)',
      description: '50 est neutre. Au-delà de 70, le ton devient théâtral et le débit s’accélère.',
      default: 50,
      min: 25,
      max: 200,
    },
    {
      name: 'cfgWeight',
      type: 'integer',
      label: 'Fidélité au texte et au rythme (%)',
      description:
        'Vers 30, le débit ralentit. 0 réduit l’accent quand l’extrait est dans une autre langue.',
      default: 50,
      min: 0,
      max: 100,
    },
    {
      name: 'pauseMs',
      type: 'integer',
      label: 'Pause entre les passages (ms)',
      description:
        'Les textes longs sont lus par passages. La pause double entre deux paragraphes.',
      default: 350,
      min: 0,
      max: 2000,
      advanced: true,
    },
    {
      name: 'temperature',
      type: 'integer',
      label: 'Variation (%)',
      description: 'Plus haut : interprétation plus variée, mais moins stable.',
      default: 80,
      min: 30,
      max: 150,
      advanced: true,
    },
    seedParam,
  ],
  presets: [
    {
      name: 'Narrateur',
      params: {
        text: 'Il y a bien longtemps, au cœur de la montagne, une flamme refusait de mourir.',
        exaggeration: 45,
        cfgWeight: 40,
        pauseMs: 500,
      },
    },
    {
      name: 'Marchand',
      params: {
        text: 'Entrez, entrez ! Regardez-moi cette lame : jamais elle ne vous trahira.',
        exaggeration: 75,
        cfgWeight: 40,
      },
    },
    {
      name: 'Boss menaçant',
      params: {
        text: 'Tu as osé réveiller le feu ancien. Il ne restera de toi que des cendres.',
        exaggeration: 90,
        cfgWeight: 30,
      },
    },
    {
      name: 'Tutoriel',
      params: {
        text: 'Appuyez sur la touche de saut pour franchir le précipice. Vous pouvez aussi courir.',
        exaggeration: 50,
        cfgWeight: 50,
      },
    },
  ],
  costUnits: 5,
  timeoutSeconds: 1200,
  license: {
    code: 'MIT',
    weights: 'MIT',
    notes:
      'Projet archivé par Resemble AI en août 2026 : plus de maintenance. Vérifié le 2026-12-22. ' +
      'Voir docs/models.md.',
  },
});

const trellis = defineModel({
  id: 'microsoft/trellis-2',
  version: '2.0.0',
  name: 'TRELLIS.2 (image → 3D IA)',
  description:
    'Transforme l’image d’un objet en modèle 3D complet au format GLB, avec couleurs, métal et ' +
    'rugosité (PBR). Donnez une image détourée ou sur fond uni. ' +
    NOT_VALIDATED,
  kind: 'ai',
  availability: 'experimental',
  studio: 'model3d',
  task: 'image-to-3d',
  minInputs: 1,
  maxInputs: 1,
  inputMimeTypes: IMAGE_INPUTS,
  outputMimeTypes: ['model/gltf-binary'],
  params: [
    {
      name: 'resolution',
      type: 'enum',
      label: 'Finesse de génération',
      description:
        'Une grille plus fine donne plus de détails, mais demande plus de temps et de mémoire.',
      default: '1024',
      options: ['512', '1024', '1536'],
      optionLabels: ['512³ (rapide)', '1024³ (recommandé)', '1536³ (maximum)'],
    },
    {
      name: 'textureSize',
      type: 'enum',
      label: 'Taille des textures',
      description: 'Côté des textures de couleur et de métal/rugosité, en pixels.',
      default: '2048',
      options: ['1024', '2048', '4096'],
      optionLabels: ['1024', '2048', '4096'],
    },
    {
      name: 'triangleBudget',
      type: 'integer',
      label: 'Budget de triangles',
      description: 'Nombre maximal de triangles visé après simplification.',
      default: 50_000,
      min: 1_000,
      max: 500_000,
    },
    {
      name: 'removeBackground',
      type: 'boolean',
      label: 'Détourer l’image',
      description: 'Retire un fond uni ou dégradé. Inutile si l’image est déjà transparente.',
      default: true,
    },
    seedParam,
  ],
  presets: [
    {
      name: 'Aperçu rapide',
      params: { resolution: '512', textureSize: '1024', triangleBudget: 20_000 },
    },
    { name: 'Objet de jeu mobile', params: { textureSize: '1024', triangleBudget: 8_000 } },
    { name: 'Objet de jeu PC', params: { textureSize: '2048', triangleBudget: 50_000 } },
    {
      name: 'Détail maximal',
      params: { resolution: '1536', textureSize: '4096', triangleBudget: 300_000 },
    },
  ],
  costUnits: 20,
  timeoutSeconds: 1800,
  license: {
    code: 'MIT (TRELLIS.2, CuMesh, FlexGEMM)',
    weights: 'MIT ; encodeur d’image DINOv3 : licence DINOv3 de Meta, à accepter sur Hugging Face',
    notes:
      'RMBG-2.0 et nvdiffrast, réservés à un usage non commercial, sont écartés et remplacés par le ' +
      'code de Forge. Vérifié le 2026-12-22. Voir docs/models.md.',
  },
});

const triposr = definePlanned({
  id: 'stabilityai/triposr',
  name: 'TripoSR (image → 3D)',
  description: 'Reconstruction 3D mono-image. Nécessite un worker GPU — non intégré.',
  kind: 'ai',
  studio: 'model3d',
  task: 'image-to-3d',
  inputMimeTypes: ['image/png', 'image/jpeg'],
  outputMimeTypes: ['model/gltf-binary'],
  license: {
    code: 'MIT',
    weights: 'MIT (à re-vérifier avant intégration)',
    notes: 'Voir docs/models.md.',
  },
});

export const aiModels: readonly CatalogModel[] = [aceStep, zImage, chatterbox, trellis, triposr];
