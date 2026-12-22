import { MODEL_STUDIOS, type ModelDto, type ModelStudio } from '@forge/shared';

export interface StudioInfo {
  id: ModelStudio;
  label: string;
  /** Shown above the form, tells what the studio produces. */
  tagline: string;
  /** Used in sentences: « Aucun modèle pour … ». */
  noun: string;
}

const INFO: Record<ModelStudio, Omit<StudioInfo, 'id'>> = {
  sprite: {
    label: 'Sprites',
    tagline: 'Pixel art, personnages et animations prêts pour le moteur de jeu.',
    noun: 'les sprites',
  },
  texture: {
    label: 'Textures',
    tagline: 'Matières raccordables et leurs cartes de rendu.',
    noun: 'les textures',
  },
  model3d: {
    label: '3D',
    tagline: 'Volumes, voxels et reliefs exportés en GLB.',
    noun: 'la 3D',
  },
  music: {
    label: 'Musique',
    tagline: 'Boucles et morceaux composés à partir de vos réglages.',
    noun: 'la musique',
  },
  sfx: {
    label: 'Bruitages',
    tagline: 'Impacts, ambiances et sons d’interface.',
    noun: 'les bruitages',
  },
  voice: {
    label: 'Voix',
    tagline: 'Un texte lu à voix haute, pour vos dialogues et narrations.',
    noun: 'la voix',
  },
};

export const STUDIOS: readonly StudioInfo[] = MODEL_STUDIOS.map((id) => ({ id, ...INFO[id] }));

export function studioInfo(id: ModelStudio): StudioInfo {
  return { id, ...INFO[id] };
}

export function parseStudio(value: string | null): ModelStudio | null {
  return MODEL_STUDIOS.find((s) => s === value) ?? null;
}

export const isUsable = (m: ModelDto): boolean => m.availability !== 'planned';

/** Models a user can pick first, planned ones last; the catalog order is otherwise kept. */
export function studioModels(models: ModelDto[], studio: ModelStudio) {
  const own = models.filter((m) => m.studio === studio);
  return { usable: own.filter(isUsable), planned: own.filter((m) => !isUsable(m)) };
}

/** The model asked for in the URL, otherwise the first one that works out of the box. */
export function pickModel(usable: ModelDto[], wanted: string | null): ModelDto | undefined {
  return (
    usable.find((m) => m.id === wanted) ??
    usable.find((m) => m.availability === 'available' && m.kind === 'algorithmic') ??
    usable[0]
  );
}
