interface Format {
  name: string;
  /** What people do with it. */
  use: string;
}

const FORMATS: Record<string, Format> = {
  'image/png': { name: 'Image PNG', use: 'sans perte' },
  'image/jpeg': { name: 'Image JPEG', use: 'compressée' },
  'image/webp': { name: 'Image WebP', use: 'compressée' },
  'image/gif': { name: 'Animation GIF', use: 'aperçu animé' },
  'audio/wav': { name: 'Audio WAV', use: 'sans perte' },
  'audio/mpeg': { name: 'Audio MP3', use: 'compressé' },
  'audio/ogg': { name: 'Audio OGG', use: 'compressé' },
  'audio/midi': { name: 'Partition MIDI', use: 'à éditer dans un séquenceur' },
  'model/gltf-binary': { name: 'Modèle 3D GLB', use: 'Blender, Unity, Godot' },
  'application/zip': { name: 'Archive ZIP', use: 'tous les fichiers' },
  'application/json': { name: 'Données JSON', use: 'pour l’intégration' },
};

export function formatName(mime: string): string {
  return FORMATS[mime]?.name ?? 'Fichier';
}

export function formatUse(mime: string): string | null {
  return FORMATS[mime]?.use ?? null;
}

/** Formats the viewer can show; the others are download only. */
export const isViewable = (mime: string): boolean =>
  /^image\//.test(mime) ||
  ['audio/wav', 'audio/mpeg', 'audio/ogg', 'model/gltf-binary'].includes(mime);

export function formatDuration(ms: number): string {
  if (ms < 10_000) return `${(ms / 1000).toLocaleString('fr-FR', { maximumFractionDigits: 1 })} s`;
  const total = Math.round(ms / 1000);
  if (total < 60) return `${total} s`;
  return `${Math.floor(total / 60)} min ${String(total % 60).padStart(2, '0')} s`;
}

export function formatWhen(iso: string, now = Date.now()): string {
  const minutes = Math.floor((now - Date.parse(iso)) / 60_000);
  if (minutes < 1) return 'à l’instant';
  if (minutes < 60) return `il y a ${minutes} min`;
  if (minutes < 60 * 24) return `il y a ${Math.floor(minutes / 60)} h`;
  return new Date(iso).toLocaleDateString('fr-FR', { day: 'numeric', month: 'short' });
}
