export type ViewerKind = 'image' | 'audio' | 'model' | 'file';

export interface FileFormat {
  kind: ViewerKind;
  /** Short badge, for example "GLB". */
  badge: string;
  /** Human name shown to the user, in French. */
  label: string;
}

const FORMATS: Record<string, FileFormat> = {
  'image/png': { kind: 'image', badge: 'PNG', label: 'Image PNG' },
  'image/jpeg': { kind: 'image', badge: 'JPEG', label: 'Image JPEG' },
  'image/webp': { kind: 'image', badge: 'WEBP', label: 'Image WebP' },
  'image/gif': { kind: 'image', badge: 'GIF', label: 'Animation GIF' },
  'audio/wav': { kind: 'audio', badge: 'WAV', label: 'Audio WAV' },
  'audio/mpeg': { kind: 'audio', badge: 'MP3', label: 'Audio MP3' },
  'audio/ogg': { kind: 'audio', badge: 'OGG', label: 'Audio Ogg Vorbis' },
  'model/gltf-binary': { kind: 'model', badge: 'GLB', label: 'Modèle 3D GLB' },
  'audio/midi': { kind: 'file', badge: 'MIDI', label: 'Partition MIDI' },
  'application/zip': { kind: 'file', badge: 'ZIP', label: 'Archive ZIP' },
  'application/json': { kind: 'file', badge: 'JSON', label: 'Données JSON' },
};

const MIME_ALIASES: Record<string, string> = {
  'image/jpg': 'image/jpeg',
  'audio/x-wav': 'audio/wav',
  'audio/wave': 'audio/wav',
  'audio/vnd.wave': 'audio/wav',
  'audio/mp3': 'audio/mpeg',
  'application/ogg': 'audio/ogg',
  'audio/mid': 'audio/midi',
  'audio/x-midi': 'audio/midi',
  'audio/sp-midi': 'audio/midi',
  'application/x-midi': 'audio/midi',
  'application/x-zip-compressed': 'application/zip',
};

const EXTENSION_MIMES: Record<string, string> = {
  png: 'image/png',
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg',
  webp: 'image/webp',
  gif: 'image/gif',
  wav: 'audio/wav',
  mp3: 'audio/mpeg',
  ogg: 'audio/ogg',
  glb: 'model/gltf-binary',
  mid: 'audio/midi',
  midi: 'audio/midi',
  zip: 'application/zip',
  json: 'application/json',
};

export function fileExtension(filename: string): string {
  return /\.([a-z0-9]{1,8})$/i.exec(filename)?.[1]?.toLowerCase() ?? '';
}

/** Resolves the viewer from the MIME type; the extension only helps when the type is unknown. */
export function resolveFormat(mimeType: string, filename: string): FileFormat {
  const mime = (mimeType.split(';')[0] ?? '').trim().toLowerCase();
  const extension = fileExtension(filename);
  const known =
    FORMATS[MIME_ALIASES[mime] ?? mime] ??
    (mime === '' || mime === 'application/octet-stream'
      ? FORMATS[EXTENSION_MIMES[extension] ?? '']
      : undefined);
  if (known) return known;
  const badge = extension ? extension.toUpperCase().slice(0, 5) : 'FICHIER';
  return {
    kind: 'file',
    badge,
    label: extension ? `Fichier ${extension.toUpperCase()}` : 'Fichier',
  };
}
