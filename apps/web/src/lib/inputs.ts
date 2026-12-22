import type { AssetDto, ModelDto, ModelParamDto } from '@forge/shared';
import type { Values } from './params.js';

type Family = 'image' | 'audio' | 'model3d' | 'other';

const EXTENSIONS: Record<string, string[]> = {
  'image/png': ['png'],
  'image/jpeg': ['jpg', 'jpeg'],
  'image/webp': ['webp'],
  'image/gif': ['gif'],
  'audio/wav': ['wav'],
  'audio/mpeg': ['mp3'],
  'audio/ogg': ['ogg', 'oga', 'opus'],
  'model/gltf-binary': ['glb'],
};

const FAMILY_NOUN: Record<Family, { one: string; many: string; feminine: boolean }> = {
  image: { one: 'image', many: 'images', feminine: true },
  audio: { one: 'fichier audio', many: 'fichiers audio', feminine: false },
  model3d: { one: 'modèle 3D', many: 'modèles 3D', feminine: false },
  other: { one: 'fichier', many: 'fichiers', feminine: false },
};

function familyOf(mime: string): Family {
  if (mime.startsWith('image/')) return 'image';
  if (mime.startsWith('audio/')) return 'audio';
  return mime.startsWith('model/') ? 'model3d' : 'other';
}

function nounFor(m: ModelDto) {
  const families = new Set(m.inputMimeTypes.map(familyOf));
  const [only] = families;
  return FAMILY_NOUN[families.size === 1 && only ? only : 'other'];
}

/** « une image », « 2 fichiers audio »… */
export function countNoun(m: ModelDto, n: number): string {
  const noun = nounFor(m);
  return n === 1 ? `${noun.feminine ? 'une' : 'un'} ${noun.one}` : `${n} ${noun.many}`;
}

export function requirementText(m: ModelDto): string {
  if (m.minInputs === 0) {
    return m.maxInputs === 1 ? 'Facultatif' : `Facultatif, jusqu’à ${m.maxInputs}`;
  }
  if (m.minInputs === m.maxInputs) {
    return m.minInputs === 1 ? 'Obligatoire' : `${m.minInputs} obligatoires`;
  }
  return `De ${m.minInputs} à ${m.maxInputs}`;
}

/** Value of the file input `accept` attribute; extensions cover GLB, which has no OS type. */
export function acceptAttribute(m: ModelDto): string {
  return m.inputMimeTypes
    .flatMap((t) => [t, ...(EXTENSIONS[t] ?? []).map((e) => `.${e}`)])
    .join(',');
}

export function formatList(m: ModelDto): string {
  return [...new Set(m.inputMimeTypes.map((t) => (EXTENSIONS[t]?.[0] ?? t).toUpperCase()))].join(
    ', ',
  );
}

/** Early feedback only: the API inspects the real content of the file. */
export function acceptsFile(m: ModelDto, file: Pick<File, 'name' | 'type'>): boolean {
  if (m.inputMimeTypes.includes(file.type)) return true;
  const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
  return m.inputMimeTypes.some((t) => EXTENSIONS[t]?.includes(ext));
}

export const acceptsAsset = (m: ModelDto, a: Pick<AssetDto, 'mimeType'>): boolean =>
  m.maxInputs > 0 && m.inputMimeTypes.includes(a.mimeType);

/** Adds or removes an input; when the model is full the last slot is replaced. */
export function toggleInput(m: ModelDto, current: string[], id: string): string[] {
  if (current.includes(id)) return current.filter((i) => i !== id);
  return [...current.slice(0, m.maxInputs - 1), id];
}

/** The text a model works from: its first plain multiline field, when nothing is prefilled. */
export function promptParam(m: ModelDto): ModelParamDto | undefined {
  return m.params.find((p) => p.control === 'multiline' && !p.advanced && p.default === '');
}

export function promptHint(m: ModelDto): string {
  return m.studio === 'voice' ? 'Écrivez le texte à faire dire' : 'Décrivez ce que vous voulez';
}

/** Why the form cannot be sent yet, or null when it is ready. */
export function missingReason(m: ModelDto, values: Values, inputIds: string[]): string | null {
  if (inputIds.length < m.minInputs) {
    return `Ajoutez ${countNoun(m, m.minInputs - inputIds.length)} pour continuer.`;
  }
  const prompt = promptParam(m);
  if (prompt && String(values[prompt.name] ?? '').trim() === '') {
    return `${promptHint(m)}.`;
  }
  return null;
}
