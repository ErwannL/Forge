import { imageSize } from 'image-size';

export const IMAGE_MIME_TYPES = ['image/png', 'image/jpeg', 'image/webp', 'image/gif'] as const;
export type ImageMime = (typeof IMAGE_MIME_TYPES)[number];

const EXT: Record<ImageMime, string> = {
  'image/png': 'png',
  'image/jpeg': 'jpg',
  'image/webp': 'webp',
  'image/gif': 'gif',
};

export function extensionFor(mime: ImageMime): string {
  return EXT[mime];
}

/** Detects the real image type from magic bytes. The client-declared type is ignored. */
export function sniffImageMime(buf: Buffer): ImageMime | null {
  if (
    buf.length >= 8 &&
    buf.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))
  ) {
    return 'image/png';
  }
  if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return 'image/jpeg';
  if (
    buf.length >= 12 &&
    buf.toString('ascii', 0, 4) === 'RIFF' &&
    buf.toString('ascii', 8, 12) === 'WEBP'
  ) {
    return 'image/webp';
  }
  if (buf.length >= 6 && /^GIF8[79]a$/.test(buf.toString('ascii', 0, 6))) return 'image/gif';
  return null;
}

export interface InspectedImage {
  mime: ImageMime;
  width: number;
  height: number;
}

export class InvalidFileError extends Error {}

export function inspectImage(buf: Buffer, maxPixels: number): InspectedImage {
  const mime = sniffImageMime(buf);
  if (!mime) throw new InvalidFileError('Unsupported or unrecognized image format');
  let dims: { width?: number; height?: number };
  try {
    dims = imageSize(buf);
  } catch {
    throw new InvalidFileError('Corrupted image header');
  }
  const { width, height } = dims;
  if (!width || !height) throw new InvalidFileError('Image dimensions unavailable');
  if (width * height > maxPixels) throw new InvalidFileError(`Image exceeds ${maxPixels} pixels`);
  return { mime, width, height };
}

/** Produces a display-safe filename: no path separators, control chars or leading dots. */
export function safeFilename(name: string | undefined, fallbackExt: string): string {
  const base = (name ?? '').split(/[\\/]/).pop() ?? '';
  const cleaned = base
    .normalize('NFKC')
    .replace(/[^\p{L}\p{N}._ -]/gu, '_')
    .replace(/^\.+/, '')
    .slice(0, 120)
    .trim();
  const stem = cleaned.replace(/\.[^.]*$/, '') || 'file';
  return `${stem}.${fallbackExt}`;
}
