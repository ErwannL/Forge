/** Detection of non-image formats from their content. The client-declared type is ignored. */
export const MEDIA_EXTENSIONS = {
  'audio/wav': 'wav',
  'audio/mpeg': 'mp3',
  'audio/ogg': 'ogg',
  'audio/midi': 'mid',
  'model/gltf-binary': 'glb',
  'application/zip': 'zip',
  'application/json': 'json',
} as const;
export type MediaMime = keyof typeof MEDIA_EXTENSIONS;

/** Formats a user may upload as a reference. */
export const INPUT_MEDIA: readonly MediaMime[] = [
  'audio/wav',
  'audio/mpeg',
  'audio/ogg',
  'model/gltf-binary',
];

export interface SniffedMedia {
  mime: MediaMime;
  durationMs: number | null;
}

export function sniffMedia(buf: Buffer): SniffedMedia | null {
  const magic = buf.toString('latin1', 0, 4);
  if (magic === 'RIFF' && buf.toString('latin1', 8, 12) === 'WAVE') {
    const durationMs = wavDuration(buf);
    return durationMs === null ? null : { mime: 'audio/wav', durationMs };
  }
  if (magic === 'OggS') return { mime: 'audio/ogg', durationMs: oggDuration(buf) };
  if (magic === 'MThd') return { mime: 'audio/midi', durationMs: null };
  // GLB: the header repeats the total length, which catches truncated uploads.
  if (magic === 'glTF') {
    const valid =
      buf.length >= 20 && buf.readUInt32LE(4) === 2 && buf.readUInt32LE(8) === buf.length;
    return valid ? { mime: 'model/gltf-binary', durationMs: null } : null;
  }
  if (magic === 'PK\x03\x04') return { mime: 'application/zip', durationMs: null };
  const mp3 = mp3Duration(buf);
  if (mp3 !== null) return { mime: 'audio/mpeg', durationMs: mp3 };
  return isJsonContainer(buf) ? { mime: 'application/json', durationMs: null } : null;
}

function wavDuration(buf: Buffer): number | null {
  let byteRate = 0;
  for (let pos = 12; pos + 8 <= buf.length;) {
    const id = buf.toString('latin1', pos, pos + 4);
    const size = buf.readUInt32LE(pos + 4);
    if (id === 'fmt ' && pos + 20 <= buf.length) byteRate = buf.readUInt32LE(pos + 16);
    if (id === 'data') {
      const available = Math.min(size, buf.length - pos - 8);
      return byteRate > 0 ? Math.round((available / byteRate) * 1000) : null;
    }
    pos += 8 + size + (size % 2);
  }
  return null;
}

/** Duration from the granule position of the last page; Opus granules always run at 48 kHz. */
function oggDuration(buf: Buffer): number | null {
  const vorbis = buf.indexOf('\x01vorbis', 0, 'latin1');
  let rate = 0;
  if (vorbis >= 0 && vorbis < 200 && vorbis + 16 <= buf.length)
    rate = buf.readUInt32LE(vorbis + 12);
  else if (buf.subarray(0, 200).includes('OpusHead')) rate = 48_000;
  const last = buf.lastIndexOf('OggS', buf.length, 'latin1');
  if (!rate || last + 14 > buf.length) return null;
  return Math.round((Number(buf.readBigUInt64LE(last + 6)) / rate) * 1000);
}

const BITRATES_V1 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
const BITRATES_V2 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];
const RATES_V1 = [44_100, 48_000, 32_000];

/** Walks MPEG layer III frames. Returns null unless several consecutive frames are valid. */
function mp3Duration(buf: Buffer): number | null {
  let pos = 0;
  if (buf.length > 10 && buf.toString('latin1', 0, 3) === 'ID3') {
    const [a = 0, b = 0, c = 0, d = 0] = buf.subarray(6, 10);
    pos = 10 + ((a << 21) | (b << 14) | (c << 7) | d);
  }
  let frames = 0;
  let seconds = 0;
  while (pos + 4 <= buf.length) {
    const h = buf.readUInt32BE(pos);
    const version = (h >>> 19) & 3;
    const layer = (h >>> 17) & 3;
    const bitrateIndex = (h >>> 12) & 15;
    const baseRate = RATES_V1[(h >>> 10) & 3];
    if (h >>> 21 !== 0x7ff || version === 1 || layer !== 1 || !baseRate) break;
    const v1 = version === 3;
    const bitrate = (v1 ? BITRATES_V1 : BITRATES_V2)[bitrateIndex];
    if (!bitrate) break;
    const rate = v1 ? baseRate : baseRate / (version === 2 ? 2 : 4);
    const samples = v1 ? 1152 : 576;
    pos += Math.floor(((samples / 8) * bitrate * 1000) / rate) + ((h >>> 9) & 1);
    seconds += samples / rate;
    frames++;
  }
  return frames >= 3 ? Math.round(seconds * 1000) : null;
}

function isJsonContainer(buf: Buffer): boolean {
  if (buf[0] !== 0x7b && buf[0] !== 0x5b) return false;
  try {
    JSON.parse(buf.toString('utf8'));
    return true;
  } catch {
    return false;
  }
}
