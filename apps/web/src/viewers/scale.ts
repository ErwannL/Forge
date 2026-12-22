export interface Size {
  width: number;
  height: number;
}

/** Zoom factor plus the offset of the image centre from the stage centre, in CSS pixels. */
export interface View {
  scale: number;
  x: number;
  y: number;
}

const MIN_SCALE = 0.02;
const MAX_SCALE = 64;
const SMOOTH_STEP = 1.25;

/** Sprites, icons, tiles and sprite sheets: small on every side, or a thin strip of small frames. */
export function isPixelArtSize({ width, height }: Size): boolean {
  if (width <= 0 || height <= 0) return false;
  const longest = Math.max(width, height);
  return longest <= 256 || (Math.min(width, height) <= 128 && longest <= 4096);
}

/** Counts distinct colours in RGBA data and stops as soon as `limit` is passed. */
export function hasFewColours(rgba: Uint8ClampedArray, limit: number): boolean {
  const pixels = new Uint32Array(rgba.buffer, rgba.byteOffset, rgba.byteLength >> 2);
  const seen = new Set<number>();
  for (const pixel of pixels) {
    seen.add(pixel);
    if (seen.size > limit) return false;
  }
  return true;
}

/**
 * Scale that shows the whole image. Pixel art grows by whole device pixels, so every source pixel
 * covers the same square; other images are never enlarged past their real size.
 */
export function fitScale(image: Size, stage: Size, dpr: number, pixelArt: boolean): number {
  if (image.width <= 0 || image.height <= 0 || stage.width <= 0 || stage.height <= 0) return 1;
  const contain = Math.min(stage.width / image.width, stage.height / image.height);
  if (!pixelArt) return Math.min(1, contain);
  const devicePixels = Math.floor(contain * dpr + 1e-6);
  return devicePixels >= 1 ? Math.min(MAX_SCALE, devicePixels / dpr) : contain;
}

export function clampScale(scale: number, dpr: number, pixelArt: boolean): number {
  const bounded = Math.min(MAX_SCALE, Math.max(MIN_SCALE, scale));
  if (!pixelArt || bounded * dpr < 1) return bounded;
  return Math.round(bounded * dpr) / dpr;
}

/** Next zoom level for the buttons, the keyboard and the wheel. */
export function stepScale(
  scale: number,
  direction: 1 | -1,
  dpr: number,
  pixelArt: boolean,
): number {
  const next = direction > 0 ? scale * SMOOTH_STEP : scale / SMOOTH_STEP;
  if (!pixelArt) return clampScale(next, dpr, false);
  const current = scale * dpr;
  const target = next * dpr;
  if (direction > 0) {
    return Math.min(MAX_SCALE, Math.max(Math.floor(current + 1e-6) + 1, Math.round(target)) / dpr);
  }
  if (current > 1 + 1e-6) {
    return Math.max(1, Math.min(Math.ceil(current - 1e-6) - 1, Math.round(target))) / dpr;
  }
  return clampScale(next, dpr, true);
}

/** Changes the scale and keeps the image point under (px, py) in place. */
export function zoomAt(view: View, scale: number, px: number, py: number): View {
  const ratio = scale / view.scale;
  return { scale, x: px - (px - view.x) * ratio, y: py - (py - view.y) * ratio };
}

/** Centres an axis that fits and keeps the edges of a larger image within reach. */
export function clampPan(view: View, image: Size, stage: Size): View {
  const limit = (side: number, room: number) => {
    const overflow = (side * view.scale - room) / 2;
    return overflow > 0 ? overflow + 32 : 0;
  };
  const maxX = limit(image.width, stage.width);
  const maxY = limit(image.height, stage.height);
  return {
    scale: view.scale,
    x: Math.min(maxX, Math.max(-maxX, view.x)),
    y: Math.min(maxY, Math.max(-maxY, view.y)),
  };
}
