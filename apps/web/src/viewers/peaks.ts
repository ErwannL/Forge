export interface Peaks {
  /** Per bucket extremes and energy, over all channels. */
  min: Float32Array;
  max: Float32Array;
  rms: Float32Array;
}

/** Samples scanned before giving the main thread back (a few milliseconds of work). */
const CHUNK_SAMPLES = 1 << 20;

const yieldToPage = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

/**
 * Reduces decoded channels to `buckets` columns. The work is cut into chunks so that a long file
 * never blocks the page. Every sample is read, so short transients stay visible.
 */
export async function computePeaks(
  channels: readonly Float32Array[],
  buckets: number,
  signal?: AbortSignal,
): Promise<Peaks> {
  const length = channels[0]?.length ?? 0;
  const count = Math.max(1, Math.min(Math.floor(buckets), Math.max(1, length)));
  const peaks: Peaks = {
    min: new Float32Array(count),
    max: new Float32Array(count),
    rms: new Float32Array(count),
  };
  if (length === 0) return peaks;
  let scanned = 0;
  for (let bucket = 0; bucket < count; bucket += 1) {
    const start = Math.floor((bucket * length) / count);
    const end = Math.max(start + 1, Math.floor(((bucket + 1) * length) / count));
    let low = Infinity;
    let high = -Infinity;
    let energy = 0;
    for (const channel of channels) {
      for (let index = start; index < end; index += 1) {
        const sample = channel[index] ?? 0;
        if (sample < low) low = sample;
        if (sample > high) high = sample;
        energy += sample * sample;
      }
    }
    peaks.min[bucket] = low;
    peaks.max[bucket] = high;
    peaks.rms[bucket] = Math.sqrt(energy / ((end - start) * channels.length));
    scanned += (end - start) * channels.length;
    if (scanned >= CHUNK_SAMPLES) {
      scanned = 0;
      await yieldToPage();
      signal?.throwIfAborted();
    }
  }
  return peaks;
}

/** Folds the peaks into the number of columns that the canvas can show. */
export function resamplePeaks(peaks: Peaks, columns: number): Peaks {
  const source = peaks.max.length;
  const count = Math.max(1, Math.floor(columns));
  const out: Peaks = {
    min: new Float32Array(count),
    max: new Float32Array(count),
    rms: new Float32Array(count),
  };
  for (let column = 0; column < count; column += 1) {
    const start = Math.min(source - 1, Math.floor((column * source) / count));
    const end = Math.max(start + 1, Math.floor(((column + 1) * source) / count));
    let low = Infinity;
    let high = -Infinity;
    let energy = 0;
    for (let index = start; index < end; index += 1) {
      low = Math.min(low, peaks.min[index] ?? 0);
      high = Math.max(high, peaks.max[index] ?? 0);
      energy += (peaks.rms[index] ?? 0) ** 2;
    }
    out.min[column] = low;
    out.max[column] = high;
    out.rms[column] = Math.sqrt(energy / (end - start));
  }
  return out;
}

/** Averages FFT bins (0-255) into logarithmically spaced bars, normalised to 0-1. */
export function spectrumBars(bins: Uint8Array, sampleRate: number, bars: number): number[] {
  const nyquist = sampleRate / 2;
  const low = 40;
  const high = Math.min(16_000, nyquist);
  const edge = (index: number) => ((low * (high / low) ** (index / bars)) / nyquist) * bins.length;
  return Array.from({ length: bars }, (_, bar) => {
    const start = Math.min(bins.length - 1, Math.floor(edge(bar)));
    const end = Math.max(start + 1, Math.min(bins.length, Math.floor(edge(bar + 1))));
    let peak = 0;
    for (let index = start; index < end; index += 1) peak = Math.max(peak, bins[index] ?? 0);
    return peak / 255;
  });
}
