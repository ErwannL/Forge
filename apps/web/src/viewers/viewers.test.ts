import {
  Box3,
  BoxGeometry,
  Group,
  Mesh,
  MeshBasicMaterial,
  PerspectiveCamera,
  Vector3,
} from 'three';
import { describe, expect, it, vi } from 'vitest';

import { resolveFormat } from './dispatch';
import { describeTime, formatDimensions, formatPercent, formatTime } from './format';
import { boundsOf, framingDistance, measureModel } from './modelStats';
import { computePeaks, resamplePeaks, spectrumBars } from './peaks';
import {
  clampPan,
  clampScale,
  fitScale,
  hasFewColours,
  isPixelArtSize,
  stepScale,
  zoomAt,
} from './scale';
import { releaseSoundFocus, takeSoundFocus } from './soundFocus';

describe('resolveFormat', () => {
  it.each([
    ['image/png', 'a.png', 'image', 'PNG'],
    ['image/webp; charset=binary', 'a', 'image', 'WEBP'],
    ['audio/x-wav', 'a.wav', 'audio', 'WAV'],
    ['audio/mpeg', 'a.mp3', 'audio', 'MP3'],
    ['model/gltf-binary', 'a.glb', 'model', 'GLB'],
    ['audio/midi', 'a.mid', 'file', 'MIDI'],
    ['application/octet-stream', 'a.GLB', 'model', 'GLB'],
    ['', 'notes.xyz', 'file', 'XYZ'],
    ['application/pdf', 'faux.png', 'file', 'PNG'],
    ['', 'sans-extension', 'file', 'FICHIER'],
  ])('%s %s', (mime, name, kind, badge) => {
    expect(resolveFormat(mime, name)).toMatchObject({ kind, badge });
  });
});

describe('format', () => {
  it('formats times', () => {
    expect(formatTime(7.29)).toBe('0:07');
    expect(formatTime(3725)).toBe('1:02:05');
    expect(formatTime(59.96, true)).toBe('0:59,9');
    expect(formatTime(Number.NaN)).toBe('0:00');
    expect(describeTime(61)).toBe('1 minute 1 seconde');
    expect(describeTime(2.55)).toBe('2,5 secondes');
  });

  it('chooses readable units', () => {
    expect(formatDimensions([1.2, 0.5, 2])).toBe('1,2 × 0,5 × 2\u202fm');
    expect(formatDimensions([0.12, 0.05, 0.2])).toBe('12 × 5 × 20\u202fcm');
    expect(formatPercent(0.391)).toBe('39\u202f%');
  });
});

describe('peaks', () => {
  it('keeps a single-sample transient and the energy', async () => {
    const samples = new Float32Array(10_000);
    samples[5_555] = -0.9;
    const peaks = await computePeaks([samples, new Float32Array(10_000).fill(0.1)], 100);
    expect(peaks.min[55]).toBeCloseTo(-0.9);
    expect(peaks.max[55]).toBeCloseTo(0.1);
    expect(peaks.rms[10]).toBeCloseTo(Math.sqrt(0.005));
    const folded = resamplePeaks(peaks, 10);
    expect(folded.min[5]).toBeCloseTo(-0.9);
    expect(folded.min[4]).toBe(0);
    expect(resamplePeaks(peaks, 250).max).toHaveLength(250);
  });

  it('handles empty and very short sounds', async () => {
    expect((await computePeaks([], 50)).max).toEqual(new Float32Array(1));
    expect((await computePeaks([new Float32Array([0.5, -0.5])], 50)).max).toHaveLength(2);
  });

  it('gives the thread back on long files and can be cancelled', async () => {
    const controller = new AbortController();
    const work = computePeaks([new Float32Array(5_000_000)], 1_000, controller.signal);
    controller.abort();
    await expect(work).rejects.toThrow();
  });

  it('puts a tone in the right spectrum bar', () => {
    const bins = new Uint8Array(1024);
    bins[Math.round((1000 / 24_000) * 1024)] = 255;
    const bars = spectrumBars(bins, 48_000, 28);
    const bar = Math.floor((28 * Math.log(1000 / 40)) / Math.log(16_000 / 40));
    expect(bars[bar]).toBe(1);
    expect(bars.filter((level) => level > 0)).toHaveLength(1);
  });
});

describe('scale', () => {
  const stage = { width: 800, height: 400 };

  it('detects pixel art', () => {
    expect(isPixelArtSize({ width: 64, height: 64 })).toBe(true);
    expect(isPixelArtSize({ width: 1024, height: 64 })).toBe(true);
    expect(isPixelArtSize({ width: 1024, height: 768 })).toBe(false);
    expect(hasFewColours(new Uint8ClampedArray(4_000), 1)).toBe(true);
    expect(
      hasFewColours(
        Uint8ClampedArray.from({ length: 400 }, (_, i) => i % 251),
        8,
      ),
    ).toBe(false);
  });

  it('fits pixel art on whole device pixels only', () => {
    expect(fitScale({ width: 48, height: 48 }, stage, 1, true)).toBe(8);
    const scale = fitScale({ width: 48, height: 48 }, stage, 1.5, true);
    expect(scale * 1.5).toBeCloseTo(12);
    expect(fitScale({ width: 1600, height: 32 }, stage, 1, true)).toBe(0.5);
  });

  it('never enlarges a photo to fit', () => {
    expect(fitScale({ width: 300, height: 300 }, stage, 1, false)).toBe(1);
    expect(fitScale({ width: 1600, height: 800 }, stage, 1, false)).toBe(0.5);
  });

  it('steps through whole factors in both directions', () => {
    expect(stepScale(1, 1, 1, true)).toBe(2);
    expect(stepScale(8, 1, 1, true)).toBe(10);
    expect(stepScale(2, -1, 1, true)).toBe(1);
    expect(stepScale(0.5, 1, 2, true)).toBe(1);
    expect(stepScale(64, 1, 1, true)).toBe(64);
    expect(clampScale(3.4, 1, true)).toBe(3);
  });

  it('zooms around the pointer and keeps the image within reach', () => {
    const view = zoomAt({ scale: 1, x: 10, y: 0 }, 2, 100, 50);
    expect((100 - view.x) / view.scale).toBeCloseTo(90);
    expect(clampPan({ scale: 1, x: 500, y: 9 }, { width: 100, height: 900 }, stage)).toEqual({
      scale: 1,
      x: 0,
      y: 9,
    });
  });
});

describe('sound focus', () => {
  it('pauses the previous player', () => {
    const first = { pause: vi.fn() };
    const second = { pause: vi.fn() };
    takeSoundFocus(first);
    takeSoundFocus(second);
    expect(first.pause).toHaveBeenCalledOnce();
    releaseSoundFocus(first);
    takeSoundFocus(first);
    expect(second.pause).toHaveBeenCalledOnce();
    releaseSoundFocus(first);
  });
});

describe('model measures', () => {
  it('counts geometry and measures the transformed size', () => {
    const mesh = new Mesh(new BoxGeometry(1, 2, 3), new MeshBasicMaterial());
    mesh.scale.setScalar(2);
    const root = new Group().add(mesh);
    const stats = measureModel(root, boundsOf(root));
    expect(stats).toMatchObject({ triangles: 12, vertices: 24, materials: 1, size: [2, 4, 6] });
    expect(boundsOf(new Group()).isEmpty()).toBe(false);
  });

  it.each([0.5, 1, 2.2])('frames the whole box at aspect %s, at any turn', (aspect) => {
    const size = new Vector3(3, 1, 0.4);
    const direction = new Vector3(0.6, 0.4, 1).normalize();
    const camera = new PerspectiveCamera(32, aspect, 0.01, 100);
    camera.position.copy(direction).multiplyScalar(framingDistance(size, direction, 32, aspect));
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();
    const box = new Box3().setFromCenterAndSize(new Vector3(), size);
    for (let turn = 0; turn < 6; turn += 0.7) {
      for (const x of [box.min.x, box.max.x]) {
        for (const y of [box.min.y, box.max.y]) {
          const corner = new Vector3(x, y, box.max.z)
            .applyAxisAngle(new Vector3(0, 1, 0), turn)
            .project(camera);
          expect(Math.abs(corner.x)).toBeLessThan(1.02);
          expect(Math.abs(corner.y)).toBeLessThan(1.02);
        }
      }
    }
  });
});
