import { describe, expect, it } from 'vitest';
import { inspectFile, InvalidFileError } from '../src/files/inspect.js';

function wav(seconds: number): Buffer {
  const rate = 8000;
  const data = Buffer.alloc(rate * 2 * seconds);
  const h = Buffer.alloc(44);
  h.write('RIFF', 0);
  h.writeUInt32LE(36 + data.length, 4);
  h.write('WAVEfmt ', 8);
  h.writeUInt32LE(16, 16);
  h.writeUInt16LE(1, 20);
  h.writeUInt16LE(1, 22);
  h.writeUInt32LE(rate, 24);
  h.writeUInt32LE(rate * 2, 28);
  h.writeUInt16LE(2, 32);
  h.writeUInt16LE(16, 34);
  h.write('data', 36);
  h.writeUInt32LE(data.length, 40);
  return Buffer.concat([h, data]);
}

function glb(declaredLength?: number): Buffer {
  const json = Buffer.from('{"asset":{"version":"2.0"}}  ');
  const body = Buffer.concat([json, Buffer.alloc((4 - (json.length % 4)) % 4, 0x20)]);
  const h = Buffer.alloc(20);
  h.write('glTF', 0);
  h.writeUInt32LE(2, 4);
  h.writeUInt32LE(declaredLength ?? 20 + body.length, 8);
  h.writeUInt32LE(body.length, 12);
  h.write('JSON', 16);
  return Buffer.concat([h, body]);
}

function mp3(frames: number): Buffer {
  // MPEG1 layer III, 128 kbit/s, 44.1 kHz: 417-byte frames.
  const frame = Buffer.alloc(417);
  frame.writeUInt32BE(0xfffb9000, 0);
  return Buffer.concat(Array.from({ length: frames }, () => frame));
}

describe('inspectFile', () => {
  it('recognizes audio and reads its duration', () => {
    expect(inspectFile(wav(2), 1, 'input')).toMatchObject({ mime: 'audio/wav', durationMs: 2000 });
    const m = inspectFile(mp3(100), 1, 'input');
    expect(m.mime).toBe('audio/mpeg');
    expect(m.durationMs).toBeCloseTo(2612, -1);
  });

  it('accepts complete GLB files only', () => {
    expect(inspectFile(glb(), 1, 'input').mime).toBe('model/gltf-binary');
    expect(() => inspectFile(glb(9999), 1, 'input')).toThrow(InvalidFileError);
  });

  it('reserves archives, MIDI and JSON to worker outputs', () => {
    for (const [data, mime] of [
      [Buffer.from('PK\x03\x04rest'), 'application/zip'],
      [Buffer.from('MThd\0\0\0\x06'), 'audio/midi'],
      [Buffer.from('{"frames":[]}'), 'application/json'],
    ] as const) {
      expect(inspectFile(data, 1, 'output').mime).toBe(mime);
      expect(() => inspectFile(data, 1, 'input')).toThrow(InvalidFileError);
    }
  });

  it('rejects unknown content and truncated audio', () => {
    for (const bad of ['<html></html>', '{broken', 'RIFF0000WAVE', ''])
      expect(() => inspectFile(Buffer.from(bad), 1, 'output')).toThrow(InvalidFileError);
  });
});
