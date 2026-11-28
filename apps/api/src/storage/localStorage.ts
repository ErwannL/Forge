import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { mkdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import { dirname, resolve, sep } from 'node:path';
import type { Readable } from 'node:stream';
import { assertSafeKey, type Storage, type StoredObject } from './storage.js';

/** Filesystem-backed storage for development and single-node deployments. */
export class LocalStorage implements Storage {
  private readonly root: string;

  constructor(root: string) {
    this.root = resolve(root);
  }

  private pathFor(key: string): string {
    assertSafeKey(key);
    const full = resolve(this.root, key);
    if (!full.startsWith(this.root + sep)) throw new Error('Path traversal rejected');
    return full;
  }

  async put(key: string, data: Buffer): Promise<StoredObject> {
    const path = this.pathFor(key);
    await mkdir(dirname(path), { recursive: true });
    // Write to a temp file then rename, so readers never observe partial content.
    const tmp = `${path}.tmp-${process.pid}-${Date.now()}`;
    await writeFile(tmp, data, { flag: 'wx' });
    await rename(tmp, path);
    return { key, sizeBytes: data.length, sha256: createHash('sha256').update(data).digest('hex') };
  }

  read(key: string): Promise<Buffer> {
    return readFile(this.pathFor(key));
  }

  async stream(key: string): Promise<Readable> {
    const path = this.pathFor(key);
    await stat(path); // surface ENOENT before the response starts streaming
    return createReadStream(path);
  }

  async delete(key: string): Promise<void> {
    await rm(this.pathFor(key), { force: true });
  }
}
