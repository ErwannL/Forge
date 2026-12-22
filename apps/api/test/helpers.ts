import { mkdtemp } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { deflateSync } from 'node:zlib';
import type { FastifyInstance } from 'fastify';
import { buildApp } from '../src/app.js';
import { loadConfig, type Config } from '../src/config.js';
import { migrate } from '../src/db/migrate.js';
import { createPool, type Db } from '../src/db/pool.js';
import { LocalStorage } from '../src/storage/localStorage.js';

export const WORKER_TOKEN = 'test-worker-token-0123456789abcdef0123456789';

export function testEnv(overrides: Record<string, string> = {}): NodeJS.ProcessEnv {
  const url = process.env.TEST_DATABASE_URL;
  if (!url) throw new Error('TEST_DATABASE_URL must be set to run API tests');
  return {
    NODE_ENV: 'test',
    LOG_LEVEL: 'silent',
    API_HOST: '127.0.0.1',
    API_PORT: '3999',
    DATABASE_URL: url,
    STORAGE_DRIVER: 'local',
    STORAGE_LOCAL_DIR: '/unused',
    CORS_ORIGINS: 'http://localhost:5173',
    ALLOW_REGISTRATION: 'true',
    SESSION_TTL_HOURS: '1',
    COOKIE_SECURE: 'false',
    WORKER_TOKEN,
    JOB_LEASE_SECONDS: '30',
    JOB_MAX_ATTEMPTS: '2',
    JOB_REAPER_INTERVAL_SECONDS: '5',
    UPLOAD_MAX_BYTES: '200000',
    OUTPUT_MAX_BYTES: '400000',
    UPLOAD_MAX_PIXELS: '4000000',
    QUOTA_DAILY_UNITS: '5',
    QUOTA_MAX_ACTIVE_JOBS: '3',
    RATE_LIMIT_PER_MINUTE: '10000',
    AUTH_RATE_LIMIT_PER_MINUTE: '10000',
    SPENDING_KILL_SWITCH: 'false',
    ...overrides,
  };
}

export interface Harness {
  app: FastifyInstance;
  db: Db;
  config: Config;
  close: () => Promise<void>;
}

export async function setup(overrides: Record<string, string> = {}): Promise<Harness> {
  const config = loadConfig(testEnv(overrides));
  const db = createPool(config.DATABASE_URL);
  await db.query('DROP SCHEMA public CASCADE; CREATE SCHEMA public;');
  await migrate(db);
  const dir = await mkdtemp(join(tmpdir(), 'forge-test-'));
  const app = await buildApp(config, db, new LocalStorage(dir));
  await app.ready();
  return {
    app,
    db,
    config,
    close: async () => {
      await app.close();
      await db.end();
    },
  };
}

/** A user session: cookie plus the CSRF header the web client sends. */
export interface Session {
  headers: Record<string, string>;
}

export async function signUp(app: FastifyInstance, email: string): Promise<Session> {
  const res = await app.inject({
    method: 'POST',
    url: '/v1/auth/register',
    payload: { email, password: 'correct horse battery' },
  });
  if (res.statusCode !== 201) throw new Error(`register failed: ${res.body}`);
  const cookie = res.cookies.find((c) => c.name === 'forge_session');
  if (!cookie) throw new Error('no session cookie');
  return { headers: { cookie: `forge_session=${cookie.value}`, 'x-forge-client': 'web' } };
}

/** Builds a valid RGB PNG without any image library. */
export function makePng(width: number, height: number): Buffer {
  const crcTable = Array.from({ length: 256 }, (_, n) => {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    return c >>> 0;
  });
  const crc = (buf: Buffer) => {
    let c = 0xffffffff;
    for (const b of buf) c = (crcTable[(c ^ b) & 0xff] as number) ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type: string, data: Buffer) => {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length);
    const td = Buffer.concat([Buffer.from(type, 'ascii'), data]);
    const c = Buffer.alloc(4);
    c.writeUInt32BE(crc(td));
    return Buffer.concat([len, td, c]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  const raw = Buffer.alloc((width * 3 + 1) * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const o = y * (width * 3 + 1) + 1 + x * 3;
      raw[o] = (x * 255) / width;
      raw[o + 1] = (y * 255) / height;
      raw[o + 2] = 128;
    }
  }
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', ihdr),
    chunk('IDAT', deflateSync(raw)),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

export function multipart(filename: string, contentType: string, data: Buffer) {
  const boundary = '----forgetest' + Math.random().toString(16).slice(2);
  const body = Buffer.concat([
    Buffer.from(
      `--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="${filename}"\r\nContent-Type: ${contentType}\r\n\r\n`,
    ),
    data,
    Buffer.from(`\r\n--${boundary}--\r\n`),
  ]);
  return {
    payload: body,
    headers: { 'content-type': `multipart/form-data; boundary=${boundary}` },
  };
}

export async function createProject(
  app: FastifyInstance,
  s: Session,
  name = 'Demo',
): Promise<string> {
  const res = await app.inject({
    method: 'POST',
    url: '/v1/projects',
    headers: s.headers,
    payload: { name },
  });
  if (res.statusCode !== 201) throw new Error(`project failed: ${res.body}`);
  return res.json<{ id: string }>().id;
}

export async function uploadPng(
  app: FastifyInstance,
  s: Session,
  projectId: string,
): Promise<string> {
  const mp = multipart('ref.png', 'image/png', makePng(16, 16));
  const res = await app.inject({
    method: 'POST',
    url: `/v1/projects/${projectId}/assets`,
    headers: { ...s.headers, ...mp.headers },
    payload: mp.payload,
  });
  if (res.statusCode !== 201) throw new Error(`upload failed: ${res.body}`);
  return res.json<{ id: string }>().id;
}

export const workerHeaders = { authorization: `Bearer ${WORKER_TOKEN}` };
