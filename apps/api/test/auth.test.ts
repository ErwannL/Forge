import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { ConfigError, loadConfig } from '../src/config.js';
import {
  createProject,
  type Harness,
  makePng,
  multipart,
  setup,
  signUp,
  uploadPng,
} from './helpers.js';

let h: Harness;
beforeAll(async () => {
  h = await setup();
});
afterAll(() => h.close());

describe('configuration', () => {
  it('rejects a missing required variable with an explicit message', () => {
    const env = { ...process.env, NODE_ENV: 'test' };
    expect(() => loadConfig(env)).toThrow(ConfigError);
  });
});

describe('authentication', () => {
  it('requires authentication for protected routes', async () => {
    const res = await h.app.inject({ method: 'GET', url: '/v1/projects' });
    expect(res.statusCode).toBe(401);
  });

  it('logs in with valid credentials and rejects invalid ones', async () => {
    await signUp(h.app, 'login@example.com');
    const bad = await h.app.inject({
      method: 'POST',
      url: '/v1/auth/login',
      payload: { email: 'login@example.com', password: 'wrong password!' },
    });
    expect(bad.statusCode).toBe(401);
    const good = await h.app.inject({
      method: 'POST',
      url: '/v1/auth/login',
      payload: { email: 'LOGIN@example.com', password: 'correct horse battery' },
    });
    expect(good.statusCode).toBe(204);
    expect(good.headers['set-cookie']).toContain('HttpOnly');
  });

  it('rejects duplicate registration', async () => {
    await signUp(h.app, 'dup@example.com');
    const res = await h.app.inject({
      method: 'POST',
      url: '/v1/auth/register',
      payload: { email: 'dup@example.com', password: 'correct horse battery' },
    });
    expect(res.statusCode).toBe(409);
  });

  it('requires the CSRF header on cookie-authenticated mutations', async () => {
    const s = await signUp(h.app, 'csrf@example.com');
    const res = await h.app.inject({
      method: 'POST',
      url: '/v1/projects',
      headers: { cookie: s.headers.cookie as string },
      payload: { name: 'x' },
    });
    expect(res.statusCode).toBe(403);
    expect(res.json().error.code).toBe('csrf_header_missing');
  });

  it('scopes API keys and lets them be revoked', async () => {
    const s = await signUp(h.app, 'keys@example.com');
    const created = await h.app.inject({
      method: 'POST',
      url: '/v1/api-keys',
      headers: s.headers,
      payload: { name: 'orqea', scopes: ['projects:read'] },
    });
    expect(created.statusCode).toBe(201);
    const { key, id } = created.json<{ key: string; id: string }>();
    const auth = { authorization: `Bearer ${key}` };
    expect(
      (await h.app.inject({ method: 'GET', url: '/v1/projects', headers: auth })).statusCode,
    ).toBe(200);
    const write = await h.app.inject({
      method: 'POST',
      url: '/v1/projects',
      headers: auth,
      payload: { name: 'x' },
    });
    expect(write.statusCode).toBe(403);
    // An API key cannot mint other API keys.
    const mint = await h.app.inject({
      method: 'POST',
      url: '/v1/api-keys',
      headers: auth,
      payload: { name: 'y', scopes: ['projects:read'] },
    });
    expect(mint.statusCode).toBe(403);
    await h.app.inject({ method: 'DELETE', url: `/v1/api-keys/${id}`, headers: s.headers });
    expect(
      (await h.app.inject({ method: 'GET', url: '/v1/projects', headers: auth })).statusCode,
    ).toBe(401);
  });
});

describe('tenant isolation', () => {
  it('hides other users projects, assets and their content', async () => {
    const alice = await signUp(h.app, 'alice@example.com');
    const bob = await signUp(h.app, 'bob@example.com');
    const projectId = await createProject(h.app, alice);
    const assetId = await uploadPng(h.app, alice, projectId);
    for (const url of [
      `/v1/projects/${projectId}`,
      `/v1/assets/${assetId}`,
      `/v1/assets/${assetId}/content`,
    ]) {
      const res = await h.app.inject({ method: 'GET', url, headers: bob.headers });
      expect(res.statusCode, url).toBe(404);
    }
    const list = await h.app.inject({ method: 'GET', url: '/v1/projects', headers: bob.headers });
    expect(list.json().items).toHaveLength(0);
  });
});

describe('uploads', () => {
  it('determines the MIME type from content, not from the client', async () => {
    const s = await signUp(h.app, 'up@example.com');
    const projectId = await createProject(h.app, s);
    const mp = multipart('../../evil.jpg', 'image/jpeg', makePng(8, 4));
    const res = await h.app.inject({
      method: 'POST',
      url: `/v1/projects/${projectId}/assets`,
      headers: { ...s.headers, ...mp.headers },
      payload: mp.payload,
    });
    expect(res.statusCode).toBe(201);
    const asset = res.json();
    expect(asset).toMatchObject({
      mimeType: 'image/png',
      width: 8,
      height: 4,
      filename: 'evil.png',
    });
    const content = await h.app.inject({
      method: 'GET',
      url: `/v1/assets/${asset.id}/content?download=1`,
      headers: s.headers,
    });
    expect(content.statusCode).toBe(200);
    expect(content.headers['content-disposition']).toContain('attachment');
    expect(content.rawPayload.equals(makePng(8, 4))).toBe(true);
  });

  it('rejects non-image content disguised as an image', async () => {
    const s = await signUp(h.app, 'evil@example.com');
    const projectId = await createProject(h.app, s);
    const mp = multipart('x.png', 'image/png', Buffer.from('<script>alert(1)</script>'));
    const res = await h.app.inject({
      method: 'POST',
      url: `/v1/projects/${projectId}/assets`,
      headers: { ...s.headers, ...mp.headers },
      payload: mp.payload,
    });
    expect(res.statusCode).toBe(415);
  });

  it('rejects files over the size limit', async () => {
    const s = await signUp(h.app, 'big@example.com');
    const projectId = await createProject(h.app, s);
    const mp = multipart(
      'big.png',
      'image/png',
      Buffer.concat([makePng(4, 4), Buffer.alloc(300_000)]),
    );
    const res = await h.app.inject({
      method: 'POST',
      url: `/v1/projects/${projectId}/assets`,
      headers: { ...s.headers, ...mp.headers },
      payload: mp.payload,
    });
    expect(res.statusCode).toBe(413);
  });
});
