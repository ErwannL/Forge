import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { findModel } from '../src/catalog/catalog.js';
import { createJob } from '../src/jobs/jobService.js';
import {
  createProject,
  type Harness,
  makePng,
  multipart,
  type Session,
  setup,
  signUp,
  uploadPng,
  workerHeaders,
} from './helpers.js';

type Response = Awaited<ReturnType<typeof submit>>;

let h: Harness;
let s: Session;
let projectId: string;
let assetId: string;
let n = 0;

beforeAll(async () => {
  h = await setup();
});
afterAll(() => h.close());
beforeEach(async () => {
  // Each test starts with an empty queue so claims only see this test's jobs.
  await h.db.query(`UPDATE jobs SET status = 'cancelled' WHERE status IN ('queued', 'running')`);
  s = await signUp(h.app, `user${++n}@example.com`);
  projectId = await createProject(h.app, s);
  assetId = await uploadPng(h.app, s, projectId);
});

const W = 'worker-a';

async function submit(extra: Record<string, unknown> = {}, headers: Record<string, string> = {}) {
  return h.app.inject({
    method: 'POST',
    url: '/v1/jobs',
    headers: { ...s.headers, ...headers },
    payload: {
      projectId,
      modelId: 'forge/pixelate',
      params: { spriteSize: 32 },
      inputAssetIds: [assetId],
      ...extra,
    },
  });
}

async function claim(workerId = W) {
  return h.app.inject({
    method: 'POST',
    url: '/internal/v1/worker/claim',
    headers: workerHeaders,
    payload: { workerId, models: ['forge/pixelate'] },
  });
}

async function worker(path: string, payload: Record<string, unknown>) {
  return h.app.inject({
    method: 'POST',
    url: `/internal/v1/worker${path}`,
    headers: workerHeaders,
    payload,
  });
}

async function usage() {
  return (await h.app.inject({ method: 'GET', url: '/v1/usage', headers: s.headers })).json<{
    unitsUsed: number;
  }>();
}

async function getJob(id: string) {
  return (await h.app.inject({ method: 'GET', url: `/v1/jobs/${id}`, headers: s.headers })).json();
}

async function uploadOutput(jobId: string, workerId = W) {
  const mp = multipart('out.png', 'image/png', makePng(4, 4));
  return h.app.inject({
    method: 'POST',
    url: `/internal/v1/worker/jobs/${jobId}/outputs?workerId=${workerId}`,
    headers: { ...workerHeaders, ...mp.headers },
    payload: mp.payload,
  });
}

describe('job submission', () => {
  it('creates a queued job with validated defaults and debits once', async () => {
    const res = await submit();
    expect(res.statusCode).toBe(202);
    const job = res.json();
    expect(job).toMatchObject({ status: 'queued', modelVersion: '2.0.1', attempts: 0 });
    const defaults = findModel('forge/pixelate')?.paramsSchema.parse({});
    expect(job.params).toEqual({ ...defaults, spriteSize: 32 });
    expect((await usage()).unitsUsed).toBe(1);
  });

  it('replays an idempotent request without a second debit', async () => {
    const key = { 'idempotency-key': 'orqea-card-42-attempt' };
    const first = await submit({}, key);
    const second = await submit({}, key);
    expect(second.statusCode).toBe(200);
    expect(second.json().id).toBe(first.json().id);
    expect((await usage()).unitsUsed).toBe(1);
    const reused = await submit({ params: { spriteSize: 48 } }, key);
    expect(reused.statusCode).toBe(409);
  });

  it('rejects planned models, unknown params and foreign inputs', async () => {
    expect((await submit({ modelId: 'stabilityai/triposr' })).json().error.code).toBe(
      'model_unavailable',
    );
    expect((await submit({ params: { spriteSize: 1000 } })).statusCode).toBe(400);
    expect((await submit({ params: { shell: 'rm' } })).statusCode).toBe(400);
    const other = await signUp(h.app, `other${n}@example.com`);
    const otherProject = await createProject(h.app, other);
    const otherAsset = await uploadPng(h.app, other, otherProject);
    expect((await submit({ inputAssetIds: [otherAsset] })).statusCode).toBe(404);
  });

  it('enforces the active-jobs limit and the daily quota', async () => {
    for (let i = 0; i < 3; i++) expect((await submit()).statusCode).toBe(202);
    expect((await submit()).json().error.code).toBe('too_many_active_jobs');
    // Finish the three jobs, then two more fit before the 5-unit daily quota is reached.
    for (let i = 0; i < 3; i++) {
      const job = (await claim()).json();
      await uploadOutput(job.id);
      await worker(`/jobs/${job.id}/complete`, { workerId: W });
    }
    expect((await submit()).statusCode).toBe(202);
    expect((await submit()).statusCode).toBe(202);
    expect((await submit()).json().error.code).toBe('quota_exceeded');
  });
});

describe('worker protocol', () => {
  it('runs the full happy path and exposes a downloadable result', async () => {
    const jobId = (await submit()).json().id;
    const claimed = await claim();
    expect(claimed.statusCode).toBe(200);
    expect(claimed.json()).toMatchObject({ id: jobId, attempt: 1, inputAssetIds: [assetId] });
    expect((await claim('worker-b')).statusCode).toBe(204);

    const input = await h.app.inject({
      method: 'GET',
      url: `/internal/v1/worker/jobs/${jobId}/inputs/${assetId}?workerId=${W}`,
      headers: workerHeaders,
    });
    expect(input.statusCode).toBe(200);

    const hb = await worker(`/jobs/${jobId}/heartbeat`, { workerId: W, stage: 'processing' });
    expect(hb.json()).toEqual({ cancelRequested: false });
    expect((await getJob(jobId)).stage).toBe('processing');

    expect((await worker(`/jobs/${jobId}/complete`, { workerId: W })).json().error.code).toBe(
      'no_output',
    );
    expect((await uploadOutput(jobId)).statusCode).toBe(201);
    expect((await uploadOutput(jobId, 'worker-b')).statusCode).toBe(409);
    expect(
      (await worker(`/jobs/${jobId}/complete`, { workerId: W, metrics: { ms: 12 } })).statusCode,
    ).toBe(200);

    const job = await getJob(jobId);
    expect(job).toMatchObject({ status: 'succeeded', stage: null });
    expect(job.outputAssetIds).toHaveLength(1);
    const out = await h.app.inject({
      method: 'GET',
      url: `/v1/assets/${job.outputAssetIds[0]}`,
      headers: s.headers,
    });
    expect(out.json()).toMatchObject({
      kind: 'output',
      sourceJobId: jobId,
      parentAssetId: assetId,
    });

    const events = await h.app.inject({
      method: 'GET',
      url: `/v1/jobs/${jobId}/events`,
      headers: s.headers,
    });
    expect(events.json().items.map((e: { to: string }) => e.to)).toEqual([
      'queued',
      'running',
      'succeeded',
    ]);
    // Terminal states are final.
    expect(
      (
        await worker(`/jobs/${jobId}/fail`, {
          workerId: W,
          error: { code: 'model_error', message: 'x', retryable: false },
        })
      ).statusCode,
    ).toBe(409);
  });

  it('rejects requests without the worker token', async () => {
    const res = await h.app.inject({
      method: 'POST',
      url: '/internal/v1/worker/claim',
      payload: { workerId: W, models: ['forge/pixelate'] },
    });
    expect(res.statusCode).toBe(401);
    const user = await h.app.inject({
      method: 'POST',
      url: '/internal/v1/worker/claim',
      headers: s.headers,
      payload: { workerId: W, models: ['forge/pixelate'] },
    });
    expect(user.statusCode).toBe(401);
  });

  it('retries retryable failures, then fails and refunds', async () => {
    const jobId = (await submit()).json().id;
    await claim();
    await uploadOutput(jobId);
    const first = await worker(`/jobs/${jobId}/fail`, {
      workerId: W,
      error: { code: 'worker_error', message: 'oom', retryable: true },
    });
    expect(first.json().status).toBe('queued');
    const requeued = await getJob(jobId);
    expect(requeued).toMatchObject({ attempts: 1, outputAssetIds: [] });
    expect((await claim()).json().attempt).toBe(2);
    const second = await worker(`/jobs/${jobId}/fail`, {
      workerId: W,
      error: { code: 'worker_error', message: 'oom', retryable: true },
    });
    expect(second.json().status).toBe('failed');
    expect((await getJob(jobId)).error).toEqual({ code: 'worker_error', message: 'oom' });
    expect((await usage()).unitsUsed).toBe(0);
  });

  it('cancels queued jobs immediately and running jobs cooperatively', async () => {
    const queued = (await submit()).json().id;
    const c1 = await h.app.inject({
      method: 'POST',
      url: `/v1/jobs/${queued}/cancel`,
      headers: s.headers,
    });
    expect(c1.json().status).toBe('cancelled');

    const running = (await submit()).json().id;
    await claim();
    const c2 = await h.app.inject({
      method: 'POST',
      url: `/v1/jobs/${running}/cancel`,
      headers: s.headers,
    });
    expect(c2.json()).toMatchObject({ status: 'running', cancelRequested: true });
    expect(
      (await worker(`/jobs/${running}/heartbeat`, { workerId: W, stage: null })).json()
        .cancelRequested,
    ).toBe(true);
    expect((await worker(`/jobs/${running}/cancelled`, { workerId: W })).json().status).toBe(
      'cancelled',
    );
    expect((await usage()).unitsUsed).toBe(0);
  });

  it('reaper requeues expired leases and fails timed-out jobs', async () => {
    const jobId = (await submit()).json().id;
    await claim();
    await h.db.query(
      `UPDATE jobs SET lease_expires_at = now() - interval '1 second' WHERE id = $1`,
      [jobId],
    );
    expect(await h.app.deps.workers.reap()).toBe(1);
    expect(await getJob(jobId)).toMatchObject({
      status: 'queued',
      error: { code: 'lease_expired' },
    });
    // A worker that lost its lease cannot complete the job anymore.
    expect((await worker(`/jobs/${jobId}/complete`, { workerId: W })).json().error.code).toBe(
      'lease_lost',
    );

    await claim();
    await h.db.query(`UPDATE jobs SET started_at = now() - interval '1 hour' WHERE id = $1`, [
      jobId,
    ]);
    await h.app.deps.workers.reap();
    expect(await getJob(jobId)).toMatchObject({ status: 'failed', error: { code: 'timeout' } });
  });
});

describe('model catalog', () => {
  it('lists the catalog with honest availability', async () => {
    const res = await h.app.inject({ method: 'GET', url: '/v1/models' });
    const models = res.json().items as { id: string; availability: string; kind: string }[];
    expect(models.find((m) => m.id === 'forge/pixelate')).toMatchObject({
      availability: 'available',
      kind: 'algorithmic',
    });
    // No AI model has been validated on a GPU yet: none may be advertised as available.
    expect(models.filter((m) => m.kind === 'ai').every((m) => m.availability !== 'available')).toBe(
      true,
    );
  });
});

describe('input rules', () => {
  it('accepts models without input and enforces the number of inputs', async () => {
    const music = await submit({ modelId: 'forge/music', params: {}, inputAssetIds: [] });
    expect(music.statusCode).toBe(202);
    const extra = await submit({ modelId: 'forge/music', params: {} });
    expect(extra.json().error.code).toBe('invalid_inputs');
    const missing = await submit({ inputAssetIds: [] });
    expect(missing.json().error.code).toBe('invalid_inputs');
  });

  it('pages through jobs without skipping any', async () => {
    const ids = [];
    for (let i = 0; i < 3; i++) ids.push((await submit()).json().id);
    const seen: string[] = [];
    let cursor: string | null = null;
    do {
      const page: Response = await h.app.inject({
        method: 'GET',
        url: `/v1/projects/${projectId}/jobs?limit=1${cursor ? `&cursor=${cursor}` : ''}`,
        headers: s.headers,
      });
      seen.push(...page.json().items.map((j: { id: string }) => j.id));
      cursor = page.json().nextCursor;
    } while (cursor);
    expect(seen).toEqual(ids.reverse());
  });
});

describe('spending kill switch', () => {
  it('blocks AI models until the owner enables them', async () => {
    const blocked = { ...h.config, SPENDING_KILL_SWITCH: true };
    await expect(
      createJob(h.db, blocked, {
        ownerId: projectId,
        projectId,
        modelId: 'tongyi/z-image-turbo',
        params: {},
        inputAssetIds: [],
        externalRef: null,
        idempotencyKey: null,
      }),
    ).rejects.toMatchObject({ code: 'spending_disabled' });
  });
});

describe('concurrency', () => {
  it('creates a single job and a single debit for simultaneous identical requests', async () => {
    const key = { 'idempotency-key': 'parallel-submission-key' };
    const results = await Promise.all(Array.from({ length: 5 }, () => submit({}, key)));
    const ids = new Set(results.map((r) => r.json().id));
    expect(ids.size).toBe(1);
    expect(results.filter((r) => r.statusCode === 202)).toHaveLength(1);
    expect((await usage()).unitsUsed).toBe(1);
  });

  it('never lets two workers claim the same job', async () => {
    await submit();
    const claims = await Promise.all([claim('w1'), claim('w2'), claim('w3')]);
    expect(claims.filter((c) => c.statusCode === 200)).toHaveLength(1);
  });
});
