// @vitest-environment jsdom
import type { AssetDto, JobDto, ModelDto } from '@forge/shared';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { WorkspacePage } from '../pages/WorkspacePage.js';
import { SessionContext } from '../session.js';
import { makeAsset, makeJob, makeModel, seed } from '../testing/fixtures.js';

vi.mock('../viewers/AssetViewer.js', () => ({
  AssetViewer: (p: { filename: string; variant: string }) => (
    <img alt={p.filename} data-variant={p.variant} />
  ),
}));

const music = makeModel({
  id: 'forge/music',
  name: 'Compositeur',
  studio: 'music',
  minInputs: 0,
  maxInputs: 0,
  inputMimeTypes: [],
  params: [seed],
  presets: [],
});
const voice = makeModel({
  id: 'kokoro',
  name: 'Kokoro',
  studio: 'voice',
  kind: 'ai',
  availability: 'experimental',
  minInputs: 0,
  maxInputs: 0,
  inputMimeTypes: [],
  params: [],
  presets: [],
});
const voxel = makeModel({ id: 'forge/voxel', name: 'Voxels', studio: 'model3d' });
const triposr = makeModel({
  id: 'triposr',
  name: 'TripoSR',
  studio: 'texture',
  kind: 'ai',
  availability: 'planned',
});

interface Sent {
  body: { modelId: string; params: Record<string, unknown>; inputAssetIds: string[] };
  key: string;
}

let sent: Sent[];
let jobs: JobDto[];
let assets: AssetDto[];
let createJob: () => Response;

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });

function serve(url: string, init: RequestInit): Response {
  const path = url.split('?')[0];
  const page = (items: unknown[]) => json({ items, nextCursor: null });
  if (path === '/v1/models') {
    const models: ModelDto[] = [makeModel(), music, voice, voxel, triposr];
    return json({ items: models });
  }
  if (path === '/v1/usage')
    return json({ unitsUsed: 3, unitsLimit: 200, activeJobs: 0, activeJobsLimit: 5 });
  if (path === '/v1/projects/p1/jobs') return page(jobs);
  if (path === '/v1/projects/p1/assets') return page(assets);
  if (path === '/v1/projects/p1') return json({ id: 'p1', name: 'Brume' });
  if (path === '/v1/jobs') {
    sent.push({
      body: JSON.parse(String(init.body)) as Sent['body'],
      key: (init.headers as Record<string, string>)['idempotency-key'] ?? '',
    });
    return createJob();
  }
  return json({ error: { code: 'not_found', message: 'x' } }, 404);
}

function open(query: string) {
  const user = { id: 'u', email: 'a@b.fr', role: 'user' as const, createdAt: '' };
  render(
    <SessionContext.Provider value={{ user, logout: async () => undefined }}>
      <MemoryRouter initialEntries={[`/projects/p1${query}`]}>
        <Routes>
          <Route path="/projects/:projectId" element={<WorkspacePage />} />
        </Routes>
      </MemoryRouter>
    </SessionContext.Provider>,
  );
}

const submitButton = () => screen.getByRole<HTMLButtonElement>('button', { name: /^Générer/ });
const seedInput = () => screen.getByRole<HTMLInputElement>('textbox', { name: 'Graine, valeur' });

beforeEach(() => {
  sent = [];
  assets = [makeAsset(), makeAsset({ id: 'o1', kind: 'output', filename: 'sprite.png' })];
  jobs = [makeJob()];
  createJob = () => json(makeJob({ id: `new${sent.length}`, modelId: 'forge/music' }), 202);
  vi.stubGlobal('fetch', async (url: string, init: RequestInit) => serve(url, init));
  vi.stubGlobal('matchMedia', () => ({ matches: false, addEventListener: () => undefined }));
  vi.stubGlobal('scrollTo', () => undefined);
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('studio', () => {
  it('runs a model that needs no file and then prepares another seed', async () => {
    open('?studio=music');
    await screen.findByRole('heading', { name: 'Musique' });
    expect(screen.queryByText(/Importer/)).toBeNull();
    const before = seedInput().value;
    fireEvent.click(submitButton());
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]?.body).toMatchObject({ params: { seed: Number(before) }, inputAssetIds: [] });
    await waitFor(() => expect(seedInput().value).not.toBe(before));
  });

  it('keeps a locked seed', async () => {
    open('?studio=music');
    fireEvent.click(await screen.findByRole('button', { name: 'Garder cette graine' }));
    const before = seedInput().value;
    fireEvent.click(submitButton());
    await waitFor(() => expect(submitButton().disabled).toBe(false));
    expect(sent).toHaveLength(1);
    expect(seedInput().value).toBe(before);
  });

  it('reuses the idempotency key for a retry, not for other settings', async () => {
    createJob = () => json({ error: { code: 'internal', message: 'Panne' } }, 500);
    open('?studio=music');
    await screen.findByRole('heading', { name: 'Musique' });
    fireEvent.click(submitButton());
    expect((await screen.findByRole('alert')).textContent).toContain('Panne');
    fireEvent.click(submitButton());
    await waitFor(() => expect(sent).toHaveLength(2));
    expect(sent[1]).toEqual(sent[0]);
    await waitFor(() => expect(submitButton().disabled).toBe(false));
    fireEvent.click(screen.getByRole('button', { name: 'Tirer une autre graine' }));
    fireEvent.click(submitButton());
    await waitFor(() => expect(sent).toHaveLength(3));
    expect(sent[2]?.key).not.toBe(sent[0]?.key);
  });

  it('asks for a source, then sends the chosen project file and preset', async () => {
    open('');
    expect((await screen.findByText('Ajoutez une image pour continuer.')).id).toBeTruthy();
    expect(submitButton().disabled).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: 'sprite.png' }));
    fireEvent.click(screen.getByRole('button', { name: 'Icône' }));
    fireEvent.click(submitButton());
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]?.body.inputAssetIds).toEqual(['o1']);
    expect(sent[0]?.body.params).toMatchObject({ size: 32, palette: 'gb' });
  });

  it('refuses a file of the wrong format without calling the API', async () => {
    open('');
    const input = await screen.findByTestId('file-input');
    fireEvent.change(input, { target: { files: [new File(['x'], 'notes.txt')] } });
    expect((await screen.findByRole('alert')).textContent).toContain('PNG, JPG');
  });

  it('explains what is missing when the server blocks AI models', async () => {
    createJob = () => json({ error: { code: 'spending_disabled', message: 'x' } }, 503);
    open('?studio=voice');
    await screen.findByText(/Sans worker, la demande reste en attente/);
    fireEvent.click(submitButton());
    const notice = await screen.findByRole('alert');
    expect(notice.textContent).toContain('SPENDING_KILL_SWITCH=false');
    expect(notice.textContent).toContain('kokoro');
    expect(submitButton().disabled).toBe(true);
  });

  it('explains studios without a usable model', async () => {
    open('?studio=texture');
    expect(await screen.findByText('Aucun modèle utilisable pour les textures')).toBeTruthy();
    expect(screen.queryByRole('button', { name: /^Générer/ })).toBeNull();
  });

  it('sends a result to another studio and describes its settings in words', async () => {
    open('');
    const stage = await screen.findByRole('article');
    expect(within(stage).getByText('Console portable')).toBeTruthy();
    expect(stage.textContent).not.toContain('palette=');
    fireEvent.click(within(stage).getByRole('button', { name: 'Utiliser comme source' }));
    fireEvent.click(within(stage).getByRole('button', { name: /Voxels/ }));
    await screen.findByRole('heading', { name: '3D' });
    expect(screen.getByRole('button', { name: 'Retirer sprite.png' })).toBeTruthy();
    expect(submitButton().disabled).toBe(false);
  });

  it('regenerates with the same or another seed', async () => {
    createJob = () => json(makeJob({ id: `new${sent.length}` }), 202);
    open('');
    fireEvent.click(await screen.findByRole('button', { name: 'Régénérer à l’identique' }));
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]?.body.params).toEqual(jobs[0]?.params);
    expect(sent[0]?.body.inputAssetIds).toEqual(['a1']);
    fireEvent.click(await screen.findByRole('button', { name: 'Nouvelle variante' }));
    await waitFor(() => expect(sent).toHaveLength(2));
    expect(sent[1]?.body.params).toMatchObject({ size: 32, palette: 'gb' });
    expect(sent[1]?.body.params.seed).not.toBe(jobs[0]?.params.seed);
  });

  it('shows why a generation failed', async () => {
    jobs = [
      makeJob({
        status: 'failed',
        outputAssetIds: [],
        error: { code: 'timeout', message: 'too long' },
      }),
    ];
    open('');
    expect(await screen.findByText(/a dépassé sa durée maximale/)).toBeTruthy();
  });
});
