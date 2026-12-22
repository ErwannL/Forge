import {
  type AssetDto,
  isTerminal,
  type JobDto,
  type ModelDto,
  type ProjectDto,
  type UsageDto,
} from '@forge/shared';
import { useCallback, useEffect, useRef, useState } from 'react';
import { api, ApiError } from '../api.js';
import { describeError } from '../lib/errors.js';

const POLL_MS = 2000;
const MAX_ASSET_PAGES = 5;

const newestFirst = (a: JobDto, b: JobDto) =>
  b.createdAt.localeCompare(a.createdAt) || b.id.localeCompare(a.id);

export function mergeJobs(current: JobDto[], incoming: JobDto[]): JobDto[] {
  const byId = new Map([...current, ...incoming].map((j) => [j.id, j]));
  return [...byId.values()].sort(newestFirst);
}

const linkedIds = (jobs: JobDto[]) =>
  jobs.flatMap((j) => [...j.inputAssetIds, ...j.outputAssetIds]);

/** Loads the newest assets, then whatever else the given jobs refer to. */
async function loadAssets(
  projectId: string,
  jobs: JobDto[],
  known: ReadonlyMap<string, AssetDto>,
  gone: Set<string>,
): Promise<Map<string, AssetDto>> {
  const assets = new Map(known);
  const missing = () => linkedIds(jobs).filter((id) => !assets.has(id) && !gone.has(id));
  let cursor: string | undefined;
  for (let page = 0; page < MAX_ASSET_PAGES; page++) {
    const res = await api.listAssets(projectId, cursor);
    for (const a of res.items) assets.set(a.id, a);
    cursor = res.nextCursor ?? undefined;
    if (!cursor || missing().length === 0) break;
  }
  // Deleted assets stay referenced by their jobs; they answer 404 and are shown as unavailable.
  const ids = [...new Set(missing())].slice(0, 20);
  const rest = await Promise.allSettled(ids.map(api.getAsset));
  rest.forEach((r, i) => {
    if (r.status === 'fulfilled') assets.set(r.value.id, r.value);
    else if (r.reason instanceof ApiError && r.reason.status === 404) gone.add(ids[i] as string);
  });
  return assets;
}

interface Loaded {
  project: ProjectDto;
  models: ModelDto[];
}

export function useProjectData(projectId: string) {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [assets, setAssets] = useState<ReadonlyMap<string, AssetDto>>(new Map());
  const [jobs, setJobs] = useState<JobDto[]>([]);
  const [usage, setUsage] = useState<UsageDto | null>(null);
  const [cursor, setCursor] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const assetsRef = useRef(assets);
  const jobsRef = useRef(jobs);
  const gone = useRef(new Set<string>());

  const putAssets = useCallback((next: ReadonlyMap<string, AssetDto>) => {
    assetsRef.current = next;
    setAssets(next);
  }, []);
  const putJobs = useCallback((incoming: JobDto[]) => {
    jobsRef.current = mergeJobs(jobsRef.current, incoming);
    setJobs(jobsRef.current);
  }, []);

  const load = useCallback(async () => {
    setError(null);
    try {
      const [project, models, page, use] = await Promise.all([
        api.getProject(projectId),
        api.listModels(),
        api.listJobs(projectId),
        api.usage(),
      ]);
      putAssets(await loadAssets(projectId, page.items, assetsRef.current, gone.current));
      putJobs(page.items);
      setCursor(page.nextCursor);
      setUsage(use);
      setLoaded({ project, models: models.items });
    } catch (err) {
      setError(describeError(err));
    }
  }, [projectId, putAssets, putJobs]);

  useEffect(() => {
    void load();
  }, [load]);

  /** Light refresh: files and usage are only fetched again when a job has moved to an end. */
  const refresh = useCallback(async () => {
    const page = await api.listJobs(projectId);
    const before = new Map(jobsRef.current.map((j) => [j.id, j.status]));
    const finished = page.items.some((j) => isTerminal(j.status) && before.get(j.id) !== j.status);
    if (finished) {
      const [next, use] = await Promise.all([
        loadAssets(projectId, page.items, assetsRef.current, gone.current),
        api.usage(),
      ]);
      putAssets(next);
      setUsage(use);
    }
    putJobs(page.items);
    setError(null);
  }, [projectId, putAssets, putJobs]);

  // Poll only while some job can still change state. Chained timers never overlap requests.
  const hasActive = jobs.some((j) => !isTerminal(j.status));
  useEffect(() => {
    if (!hasActive) return;
    let timer = 0;
    let stopped = false;
    const tick = async () => {
      try {
        await refresh();
      } catch (err) {
        setError(describeError(err));
      }
      if (!stopped) timer = window.setTimeout(() => void tick(), POLL_MS);
    };
    timer = window.setTimeout(() => void tick(), POLL_MS);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [hasActive, refresh]);

  const addJob = useCallback(
    (job: JobDto) => {
      putJobs([job]);
      api.usage().then(setUsage, () => undefined);
    },
    [putJobs],
  );

  const addAsset = useCallback(
    (asset: AssetDto) => putAssets(new Map(assetsRef.current).set(asset.id, asset)),
    [putAssets],
  );

  const loadMore = useCallback(async () => {
    if (!cursor) return;
    try {
      const page = await api.listJobs(projectId, cursor);
      putAssets(await loadAssets(projectId, page.items, assetsRef.current, gone.current));
      putJobs(page.items);
      setCursor(page.nextCursor);
    } catch (err) {
      setError(describeError(err));
    }
  }, [projectId, cursor, putAssets, putJobs]);

  return {
    loaded,
    assets,
    jobs,
    usage,
    error,
    hasMore: cursor !== null,
    load,
    refresh,
    addJob,
    addAsset,
    loadMore,
    setError,
  };
}
