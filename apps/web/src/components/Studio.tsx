import type { AssetDto, JobDto, ModelDto, ModelStudio } from '@forge/shared';
import { isTerminal } from '@forge/shared';
import { useCallback, useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { api } from '../api.js';
import type { useProjectData } from '../hooks/useProjectData.js';
import { useSubmitJob } from '../hooks/useSubmitJob.js';
import { createDraft, type Draft, resolveInputs } from '../lib/drafts.js';
import { describeError, isSpendingDisabled } from '../lib/errors.js';
import { fitValues, withNewSeed } from '../lib/params.js';
import { parseStudio, pickModel, studioInfo, studioModels } from '../lib/studios.js';
import { EmptyStage } from './EmptyStage.js';
import { GenerateForm } from './GenerateForm.js';
import { HistoryGrid, type HistoryFilter } from './HistoryGrid.js';
import { JobAnnouncer } from './JobAnnouncer.js';
import { ModelPicker } from './ModelPicker.js';
import { ResultStage } from './ResultStage.js';
import { StudioNav } from './StudioNav.js';
import { StudioNotice } from './StudioNotice.js';
import { UsageMeter } from './UsageMeter.js';

interface Props {
  projectId: string;
  models: ModelDto[];
  data: ReturnType<typeof useProjectData>;
}

type Pane = 'setup' | 'results';

/** The creation workspace. Studio and model live in the URL, everything else is local. */
export function Studio({ projectId, models, data }: Props) {
  const { assets, jobs, usage, addAsset, addJob } = data;
  const [search, setSearch] = useSearchParams();
  const studioId = parseStudio(search.get('studio')) ?? 'sprite';
  const studio = studioInfo(studioId);
  const { usable, planned } = studioModels(models, studioId);
  const model = pickModel(usable, search.get('model'));

  const [drafts, setDrafts] = useState<Record<string, Draft>>(() =>
    Object.fromEntries(models.map((m) => [m.id, createDraft(m)])),
  );
  const [lastSource, setLastSource] = useState<string[]>([]);
  const [selectedJob, setSelectedJob] = useState<string | null>(null);
  const [filter, setFilter] = useState<HistoryFilter>(studioId);
  const [pane, setPane] = useState<Pane>('setup');
  const [spendingBlocked, setSpendingBlocked] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const { submit, busy } = useSubmitJob();
  const results = useRef<HTMLDivElement>(null);

  // Entering a studio shows its own work first.
  useEffect(() => {
    setFilter(studioId);
    setSelectedJob(null);
    document.title = `${studioInfo(studioId).label} · Forge`;
  }, [studioId]);
  useEffect(() => setFormError(null), [model?.id]);

  /** The preview sits above the history, out of sight when a tile further down is chosen. */
  function showJob(id: string) {
    setSelectedJob(id);
    results.current?.scrollTo?.({ top: 0 });
    window.scrollTo({ top: 0 });
  }

  const go = (nextStudio: ModelStudio, modelId: string) =>
    setSearch({ studio: nextStudio, model: modelId });

  const patchDraft = useCallback((modelId: string, patch: Partial<Draft>) => {
    setDrafts((all) => {
      const current = all[modelId];
      return current ? { ...all, [modelId]: { ...current, ...patch } } : all;
    });
    if (patch.inputIds?.length) setLastSource(patch.inputIds);
    setFormError(null);
  }, []);

  const upload = useCallback(
    async (file: File): Promise<AssetDto> => {
      const asset = await api.uploadAsset(projectId, file);
      addAsset(asset);
      return asset;
    },
    [projectId, addAsset],
  );

  async function run(m: ModelDto, params: Record<string, unknown>, inputAssetIds: string[]) {
    setFormError(null);
    try {
      const job = await submit({ projectId, modelId: m.id, params, inputAssetIds });
      addJob(job);
      setPane('results');
      showJob(job.id);
      return true;
    } catch (err) {
      if (isSpendingDisabled(err)) setSpendingBlocked(true);
      else setFormError(describeError(err));
      setPane('setup');
      return false;
    }
  }

  async function generate(m: ModelDto, draft: Draft, inputIds: string[]) {
    const sent = await run(m, draft.values, inputIds);
    // The seed on screen is always the one the next click sends, so it changes only afterwards.
    if (sent && !draft.seedLocked) {
      setDrafts((all) => ({
        ...all,
        [m.id]: { ...(all[m.id] ?? draft), values: withNewSeed(m, (all[m.id] ?? draft).values) },
      }));
    }
  }

  async function cancel(job: JobDto) {
    try {
      addJob(await api.cancelJob(job.id));
    } catch (err) {
      data.setError(describeError(err));
    }
  }

  const draft = model && drafts[model.id];
  const inputIds = model && draft ? resolveInputs(model, draft, lastSource, assets) : [];
  const inFilter = jobs.filter(
    (j) => filter === 'all' || models.find((m) => m.id === j.modelId)?.studio === filter,
  );
  const current = jobs.find((j) => j.id === selectedJob) ?? inFilter[0];
  const activeCount = jobs.filter((j) => !isTerminal(j.status)).length;

  return (
    <div className="studio" data-studio={studioId} data-pane={pane}>
      <StudioNav current={studioId} />
      <JobAnnouncer jobs={jobs} models={models} />
      <div className="panes" role="group" aria-label="Affichage">
        <button type="button" aria-pressed={pane === 'setup'} onClick={() => setPane('setup')}>
          Créer
        </button>
        <button type="button" aria-pressed={pane === 'results'} onClick={() => setPane('results')}>
          Résultats{activeCount > 0 && <span className="n">{activeCount} en cours</span>}
        </button>
      </div>
      <section className="setup" aria-labelledby="studio-title">
        <header>
          <h1 id="studio-title">{studio.label}</h1>
          <p className="muted">{studio.tagline}</p>
        </header>
        <StudioNotice
          studio={studio}
          usable={usable}
          planned={planned}
          selected={model}
          spendingBlocked={spendingBlocked}
        />
        <ModelPicker
          usable={usable}
          planned={planned}
          selected={model}
          onSelect={(id) => go(studioId, id)}
        />
        {model && draft && (
          <GenerateForm
            key={model.id}
            model={model}
            draft={draft}
            inputIds={inputIds}
            assets={assets}
            busy={busy}
            blocked={spendingBlocked && model.kind === 'ai'}
            error={formError}
            onDraft={(patch) => patchDraft(model.id, patch)}
            onSubmit={() => void generate(model, draft, inputIds)}
            upload={upload}
          />
        )}
        {usage && <UsageMeter usage={usage} />}
      </section>
      <div className="results" ref={results}>
        {current ? (
          <ResultStage
            key={current.id}
            job={current}
            models={models}
            assets={assets}
            busy={busy}
            onCancel={(job) => void cancel(job)}
            onRegenerate={(job, seed) => {
              const m = models.find((x) => x.id === job.modelId);
              if (!m) return;
              const values = fitValues(m, job.params);
              void run(m, seed === 'new' ? withNewSeed(m, values) : values, job.inputAssetIds);
            }}
            onReuse={(job) => {
              const m = models.find((x) => x.id === job.modelId);
              if (!m) return;
              patchDraft(m.id, {
                values: fitValues(m, job.params),
                inputIds: job.inputAssetIds,
                seedLocked: true,
              });
              go(m.studio, m.id);
              setPane('setup');
            }}
            onUseAsSource={(m, asset) => {
              patchDraft(m.id, { inputIds: [asset.id] });
              go(m.studio, m.id);
              setPane('setup');
            }}
          />
        ) : (
          <EmptyStage studio={studio} model={model} />
        )}
        {jobs.length > 0 && (
          <HistoryGrid
            jobs={jobs}
            models={models}
            assets={assets}
            filter={filter}
            selectedId={current?.id}
            hasMore={data.hasMore}
            onFilter={(f) => {
              setFilter(f);
              setSelectedJob(null);
            }}
            onSelect={showJob}
            onMore={() => void data.loadMore()}
          />
        )}
      </div>
    </div>
  );
}
