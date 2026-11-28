import type { AssetDto, JobDto, ModelDto, ProjectDto, UsageDto } from '@forge/shared';
import { isTerminal } from '@forge/shared';
import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { api, assetUrl } from '../api.js';
import { GenerateForm } from '../components/GenerateForm.js';
import { JobCard } from '../components/JobCard.js';
import { formatBytes } from '../status.js';

const POLL_MS = 2000;

export function WorkspacePage() {
  const { projectId = '' } = useParams();
  const [project, setProject] = useState<ProjectDto | null>(null);
  const [assets, setAssets] = useState<AssetDto[]>([]);
  const [jobs, setJobs] = useState<JobDto[]>([]);
  const [models, setModels] = useState<ModelDto[]>([]);
  const [usage, setUsage] = useState<UsageDto | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

  const reload = useCallback(async () => {
    const [a, j, u] = await Promise.all([
      api.listAssets(projectId),
      api.listJobs(projectId),
      api.usage(),
    ]);
    setAssets(a.items);
    setJobs(j.items);
    setUsage(u);
  }, [projectId]);

  useEffect(() => {
    Promise.all([api.getProject(projectId), api.listModels(), reload()])
      .then(([p, m]) => {
        setProject(p);
        setModels(m.items);
      })
      .catch((err: Error) => setError(err.message));
  }, [projectId, reload]);

  // Poll only while some job can still change state.
  const hasActive = jobs.some((j) => !isTerminal(j.status));
  useEffect(() => {
    if (!hasActive) return;
    const t = setInterval(
      () => void reload().catch((err: Error) => setError(err.message)),
      POLL_MS,
    );
    return () => clearInterval(t);
  }, [hasActive, reload]);

  async function upload(file: File) {
    setUploading(true);
    setError(null);
    try {
      const asset = await api.uploadAsset(projectId, file);
      setSelected(asset.id);
      await reload();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Échec de l’import');
    } finally {
      setUploading(false);
      if (fileInput.current) fileInput.current.value = '';
    }
  }

  if (error && !project)
    return (
      <p role="alert" className="error">
        {error}
      </p>
    );
  if (!project)
    return (
      <p className="muted" role="status">
        Chargement du projet…
      </p>
    );

  const inputs = assets.filter((a) => a.kind === 'input');
  const assetById = new Map(assets.map((a) => [a.id, a]));

  return (
    <div className="workspace">
      <nav className="crumbs">
        <Link to="/">Projets</Link> / <span>{project.name}</span>
      </nav>
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
      <div className="columns">
        <section className="panel" aria-labelledby="refs-title">
          <h2 id="refs-title">1. Image de référence</h2>
          <label className="dropzone">
            <input
              ref={fileInput}
              type="file"
              accept="image/png,image/jpeg,image/webp,image/gif"
              disabled={uploading}
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void upload(f);
              }}
            />
            {uploading ? 'Import en cours…' : 'Choisir une image (PNG, JPEG, WEBP, GIF)'}
          </label>
          {inputs.length === 0 ? (
            <p className="empty">Aucune image importée.</p>
          ) : (
            <ul className="thumbs" role="listbox" aria-label="Images de référence">
              {inputs.map((a) => (
                <li key={a.id} role="option" aria-selected={selected === a.id}>
                  <button
                    className={`thumb ${selected === a.id ? 'selected' : ''}`}
                    onClick={() => setSelected(a.id)}
                  >
                    <img src={assetUrl(a.id)} alt={a.filename} loading="lazy" />
                    <span className="small">
                      {a.filename} · {a.width}×{a.height} · {formatBytes(a.sizeBytes)}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
          <h2>2. Générer</h2>
          <GenerateForm
            projectId={projectId}
            models={models}
            inputAssetId={selected}
            onSubmitted={reload}
          />
          {usage && (
            <p className="muted small">
              Consommation du jour : {usage.unitsUsed}/{usage.unitsLimit} unités · jobs actifs{' '}
              {usage.activeJobs}/{usage.activeJobsLimit}
            </p>
          )}
        </section>
        <section className="panel" aria-labelledby="jobs-title">
          <h2 id="jobs-title">3. Résultats</h2>
          {jobs.length === 0 && (
            <p className="empty">Aucune génération. Importez une image puis lancez un job.</p>
          )}
          <ul className="jobs" aria-live="polite">
            {jobs.map((job) => (
              <li key={job.id}>
                <JobCard
                  job={job}
                  model={models.find((m) => m.id === job.modelId)}
                  input={assetById.get(job.inputAssetIds[0] ?? '')}
                  outputs={job.outputAssetIds
                    .map((id) => assetById.get(id))
                    .filter((a): a is AssetDto => !!a)}
                  onCancel={async () => {
                    try {
                      await api.cancelJob(job.id);
                      await reload();
                    } catch (err) {
                      setError(err instanceof Error ? err.message : 'Échec de l’annulation');
                    }
                  }}
                />
              </li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
}
