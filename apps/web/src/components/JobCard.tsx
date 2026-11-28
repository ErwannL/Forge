import type { AssetDto, JobDto, ModelDto } from '@forge/shared';
import { isTerminal } from '@forge/shared';
import { assetUrl } from '../api.js';
import { describeJob, formatBytes } from '../status.js';

interface Props {
  job: JobDto;
  model: ModelDto | undefined;
  input: AssetDto | undefined;
  outputs: AssetDto[];
  onCancel: () => Promise<void>;
}

export function JobCard({ job, model, input, outputs, onCancel }: Props) {
  const state = describeJob(job);
  return (
    <article className="card job">
      <header>
        <span className={`badge ${state.tone}`}>{state.label}</span>
        <strong>{model?.name ?? job.modelId}</strong>
        <span className="muted small">v{job.modelVersion}</span>
        {model?.kind === 'algorithmic' && (
          <span className="tag" title="Traitement déterministe, pas de modèle d’IA">
            non-IA
          </span>
        )}
      </header>
      <p className="muted small">
        {new Date(job.createdAt).toLocaleString('fr-FR')} ·{' '}
        {Object.entries(job.params)
          .map(([k, v]) => `${k}=${String(v)}`)
          .join(', ')}
      </p>
      {state.hint && (
        <p className={state.tone === 'danger' ? 'error small' : 'muted small'}>{state.hint}</p>
      )}
      <div className="job-media">
        {input && (
          <img className="pixelated" src={assetUrl(input.id)} alt={`Entrée : ${input.filename}`} />
        )}
        {outputs.map((o) => (
          <figure key={o.id}>
            <img
              className="pixelated checker"
              src={assetUrl(o.id)}
              alt={`Résultat : ${o.filename}`}
            />
            <figcaption className="small">
              {o.width}×{o.height} · {formatBytes(o.sizeBytes)} ·{' '}
              <a href={assetUrl(o.id, true)} download={o.filename}>
                Télécharger
              </a>
            </figcaption>
          </figure>
        ))}
      </div>
      {!isTerminal(job.status) && !job.cancelRequested && (
        <button className="ghost small" onClick={() => void onCancel()}>
          Annuler
        </button>
      )}
    </article>
  );
}
