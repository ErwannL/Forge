import { JOB_STAGES, type JobDto } from '@forge/shared';
import { useNow } from '../hooks/useNow.js';
import { formatDuration } from '../lib/format.js';
import { describeJob } from '../status.js';

const STEPS = [
  { id: 'queued', label: 'En attente' },
  { id: 'preparing', label: 'Préparation' },
  { id: 'processing', label: 'Création' },
  { id: 'uploading', label: 'Envoi' },
  { id: 'finalizing', label: 'Finalisation' },
] as const;

const SLOW_QUEUE_MS = 20_000;

/** Stage reported by the worker and time really elapsed; there is no percentage to show. */
export function JobProgress({ job }: { job: JobDto }) {
  const now = useNow(true);
  const running = job.status === 'running';
  const since = Date.parse(running && job.startedAt ? job.startedAt : job.createdAt);
  const elapsed = Math.max(0, now - since);
  const step = running ? (job.stage ? JOB_STAGES.indexOf(job.stage) + 1 : 1) : 0;
  const { label, hint } = describeJob(job);
  return (
    <div className="progress">
      <span className="forge-pulse" aria-hidden="true">
        <i />
        <i />
        <i />
        <i />
        <i />
      </span>
      <p className="progress-label">
        {label} <span className="muted">{formatDuration(Math.floor(elapsed / 1000) * 1000)}</span>
      </p>
      <ol className="steps">
        {STEPS.map((s, i) => (
          <li
            key={s.id}
            className={i < step ? 'done' : i === step ? 'now' : ''}
            aria-current={i === step ? 'step' : undefined}
          >
            {s.label}
          </li>
        ))}
      </ol>
      {hint && <p className="muted small">{hint}</p>}
      {!running && elapsed > SLOW_QUEUE_MS && (
        <p className="muted small">
          Aucun worker n’a encore pris cette demande. Elle attend soit son tour, soit le démarrage
          d’un worker qui prend en charge ce modèle.
        </p>
      )}
    </div>
  );
}
