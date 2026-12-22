import type { AssetDto, JobDto, ModelDto } from '@forge/shared';
import { isTerminal } from '@forge/shared';
import { useState } from 'react';
import { formatDuration, formatWhen, isViewable } from '../lib/format.js';
import { seedOf } from '../lib/params.js';
import { describeJob } from '../status.js';
import { AssetThumb } from './AssetThumb.js';
import { Icon } from './icons.js';
import { JobProgress } from './JobProgress.js';
import { OutputList } from './OutputList.js';
import { ParamSummary } from './ParamSummary.js';
import { SendToMenu } from './SendToMenu.js';

export interface JobActions {
  onCancel: (job: JobDto) => void;
  onRegenerate: (job: JobDto, seed: 'same' | 'new') => void;
  onReuse: (job: JobDto) => void;
  onUseAsSource: (model: ModelDto, asset: AssetDto) => void;
}

interface Props extends JobActions {
  job: JobDto;
  models: ModelDto[];
  assets: ReadonlyMap<string, AssetDto>;
  busy: boolean;
}

/** One generation in full: preview, files, settings and what can be done next. */
export function ResultStage({ job, models, assets, busy, ...actions }: Props) {
  const [picked, setPicked] = useState<string | null>(null);
  const model = models.find((m) => m.id === job.modelId);
  const outputs = job.outputAssetIds.map((id) => assets.get(id)).filter((a): a is AssetDto => !!a);
  const sources = job.inputAssetIds.map((id) => assets.get(id)).filter((a): a is AssetDto => !!a);
  const shown = outputs.find((o) => o.id === picked) ?? outputs[0];
  const state = describeJob(job);
  const active = !isTerminal(job.status);
  const relaunchable = !active && model !== undefined && model.availability !== 'planned';

  return (
    <article className="stage" aria-label={`Résultat : ${model?.name ?? job.modelId}`}>
      <header className="stage-head">
        <h2>{model?.name ?? job.modelId}</h2>
        <span className={`status ${state.tone}`}>{state.label}</span>
        <span className="muted small stage-when">
          {formatWhen(job.createdAt)}
          {job.status === 'succeeded' &&
            job.startedAt &&
            job.finishedAt &&
            ` · créé en ${formatDuration(Date.parse(job.finishedAt) - Date.parse(job.startedAt))}`}
        </span>
      </header>

      <div className={shown?.mimeType.startsWith('audio/') ? 'well audio' : 'well'}>
        {active && <JobProgress job={job} />}
        {job.status === 'failed' && (
          <div className="outcome failed">
            <Icon name="alert" />
            <p className="outcome-title">La génération a échoué</p>
            <p>{state.hint ?? 'Le serveur n’a pas donné de détail. Relancez dans un instant.'}</p>
          </div>
        )}
        {job.status === 'cancelled' && (
          <div className="outcome">
            <p className="outcome-title">Génération annulée</p>
            <p className="muted">Ses réglages restent réutilisables.</p>
          </div>
        )}
        {job.status === 'succeeded' &&
          (!shown ? (
            <div className="outcome">
              <p className="outcome-title">Fichiers indisponibles</p>
              <p className="muted">Ils ont été supprimés du projet.</p>
            </div>
          ) : isViewable(shown.mimeType) ? (
            <AssetThumb key={shown.id} asset={shown} variant="full" />
          ) : (
            <div className="outcome">
              <p className="outcome-title">Pas d’aperçu pour ce format</p>
              <p className="muted">Téléchargez le fichier pour l’ouvrir.</p>
            </div>
          ))}
      </div>

      <div className="stage-actions">
        {active && (
          <button
            type="button"
            className="secondary"
            disabled={job.cancelRequested}
            onClick={() => actions.onCancel(job)}
          >
            <Icon name="close" /> {job.cancelRequested ? 'Annulation demandée' : 'Annuler'}
          </button>
        )}
        {relaunchable && seedOf(model) && (
          <button
            type="button"
            className="secondary strong"
            disabled={busy}
            onClick={() => actions.onRegenerate(job, 'new')}
          >
            <Icon name="dice" /> Nouvelle variante
          </button>
        )}
        {relaunchable && (
          <button
            type="button"
            className="secondary"
            disabled={busy}
            title="Mêmes réglages et même graine"
            onClick={() => actions.onRegenerate(job, 'same')}
          >
            <Icon name="repeat" /> Régénérer à l’identique
          </button>
        )}
        {model && model.availability !== 'planned' && (
          <button type="button" className="secondary" onClick={() => actions.onReuse(job)}>
            <Icon name="sliders" /> Réutiliser les réglages
          </button>
        )}
        {shown && <SendToMenu asset={shown} models={models} onPick={actions.onUseAsSource} />}
      </div>

      <div className="stage-details">
        {outputs.length > 0 && (
          <div>
            <h3>Fichiers</h3>
            <OutputList outputs={outputs} shownId={shown?.id} onShow={setPicked} />
          </div>
        )}
        <div>
          {model && <ParamSummary job={job} model={model} />}
          {sources.length > 0 && (
            <div className="job-sources">
              <h3>Source</h3>
              <ul>
                {sources.map((s) => (
                  <li key={s.id}>
                    <AssetThumb asset={s} />
                    <span className="small">{s.filename}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>
    </article>
  );
}
