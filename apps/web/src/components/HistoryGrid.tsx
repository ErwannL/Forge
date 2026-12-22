import type { AssetDto, JobDto, ModelDto, ModelStudio } from '@forge/shared';
import { isTerminal } from '@forge/shared';
import { formatWhen } from '../lib/format.js';
import { STUDIOS } from '../lib/studios.js';
import { describeJob } from '../status.js';
import { AssetThumb } from './AssetThumb.js';
import { Icon, StudioIcon } from './icons.js';

export type HistoryFilter = ModelStudio | 'all';

interface Props {
  jobs: JobDto[];
  models: ModelDto[];
  assets: ReadonlyMap<string, AssetDto>;
  filter: HistoryFilter;
  selectedId: string | undefined;
  hasMore: boolean;
  onFilter: (f: HistoryFilter) => void;
  onSelect: (id: string) => void;
  onMore: () => void;
}

export function HistoryGrid(props: Props) {
  const { jobs, models, assets, filter } = props;
  const byId = new Map(models.map((m) => [m.id, m]));
  const studioOf = (j: JobDto) => byId.get(j.modelId)?.studio;
  const count = (f: HistoryFilter) =>
    f === 'all' ? jobs.length : jobs.filter((j) => studioOf(j) === f).length;
  const shown = jobs.filter((j) => filter === 'all' || studioOf(j) === filter);
  const filters = STUDIOS.filter((s) => s.id === filter || count(s.id) > 0);

  return (
    <section className="history" aria-labelledby="history-title">
      <div className="history-head">
        <h2 id="history-title">Historique</h2>
        <div className="chips tight" role="group" aria-label="Filtrer par studio">
          <FilterChip
            label="Tout"
            n={count('all')}
            on={filter === 'all'}
            pick={() => props.onFilter('all')}
          />
          {filters.map((s) => (
            <FilterChip
              key={s.id}
              label={s.label}
              n={count(s.id)}
              on={filter === s.id}
              pick={() => props.onFilter(s.id)}
            />
          ))}
        </div>
      </div>
      {shown.length === 0 ? (
        <p className="muted">Rien dans ce studio pour l’instant.</p>
      ) : (
        <ul className="tiles">
          {shown.map((job) => (
            <li key={job.id}>
              <Tile
                job={job}
                model={byId.get(job.modelId)}
                output={assets.get(job.outputAssetIds[0] ?? '')}
                selected={job.id === props.selectedId}
                onSelect={() => props.onSelect(job.id)}
              />
            </li>
          ))}
        </ul>
      )}
      {props.hasMore && (
        <button type="button" className="secondary" onClick={props.onMore}>
          Charger les plus anciennes
        </button>
      )}
    </section>
  );
}

function FilterChip(props: { label: string; n: number; on: boolean; pick: () => void }) {
  return (
    <button type="button" className="chip" aria-pressed={props.on} onClick={props.pick}>
      {props.label} <span className="n">{props.n}</span>
    </button>
  );
}

interface TileProps {
  job: JobDto;
  model: ModelDto | undefined;
  output: AssetDto | undefined;
  selected: boolean;
  onSelect: () => void;
}

function Tile({ job, model, output, selected, onSelect }: TileProps) {
  const state = describeJob(job);
  const name = model?.name ?? job.modelId;
  return (
    <button
      type="button"
      className="tile"
      data-studio={model?.studio}
      aria-pressed={selected}
      aria-label={`${name}, ${state.label.toLowerCase()}, ${formatWhen(job.createdAt)}`}
      onClick={onSelect}
    >
      <span className="tile-media">
        {output ? (
          <AssetThumb asset={output} />
        ) : job.status === 'failed' ? (
          <Icon name="alert" />
        ) : isTerminal(job.status) ? (
          model && <StudioIcon studio={model.studio} />
        ) : (
          <span className="spinner" />
        )}
      </span>
      <span className="tile-name">{name}</span>
      <span className="tile-meta muted small">
        {job.status === 'succeeded' ? (
          formatWhen(job.createdAt)
        ) : (
          <span className={`status ${state.tone}`}>{state.label}</span>
        )}
        {job.outputAssetIds.length > 1 && <span>{job.outputAssetIds.length} fichiers</span>}
      </span>
    </button>
  );
}
