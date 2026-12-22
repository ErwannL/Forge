import type { JobDto, ModelDto } from '@forge/shared';
import { useState } from 'react';
import { summarize } from '../lib/params.js';

const SHOWN = 6;

export function ParamSummary({ job, model }: { job: JobDto; model: ModelDto }) {
  const [all, setAll] = useState(false);
  const items = summarize(model, job.params);
  if (items.length === 0) return null;
  const changed = items.filter((i) => i.changed).slice(0, SHOWN);
  const visible = all ? items : changed;
  return (
    <div className="summary">
      <h3>Réglages utilisés</h3>
      {visible.length === 0 && <p className="muted small">Tous à leur valeur par défaut.</p>}
      <dl>
        {visible.map((i) => (
          <div key={i.name} className={i.value.length > 40 ? 'long' : ''}>
            <dt>{i.label}</dt>
            <dd>{i.value}</dd>
          </div>
        ))}
      </dl>
      {items.length > changed.length && (
        <button type="button" className="quiet" aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? 'Réduire' : `Voir les ${items.length} réglages`}
        </button>
      )}
    </div>
  );
}
