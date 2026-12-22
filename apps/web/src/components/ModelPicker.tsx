import type { ModelDto } from '@forge/shared';
import { Badges } from './Badges.js';

interface Props {
  usable: ModelDto[];
  planned: ModelDto[];
  selected: ModelDto | undefined;
  onSelect: (id: string) => void;
}

export function ModelPicker({ usable, planned, selected, onSelect }: Props) {
  return (
    <div className="models">
      <div role="radiogroup" aria-label="Modèle" className="model-list">
        {usable.map((m) => (
          <label key={m.id} className={m === selected ? 'model on' : 'model'}>
            <input
              type="radio"
              name="model"
              className="sr-only"
              checked={m === selected}
              onChange={() => onSelect(m.id)}
            />
            <span className="model-top">
              <span className="model-name">{m.name}</span>
              <Badges model={m} />
            </span>
            {m === selected && <span className="model-text">{m.description}</span>}
          </label>
        ))}
      </div>
      {planned.length > 0 && (
        <details className="planned">
          <summary>
            {planned.length === 1 ? '1 modèle planifié' : `${planned.length} modèles planifiés`}
          </summary>
          <ul>
            {planned.map((m) => (
              <li key={m.id}>
                <span className="model-top">
                  <span className="model-name">{m.name}</span>
                  <Badges model={m} />
                </span>
                <span className="model-text">{m.description}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
