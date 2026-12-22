import type { ModelParamDto } from '@forge/shared';
import { rollSeed } from '../../lib/params.js';
import { Icon } from '../icons.js';
import { FieldLabel } from './FieldLabel.js';
import { NumberEntry } from './NumberEntry.js';

interface Props {
  param: ModelParamDto;
  id: string;
  value: number;
  locked: boolean;
  onChange: (v: number) => void;
  onLock: (locked: boolean) => void;
}

export function SeedField({ param, id, value, locked, onChange, onLock }: Props) {
  return (
    <div className="field">
      <FieldLabel param={param} id={id} />
      <div className="seed">
        <NumberEntry param={param} id={id} value={value} onChange={onChange} />
        <button
          type="button"
          className="icon-button"
          aria-label="Tirer une autre graine"
          title="Tirer une autre graine"
          onClick={() => onChange(rollSeed(param, value))}
        >
          <Icon name="dice" />
        </button>
        <button
          type="button"
          className="icon-button"
          aria-pressed={locked}
          aria-label="Garder cette graine"
          title="Garder cette graine"
          onClick={() => onLock(!locked)}
        >
          <Icon name={locked ? 'lock' : 'unlock'} />
        </button>
        <span className="muted small">
          {locked ? 'Conservée' : 'Change après chaque génération'}
        </span>
      </div>
    </div>
  );
}
