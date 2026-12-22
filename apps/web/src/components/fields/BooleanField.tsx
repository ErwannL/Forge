import type { ModelParamDto } from '@forge/shared';
import { FieldLabel, helpId } from './FieldLabel.js';

interface Props {
  param: ModelParamDto;
  id: string;
  value: boolean;
  onChange: (v: boolean) => void;
}

export function BooleanField({ param, id, value, onChange }: Props) {
  return (
    <div className="field">
      <FieldLabel param={param} id={id}>
        <input
          id={id}
          type="checkbox"
          role="switch"
          className="switch"
          checked={value}
          aria-describedby={param.description ? helpId(id) : undefined}
          onChange={(e) => onChange(e.target.checked)}
        />
      </FieldLabel>
    </div>
  );
}
