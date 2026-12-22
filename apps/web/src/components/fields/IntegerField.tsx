import type { ModelParamDto } from '@forge/shared';
import type { CSSProperties } from 'react';
import { FieldLabel, helpId } from './FieldLabel.js';
import { NumberEntry } from './NumberEntry.js';

interface Props {
  param: ModelParamDto;
  id: string;
  value: number;
  onChange: (v: number) => void;
}

export function IntegerField({ param, id, value, onChange }: Props) {
  const min = param.min ?? 0;
  const max = param.max ?? 100;
  const fill = max > min ? ((value - min) / (max - min)) * 100 : 0;
  return (
    <div className="field">
      <FieldLabel param={param} id={id}>
        <NumberEntry param={param} id={`${id}-entry`} value={value} onChange={onChange} />
      </FieldLabel>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={1}
        value={value}
        style={{ '--fill': `${fill}%` } as CSSProperties}
        aria-describedby={param.description ? helpId(id) : undefined}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  );
}
