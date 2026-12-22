import type { ModelParamDto } from '@forge/shared';
import { useEffect, useState } from 'react';
import { parseInteger } from '../../lib/params.js';
import { helpId } from './FieldLabel.js';

interface Props {
  param: ModelParamDto;
  id: string;
  value: number;
  onChange: (v: number) => void;
}

/** Typed value, committed on Enter or when leaving the field so that partial input is not clamped. */
export function NumberEntry({ param, id, value, onChange }: Props) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);

  function commit() {
    const n = parseInteger(param, text);
    setText(String(n ?? value));
    if (n !== null && n !== value) onChange(n);
  }

  function step(delta: number) {
    const n = parseInteger(param, String((parseInteger(param, text) ?? value) + delta));
    if (n !== null) onChange(n);
  }

  return (
    <input
      id={id}
      className="number-entry"
      type="text"
      inputMode="numeric"
      autoComplete="off"
      aria-describedby={param.description ? helpId(id) : undefined}
      aria-label={`${param.label}, valeur`}
      value={text}
      size={Math.max(3, String(param.max ?? '').length)}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          commit();
        } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
          e.preventDefault();
          step(e.key === 'ArrowUp' ? 1 : -1);
        }
      }}
    />
  );
}
