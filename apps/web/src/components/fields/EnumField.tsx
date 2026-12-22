import type { ModelParamDto } from '@forge/shared';
import { optionLabel } from '../../lib/params.js';
import { FieldLabel, helpId, labelId } from './FieldLabel.js';

interface Props {
  param: ModelParamDto;
  id: string;
  value: string;
  onChange: (v: string) => void;
}

/** Few short options fit side by side; anything longer reads better as a list. */
export function isSegmented(param: ModelParamDto): boolean {
  const labels = (param.options ?? []).map((o) => optionLabel(param, o));
  const longest = Math.max(0, ...labels.map((l) => l.length));
  return labels.length <= 4 && longest * labels.length <= 36;
}

export function EnumField({ param, id, value, onChange }: Props) {
  const options = param.options ?? [];
  if (!isSegmented(param)) {
    return (
      <div className="field">
        <FieldLabel param={param} id={id} />
        <select
          id={id}
          value={value}
          aria-describedby={param.description ? helpId(id) : undefined}
          onChange={(e) => onChange(e.target.value)}
        >
          {options.map((o) => (
            <option key={o} value={o}>
              {optionLabel(param, o)}
            </option>
          ))}
        </select>
      </div>
    );
  }
  return (
    <div className="field" role="radiogroup" aria-labelledby={labelId(id)}>
      <FieldLabel param={param} id={id} as="group" />
      <div className="segmented">
        {options.map((o) => (
          <label key={o} className={o === value ? 'on' : ''}>
            <input
              type="radio"
              className="sr-only"
              name={id}
              value={o}
              checked={o === value}
              onChange={() => onChange(o)}
            />
            {optionLabel(param, o)}
          </label>
        ))}
      </div>
    </div>
  );
}
