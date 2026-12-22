import type { ModelParamDto } from '@forge/shared';
import { FieldLabel, helpId } from './FieldLabel.js';

interface Props {
  param: ModelParamDto;
  id: string;
  value: string;
  onChange: (v: string) => void;
}

export function TextField({ param, id, value, onChange }: Props) {
  const max = param.maxLength;
  const near = max !== undefined && value.length > max * 0.9;
  const shared = {
    id,
    value,
    maxLength: max,
    placeholder: param.placeholder,
    'aria-describedby': param.description ? helpId(id) : undefined,
  };
  return (
    <div className="field">
      <FieldLabel param={param} id={id}>
        {max !== undefined && (
          <span className={near ? 'counter near' : 'counter'}>
            {value.length}/{max}
          </span>
        )}
      </FieldLabel>
      {param.control === 'multiline' ? (
        <textarea {...shared} rows={4} onChange={(e) => onChange(e.target.value)} />
      ) : (
        <input {...shared} type="text" onChange={(e) => onChange(e.target.value)} />
      )}
    </div>
  );
}
