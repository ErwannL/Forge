import type { ModelParamDto } from '@forge/shared';
import { type ReactNode, useState } from 'react';

interface Props {
  param: ModelParamDto;
  id: string;
  /** `group` when the control is made of several inputs that carry their own labels. */
  as?: 'label' | 'group';
  children?: ReactNode;
}

export const helpId = (id: string) => `${id}-help`;
export const labelId = (id: string) => `${id}-label`;

/** Label row: name, optional control on the right, and an explanation opened on demand. */
export function FieldLabel({ param, id, as = 'label', children }: Props) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <div className="field-head">
        {as === 'label' ? (
          <label id={labelId(id)} htmlFor={id}>
            {param.label}
          </label>
        ) : (
          <span className="field-name" id={labelId(id)}>
            {param.label}
          </span>
        )}
        {param.description && (
          <button
            type="button"
            className="help-toggle"
            aria-expanded={open}
            aria-controls={helpId(id)}
            aria-label={`Aide : ${param.label}`}
            onClick={() => setOpen(!open)}
          >
            ?
          </button>
        )}
        <span className="field-side">{children}</span>
      </div>
      {param.description && (
        <p className={open ? 'field-help' : 'sr-only'} id={helpId(id)}>
          {param.description}
        </p>
      )}
    </>
  );
}
