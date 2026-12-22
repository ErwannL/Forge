import type { ModelParamDto } from '@forge/shared';
import type { ParamValue } from '../../lib/params.js';
import { isSeed } from '../../lib/params.js';
import { BooleanField } from './BooleanField.js';
import { EnumField } from './EnumField.js';
import { IntegerField } from './IntegerField.js';
import { SeedField } from './SeedField.js';
import { TextField } from './TextField.js';

interface Props {
  param: ModelParamDto;
  id: string;
  value: ParamValue;
  seedLocked: boolean;
  onChange: (v: ParamValue) => void;
  onSeedLock: (locked: boolean) => void;
}

/** Picks the control that fits a catalog parameter. */
export function ParamField({ param, id, value, seedLocked, onChange, onSeedLock }: Props) {
  const common = { param, id, onChange };
  if (isSeed(param)) {
    return <SeedField {...common} value={Number(value)} locked={seedLocked} onLock={onSeedLock} />;
  }
  switch (param.type) {
    case 'integer':
      return <IntegerField {...common} value={Number(value)} />;
    case 'boolean':
      return <BooleanField {...common} value={value === true} />;
    case 'enum':
      return <EnumField {...common} value={String(value)} />;
    case 'text':
      return <TextField {...common} value={String(value)} />;
  }
}
