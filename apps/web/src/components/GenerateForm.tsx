import type { AssetDto, ModelDto } from '@forge/shared';
import { type FormEvent, useId } from 'react';
import type { Draft } from '../lib/drafts.js';
import { missingReason } from '../lib/inputs.js';
import {
  applyPreset,
  isDefault,
  isSeed,
  matchesPreset,
  resetValues,
  type Values,
} from '../lib/params.js';
import { ParamField } from './fields/ParamField.js';
import { Icon } from './icons.js';
import { SourcePicker } from './SourcePicker.js';

interface Props {
  model: ModelDto;
  draft: Draft;
  inputIds: string[];
  assets: ReadonlyMap<string, AssetDto>;
  busy: boolean;
  /** Set once the server has refused paid models: sending again would only fail again. */
  blocked: boolean;
  error: string | null;
  onDraft: (patch: Partial<Draft>) => void;
  onSubmit: () => void;
  upload: (file: File) => Promise<AssetDto>;
}

export function GenerateForm(props: Props) {
  const { model, draft, inputIds, busy, error, onDraft } = props;
  const { values } = draft;
  const formId = useId();
  const setValues = (next: Values) => onDraft({ values: next });
  const missing = missingReason(model, values, inputIds);
  const changedAdvanced = model.params.filter(
    (p) => p.advanced && !isSeed(p) && values[p.name] !== p.default,
  ).length;

  function submit(e: FormEvent) {
    e.preventDefault();
    if (!missing && !busy) props.onSubmit();
  }

  const fields = (advanced: boolean) =>
    model.params
      .filter((p) => (p.advanced ?? false) === advanced)
      .map((p) => (
        <ParamField
          key={p.name}
          param={p}
          id={`${formId}-${p.name}`}
          value={values[p.name] ?? p.default}
          seedLocked={draft.seedLocked}
          onChange={(v) => setValues({ ...values, [p.name]: v })}
          onSeedLock={(seedLocked) => onDraft({ seedLocked })}
        />
      ));
  const basic = fields(false);
  const advanced = fields(true);

  return (
    <form className="generate" onSubmit={submit} aria-label={`Réglages de ${model.name}`}>
      {model.maxInputs > 0 && (
        <SourcePicker
          model={model}
          assets={props.assets}
          selected={inputIds}
          onChange={(ids) => onDraft({ inputIds: ids })}
          upload={props.upload}
        />
      )}
      {model.presets.length > 0 && (
        <section aria-labelledby={`${formId}-presets`}>
          <h3 id={`${formId}-presets`}>Styles prêts à l’emploi</h3>
          <div className="chips">
            {model.presets.map((preset) => (
              <button
                key={preset.name}
                type="button"
                className="chip"
                aria-pressed={matchesPreset(model, preset, values)}
                onClick={() => setValues(applyPreset(model, preset, values))}
              >
                {preset.name}
              </button>
            ))}
          </div>
        </section>
      )}
      {model.params.length > 0 && (
        <section aria-labelledby={`${formId}-settings`}>
          <div className="section-head">
            <h3 id={`${formId}-settings`}>Réglages</h3>
            <button
              type="button"
              className="quiet"
              disabled={isDefault(model, values)}
              onClick={() => setValues(resetValues(model, values))}
            >
              Réinitialiser
            </button>
          </div>
          {basic}
          {advanced.length > 0 && (
            <details className="advanced">
              <summary>
                Réglages avancés
                <span className="muted small">
                  {changedAdvanced > 0 ? `${changedAdvanced} modifié(s)` : advanced.length}
                </span>
              </summary>
              {advanced}
            </details>
          )}
        </section>
      )}
      <div className="submit-bar">
        {error && (
          <p role="alert" className="error small">
            <Icon name="alert" /> {error}
          </p>
        )}
        {missing && (
          <p className="muted small" id={`${formId}-missing`}>
            {missing}
          </p>
        )}
        <button
          type="submit"
          className="primary"
          disabled={busy || missing !== null || props.blocked}
          aria-describedby={missing ? `${formId}-missing` : undefined}
        >
          <span>{busy ? 'Envoi…' : 'Générer'}</span>
          <span className="cost">
            {model.costUnits} {model.costUnits > 1 ? 'unités' : 'unité'}
          </span>
        </button>
      </div>
    </form>
  );
}
