import type { ModelDto, ModelParamDto } from '@forge/shared';
import { type FormEvent, useEffect, useMemo, useState } from 'react';
import { api } from '../api.js';

type Values = Record<string, number | boolean | string>;

const defaults = (m: ModelDto | undefined): Values =>
  Object.fromEntries((m?.params ?? []).map((p) => [p.name, p.default]));

interface Props {
  projectId: string;
  models: ModelDto[];
  inputAssetId: string | null;
  onSubmitted: () => Promise<void>;
}

export function GenerateForm({ projectId, models, inputAssetId, onSubmitted }: Props) {
  const usable = useMemo(() => models.filter((m) => m.availability !== 'planned'), [models]);
  const planned = models.filter((m) => m.availability === 'planned');
  const [modelId, setModelId] = useState<string>('');
  const model = usable.find((m) => m.id === modelId);
  const [values, setValues] = useState<Values>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // One key per intended submission: a network retry of the same click cannot create a second job.
  const [idempotencyKey, setIdempotencyKey] = useState(() => crypto.randomUUID());

  useEffect(() => {
    if (!modelId && usable[0]) setModelId(usable[0].id);
  }, [usable, modelId]);
  useEffect(() => setValues(defaults(model)), [model]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!model || !inputAssetId) return;
    setBusy(true);
    setError(null);
    try {
      await api.createJob(
        { projectId, modelId: model.id, params: values, inputAssetIds: [inputAssetId] },
        idempotencyKey,
      );
      setIdempotencyKey(crypto.randomUUID());
      await onSubmitted();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Échec de la soumission');
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="generate" onSubmit={submit}>
      <label>
        Modèle
        <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
          {usable.map((m) => (
            <option key={m.id} value={m.id}>
              {m.name}
              {m.availability === 'experimental' ? ' (expérimental)' : ''}
            </option>
          ))}
          {planned.map((m) => (
            <option key={m.id} value={m.id} disabled>
              {m.name} — planifié
            </option>
          ))}
        </select>
      </label>
      {model && <p className="muted small">{model.description}</p>}
      {model?.params.map((p) => (
        <ParamField
          key={p.name}
          param={p}
          value={values[p.name] ?? p.default}
          onChange={(v) => setValues({ ...values, [p.name]: v })}
        />
      ))}
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
      <button type="submit" disabled={busy || !model || !inputAssetId}>
        {busy ? 'Envoi…' : inputAssetId ? 'Lancer la génération' : 'Sélectionnez une image'}
      </button>
    </form>
  );
}

function ParamField({
  param,
  value,
  onChange,
}: {
  param: ModelParamDto;
  value: Values[string];
  onChange: (v: Values[string]) => void;
}) {
  if (param.type === 'boolean') {
    return (
      <label className="check" title={param.description}>
        <input
          type="checkbox"
          checked={value === true}
          onChange={(e) => onChange(e.target.checked)}
        />
        {param.label}
      </label>
    );
  }
  if (param.type === 'enum') {
    return (
      <label title={param.description}>
        {param.label}
        <select value={String(value)} onChange={(e) => onChange(e.target.value)}>
          {param.options?.map((o) => (
            <option key={o}>{o}</option>
          ))}
        </select>
      </label>
    );
  }
  return (
    <label title={param.description}>
      {param.label} <output>{String(value)}</output>
      <input
        type="range"
        min={param.min}
        max={param.max}
        step={1}
        value={Number(value)}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </label>
  );
}
