import type { AssetDto, ModelDto } from '@forge/shared';
import { useEffect, useRef, useState } from 'react';
import { useSourceUpload } from '../hooks/useSourceUpload.js';
import {
  acceptAttribute,
  acceptsAsset,
  countNoun,
  formatList,
  requirementText,
  toggleInput,
} from '../lib/inputs.js';
import { AssetThumb } from './AssetThumb.js';
import { Icon } from './icons.js';

interface Props {
  model: ModelDto;
  assets: ReadonlyMap<string, AssetDto>;
  selected: string[];
  onChange: (ids: string[]) => void;
  upload: (file: File) => Promise<AssetDto>;
}

export function SourcePicker({ model, assets, selected, onChange, upload }: Props) {
  const { addFiles, uploading, error } = useSourceUpload({ model, selected, onChange, upload });
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const files = [...(e.clipboardData?.files ?? [])];
      if (files.length === 0) return;
      e.preventDefault();
      void addFiles(files);
    };
    document.addEventListener('paste', onPaste);
    return () => document.removeEventListener('paste', onPaste);
  }, [addFiles]);

  const chosen = selected.map((id) => assets.get(id)).filter((a): a is AssetDto => !!a);

  return (
    <section className="source" aria-labelledby="source-title">
      <h3 id="source-title">
        Source <span className="muted small">{requirementText(model)}</span>
      </h3>
      {chosen.length > 0 && (
        <ol className="slots">
          {chosen.map((a, i) => (
            <li key={a.id}>
              <AssetThumb asset={a} />
              <span className="slot-text">
                {model.maxInputs > 1 && <b>{i + 1}. </b>}
                {a.filename}
                {a.width !== null && (
                  <span className="muted small">
                    {a.width} × {a.height} px
                  </span>
                )}
              </span>
              <button
                type="button"
                className="icon-button"
                aria-label={`Retirer ${a.filename}`}
                onClick={() => onChange(selected.filter((id) => id !== a.id))}
              >
                <Icon name="close" />
              </button>
            </li>
          ))}
        </ol>
      )}
      <button
        type="button"
        className={`dropzone${dragging ? ' over' : ''}${chosen.length > 0 ? ' compact' : ''}`}
        disabled={uploading}
        onClick={() => fileInput.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          void addFiles([...e.dataTransfer.files]);
        }}
      >
        <Icon name="upload" />
        <span>
          {uploading ? (
            'Import en cours…'
          ) : (
            <>
              <b>
                {chosen.length > 0
                  ? 'Importer un autre fichier'
                  : `Importer ${countNoun(model, 1)}`}
              </b>
              <span className="muted small">
                Déposez, collez ou choisissez. {formatList(model)}
              </span>
            </>
          )}
        </span>
      </button>
      <input
        ref={fileInput}
        type="file"
        hidden
        data-testid="file-input"
        accept={acceptAttribute(model)}
        multiple={model.maxInputs > 1}
        onChange={(e) => {
          const files = [...(e.target.files ?? [])];
          e.target.value = '';
          void addFiles(files);
        }}
      />
      {error && (
        <p role="alert" className="error small">
          {error}
        </p>
      )}
      <Library
        model={model}
        assets={assets}
        selected={selected}
        onToggle={(id) => onChange(toggleInput(model, selected, id))}
      />
    </section>
  );
}

type Origin = 'all' | AssetDto['kind'];
const ORIGINS: { id: Origin; label: string }[] = [
  { id: 'all', label: 'Tout' },
  { id: 'input', label: 'Importés' },
  { id: 'output', label: 'Générés' },
];
const LIBRARY_STEP = 24;

interface LibraryProps {
  model: ModelDto;
  assets: ReadonlyMap<string, AssetDto>;
  selected: string[];
  onToggle: (id: string) => void;
}

/** Every file of the project this model accepts, including what other models produced. */
function Library({ model, assets, selected, onToggle }: LibraryProps) {
  const [origin, setOrigin] = useState<Origin>('all');
  const [limit, setLimit] = useState(LIBRARY_STEP);
  const compatible = [...assets.values()]
    .filter((a) => acceptsAsset(model, a))
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt));
  if (compatible.length === 0) return null;
  const mixed = new Set(compatible.map((a) => a.kind)).size > 1;
  const shown = compatible.filter((a) => !mixed || origin === 'all' || a.kind === origin);

  return (
    <div className="library">
      <div className="library-head">
        <span className="muted small">Déjà dans le projet</span>
        {mixed && (
          <div className="chips tight" role="group" aria-label="Origine des fichiers">
            {ORIGINS.map((o) => (
              <button
                key={o.id}
                type="button"
                className="chip"
                aria-pressed={origin === o.id}
                onClick={() => setOrigin(o.id)}
              >
                {o.label}
              </button>
            ))}
          </div>
        )}
      </div>
      <ul className="library-grid">
        {shown.slice(0, limit).map((a) => (
          <li key={a.id}>
            <button
              type="button"
              className="library-item"
              aria-pressed={selected.includes(a.id)}
              aria-label={a.filename}
              title={a.filename}
              onClick={() => onToggle(a.id)}
            >
              <AssetThumb asset={a} />
            </button>
          </li>
        ))}
      </ul>
      {shown.length > limit && (
        <button type="button" className="quiet" onClick={() => setLimit(limit + LIBRARY_STEP)}>
          Voir plus de fichiers
        </button>
      )}
    </div>
  );
}
