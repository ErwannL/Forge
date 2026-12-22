import type { AssetDto } from '@forge/shared';
import { assetUrl } from '../api.js';
import { formatDuration, formatName, formatUse, isViewable } from '../lib/format.js';
import { formatBytes } from '../status.js';
import { Icon } from './icons.js';

interface Props {
  outputs: AssetDto[];
  shownId: string | undefined;
  onShow: (id: string) => void;
}

function details(a: AssetDto): string {
  return [
    formatUse(a.mimeType),
    a.width !== null ? `${a.width} × ${a.height} px` : null,
    a.durationMs !== null ? formatDuration(a.durationMs) : null,
    formatBytes(a.sizeBytes),
  ]
    .filter(Boolean)
    .join(' · ');
}

/** All files of a job. Those the viewer can open switch the large preview; all can be downloaded. */
export function OutputList({ outputs, shownId, onShow }: Props) {
  return (
    <ul className="outputs" aria-label="Fichiers produits">
      {outputs.map((o) => {
        const text = (
          <span className="output-text">
            <b>{formatName(o.mimeType)}</b>
            <span className="output-file">{o.filename}</span>
            <span className="muted small">{details(o)}</span>
          </span>
        );
        return (
          <li key={o.id} className={o.id === shownId ? 'output on' : 'output'}>
            {isViewable(o.mimeType) && outputs.length > 1 ? (
              <button
                type="button"
                className="output-show"
                aria-pressed={o.id === shownId}
                title="Afficher en grand"
                onClick={() => onShow(o.id)}
              >
                {text}
              </button>
            ) : (
              <span className="output-show">{text}</span>
            )}
            <a
              className="icon-button"
              href={assetUrl(o.id, true)}
              download={o.filename}
              aria-label={`Télécharger ${o.filename} (${formatName(o.mimeType)})`}
              title="Télécharger"
            >
              <Icon name="download" />
            </a>
          </li>
        );
      })}
    </ul>
  );
}
