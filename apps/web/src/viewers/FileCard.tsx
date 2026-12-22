import type { FileFormat } from './dispatch';
import { formatTime } from './format';
import { Icon, type IconName } from './icons';

function iconFor(format: FileFormat): IconName {
  if (format.kind === 'model') return 'cube';
  if (format.kind === 'audio') return 'wave';
  if (format.kind === 'image') return 'image';
  if (format.badge === 'MIDI') return 'notes';
  if (format.badge === 'ZIP') return 'archive';
  if (format.badge === 'JSON') return 'braces';
  return 'file';
}

const HINTS: Record<string, string> = {
  MIDI: 'Notes à ouvrir dans un séquenceur ou un logiciel de musique.',
  ZIP: 'Téléchargez l’archive pour récupérer les fichiers qu’elle contient.',
  JSON: 'Métadonnées lisibles par un moteur de jeu ou un éditeur de texte.',
};

export function FileCard({ format, filename }: { format: FileFormat; filename: string }) {
  return (
    <div className="fv fv-card">
      <span className="fv-card-icon">
        <Icon name={iconFor(format)} size={36} />
      </span>
      <div className="fv-card-text">
        <strong>{format.label}</strong>
        <span className="fv-card-name" title={filename}>
          {filename}
        </span>
        <span className="fv-muted">
          {HINTS[format.badge] ?? 'Aucun aperçu n’est disponible pour ce format.'}
        </span>
      </div>
    </div>
  );
}

interface FileTileProps {
  format: FileFormat;
  filename: string;
  durationMs: number | null;
}

/** Thumbnail of everything that is not an image. */
export function FileTile({ format, filename, durationMs }: FileTileProps) {
  return (
    <div
      className={`fv fv-tile fv-tile-${format.kind}`}
      role="img"
      aria-label={`${format.label}, ${filename}`}
    >
      <Icon name={iconFor(format)} size={36} />
      <span className="fv-tile-badge">{format.badge}</span>
      {format.kind === 'audio' && durationMs !== null && (
        <span className="fv-tile-time">{formatTime(durationMs / 1000)}</span>
      )}
    </div>
  );
}
