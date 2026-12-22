import type { AssetDto, ModelDto } from '@forge/shared';
import { useEffect, useRef, useState } from 'react';
import { acceptsAsset } from '../lib/inputs.js';
import { isUsable, STUDIOS } from '../lib/studios.js';
import { Icon, StudioIcon } from './icons.js';

interface Props {
  asset: AssetDto;
  models: ModelDto[];
  onPick: (model: ModelDto, asset: AssetDto) => void;
}

/** Sends a result to any model able to take it as input. */
export function SendToMenu({ asset, models, onPick }: Props) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const onPointer = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      setOpen(false);
      trigger.current?.focus();
    };
    document.addEventListener('pointerdown', onPointer);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('pointerdown', onPointer);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const targets = models.filter((m) => isUsable(m) && acceptsAsset(m, asset));
  if (targets.length === 0) return null;

  return (
    <div className="menu" ref={root}>
      <button
        ref={trigger}
        type="button"
        className="secondary"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <Icon name="arrow" /> Utiliser comme source
      </button>
      {open && (
        <div className="menu-panel">
          <p className="muted small">Envoyer « {asset.filename} » vers</p>
          {STUDIOS.map((s) => {
            const own = targets.filter((m) => m.studio === s.id);
            if (own.length === 0) return null;
            return (
              <ul key={s.id} data-studio={s.id} aria-label={s.label}>
                {own.map((m) => (
                  <li key={m.id}>
                    <button
                      type="button"
                      onClick={() => {
                        setOpen(false);
                        onPick(m, asset);
                      }}
                    >
                      <StudioIcon studio={s.id} />
                      <span>
                        {m.name}
                        <span className="muted small">{s.label}</span>
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            );
          })}
        </div>
      )}
    </div>
  );
}
