import type { ModelStudio } from '@forge/shared';
import { Link } from 'react-router-dom';
import { STUDIOS } from '../lib/studios.js';
import { StudioIcon } from './icons.js';

export function StudioNav({ current }: { current: ModelStudio }) {
  return (
    <nav className="studios" aria-label="Studios">
      <ul>
        {STUDIOS.map((s) => (
          <li key={s.id} data-studio={s.id}>
            <Link to={`?studio=${s.id}`} aria-current={s.id === current ? 'page' : undefined}>
              <StudioIcon studio={s.id} />
              <span>{s.label}</span>
            </Link>
          </li>
        ))}
      </ul>
    </nav>
  );
}
