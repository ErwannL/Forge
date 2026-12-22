import { STUDIOS } from '../lib/studios.js';
import { StudioIcon } from './icons.js';

/** The six studios as a colour strip, like the tints steel takes when it is tempered. */
export function StudioStrip() {
  return (
    <ul className="strip">
      {STUDIOS.map((s) => (
        <li key={s.id} data-studio={s.id}>
          <StudioIcon studio={s.id} />
          <span>
            <b>{s.label}</b>
            <span className="strip-text">{s.tagline}</span>
          </span>
        </li>
      ))}
    </ul>
  );
}
