import { useState } from 'react';
import { saveTheme, storedTheme, type ThemeChoice } from '../lib/theme.js';
import { Icon, type IconName } from './icons.js';

const CHOICES: { id: ThemeChoice; label: string; icon: IconName }[] = [
  { id: 'auto', label: 'Thème du système', icon: 'auto' },
  { id: 'dark', label: 'Thème sombre', icon: 'moon' },
  { id: 'light', label: 'Thème clair', icon: 'sun' },
];

/** One button that cycles through the three themes, to stay small on phones. */
export function ThemeToggle() {
  const [choice, setChoice] = useState(storedTheme);
  const index = CHOICES.findIndex((c) => c.id === choice);
  const current = CHOICES[index] ?? CHOICES[0]!;
  const next = CHOICES[(index + 1) % CHOICES.length] ?? CHOICES[0]!;
  const label = `${current.label}. Passer au ${next.label.toLowerCase()}`;
  return (
    <button
      type="button"
      className="icon-button"
      aria-label={label}
      title={label}
      onClick={() => {
        saveTheme(next.id);
        setChoice(next.id);
      }}
    >
      <Icon name={current.icon} />
    </button>
  );
}
