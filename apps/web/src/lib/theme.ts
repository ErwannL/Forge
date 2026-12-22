export type ThemeChoice = 'auto' | 'dark' | 'light';

const KEY = 'forge.theme';
const lightSystem = () => window.matchMedia('(prefers-color-scheme: light)');

export function storedTheme(): ThemeChoice {
  const v = localStorage.getItem(KEY);
  return v === 'dark' || v === 'light' ? v : 'auto';
}

export function applyTheme(choice: ThemeChoice): void {
  const resolved = choice === 'auto' ? (lightSystem().matches ? 'light' : 'dark') : choice;
  document.documentElement.dataset.theme = resolved;
}

export function saveTheme(choice: ThemeChoice): void {
  localStorage.setItem(KEY, choice);
  applyTheme(choice);
}

/** Applies the saved theme and follows the system while the choice is automatic. */
export function initTheme(): void {
  applyTheme(storedTheme());
  lightSystem().addEventListener('change', () => applyTheme(storedTheme()));
}
