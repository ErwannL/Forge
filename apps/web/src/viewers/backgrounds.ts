export type Background = 'checker' | 'studio' | 'dark' | 'light';

export const BACKGROUND_LABELS: Record<Background, string> = {
  checker: 'Damier',
  studio: 'Studio',
  dark: 'Sombre',
  light: 'Clair',
};

/** Shared with the 3D screenshots, so that the file matches the screen. */
export const SOLID_BACKGROUNDS = { dark: '#17181c', light: '#fafaf8' } as const;
export const STUDIO_GRADIENT = ['#f1f2f5', '#c3c7d0'] as const;

/** The checkerboard means transparency and is drawn by the stylesheet. */
export function backgroundStyle(background: Background): string | undefined {
  if (background === 'checker') return undefined;
  if (background === 'studio') {
    return `radial-gradient(circle at 50% 45%, ${STUDIO_GRADIENT[0]}, ${STUDIO_GRADIENT[1]} 75%)`;
  }
  return SOLID_BACKGROUNDS[background];
}
