import type { ModelStudio } from '@forge/shared';
import type { ReactNode } from 'react';

function Svg({ children }: { children: ReactNode }) {
  return (
    <svg
      className="icon"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {children}
    </svg>
  );
}

const PATHS = {
  dice: (
    <>
      <rect x="4" y="4" width="16" height="16" rx="3" />
      <path d="M8.5 8.5h.01M15.5 8.5h.01M12 12h.01M8.5 15.5h.01M15.5 15.5h.01" strokeWidth="2.4" />
    </>
  ),
  lock: <path d="M6 11h12v9H6zM8.5 11V7.5a3.5 3.5 0 0 1 7 0V11" />,
  unlock: <path d="M6 11h12v9H6zM8.5 11V7.5a3.5 3.5 0 0 1 6.8-1.2" />,
  download: <path d="M12 4v11m0 0 4.5-4.5M12 15l-4.5-4.5M5 20h14" />,
  upload: <path d="M12 16V5m0 0L7.5 9.5M12 5l4.5 4.5M5 20h14" />,
  close: <path d="m6 6 12 12M18 6 6 18" />,
  chevron: <path d="m7 10 5 5 5-5" />,
  repeat: (
    <path d="M4 12a8 8 0 0 1 13.7-5.6L20 8.5M20 4v4.5h-4.5M20 12a8 8 0 0 1-13.7 5.6L4 15.5M4 20v-4.5h4.5" />
  ),
  sliders: <path d="M4 7h9m4 0h3M4 17h3m4 0h9M15 4.5v5M9 14.5v5" />,
  arrow: <path d="M5 12h14m0 0-5.5-5.5M19 12l-5.5 5.5" />,
  alert: <path d="M12 4 2.8 20h18.4zM12 10v4.5M12 17.4h.01" />,
  info: <path d="M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM12 11v5M12 8h.01" />,
  sun: (
    <path d="M12 16a4 4 0 1 0 0-8 4 4 0 0 0 0 8zM12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4" />
  ),
  moon: <path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z" />,
  auto: <path d="M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM12 3v18M12 7.5l4.5 0M12 12h9M12 16.5h4.5" />,
} as const;

export type IconName = keyof typeof PATHS;

export function Icon({ name }: { name: IconName }) {
  return <Svg>{PATHS[name]}</Svg>;
}

const STUDIO_PATHS: Record<ModelStudio, ReactNode> = {
  sprite: <path d="M8 4h8v4h4v8h-4v4H8v-4H4V8h4zM9.5 10.5h.01M14.5 10.5h.01M9 14.5h6" />,
  texture: <path d="M4 4h16v16H4zM4 12h8V4M12 20v-8h8M4 16h8M16 12V4M12 8h8" />,
  model3d: <path d="m12 3 8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9" />,
  music: (
    <path d="M9 18V6l11-2v12M9 18a2.7 2.7 0 1 1-5.4 0A2.7 2.7 0 0 1 9 18zM20 16a2.7 2.7 0 1 1-5.4 0 2.7 2.7 0 0 1 5.4 0z" />
  ),
  sfx: <path d="m13 3-2.5 6.2L4 8l4 5-3.5 5.5 6-1.8L13 21l1.6-5.2L21 15l-4.6-3.6L19 6l-5 2.2z" />,
  voice: (
    <path d="M12 15a3.2 3.2 0 0 0 3.2-3.2V6.2a3.2 3.2 0 0 0-6.4 0v5.6A3.2 3.2 0 0 0 12 15zM5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3" />
  ),
};

export function StudioIcon({ studio }: { studio: ModelStudio }) {
  return <Svg>{STUDIO_PATHS[studio]}</Svg>;
}

/** Anvil seen from the side. */
export function Mark() {
  return (
    <svg className="mark" viewBox="0 0 32 24" fill="currentColor" aria-hidden="true">
      <path d="M8 2h22v5c-4.500 0-7.500 1.500-8.500 5h-1v4H25v6H9v-6h4.500v-4C7 12 3 9.500 1 4h7z" />
    </svg>
  );
}
