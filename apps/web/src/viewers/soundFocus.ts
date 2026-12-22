/** Only one player sounds at a time in the page: starting one pauses the previous one. */
let current: { pause: () => void } | null = null;

export function takeSoundFocus(player: { pause: () => void }): void {
  if (current === player) return;
  const previous = current;
  current = player;
  previous?.pause();
}

export function releaseSoundFocus(player: { pause: () => void }): void {
  if (current === player) current = null;
}
