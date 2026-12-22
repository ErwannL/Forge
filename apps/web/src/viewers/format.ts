const NNBSP = '\u202f';

/** 0:07, 3:05, 1:02:09. Sounds under ten seconds can ask for tenths: 0:01,4. */
export function formatTime(seconds: number, tenths = false): string {
  const safe = Number.isFinite(seconds) && seconds > 0 ? seconds : 0;
  // Work in tenths so that 59.96 never prints "0:60,0".
  const units = Math.floor(safe * 10 + 1e-6);
  const total = Math.floor(units / 10);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = String(total % 60).padStart(2, '0');
  const head = hours > 0 ? `${hours}:${String(minutes).padStart(2, '0')}` : String(minutes);
  return `${head}:${secs}${tenths ? `,${units % 10}` : ''}`;
}

/** Spoken form for screen readers. */
export function describeTime(seconds: number): string {
  const safe = Number.isFinite(seconds) && seconds > 0 ? seconds : 0;
  const minutes = Math.floor(safe / 60);
  const rest = safe - minutes * 60;
  const secs = minutes > 0 ? String(Math.floor(rest)) : (Math.floor(rest * 10) / 10).toString();
  const spoken = `${secs.replace('.', ',')} seconde${Number(secs) >= 2 ? 's' : ''}`;
  return minutes > 0 ? `${minutes} minute${minutes >= 2 ? 's' : ''} ${spoken}` : spoken;
}

export function formatCount(value: number): string {
  return new Intl.NumberFormat('fr-FR').format(value);
}

/** glTF units are metres; pick the unit that keeps the numbers readable. */
export function formatDimensions(size: readonly [number, number, number]): string {
  const largest = Math.max(...size);
  const [factor, unit] =
    largest >= 1 || largest === 0 ? [1, 'm'] : largest >= 0.01 ? [100, 'cm'] : [1000, 'mm'];
  const format = new Intl.NumberFormat('fr-FR', { maximumSignificantDigits: 3 });
  return `${size.map((side) => format.format(side * factor)).join(' × ')}${NNBSP}${unit}`;
}

export function formatPercent(scale: number): string {
  return `${formatCount(Math.round(scale * 100))}${NNBSP}%`;
}
