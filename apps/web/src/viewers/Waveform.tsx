import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';

import { describeTime, formatTime } from './format';
import { useElementSize, useThemeVersion } from './hooks';
import { resamplePeaks, type Peaks } from './peaks';
import type { Size } from './scale';

interface WaveformProps {
  peaks: Peaks;
  duration: number;
  position: number;
  onSeek: (seconds: number) => void;
  onKeyDown: (event: KeyboardEvent<HTMLDivElement>) => void;
}

/** Peak envelope in a light tone with the energy (RMS) on top, in the element's text colour. */
function drawPeaks(canvas: HTMLCanvasElement, peaks: Peaks, size: Size): void {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(size.width * dpr));
  canvas.height = Math.max(1, Math.round(size.height * dpr));
  const context = canvas.getContext('2d');
  if (!context) return;
  const columns = resamplePeaks(peaks, canvas.width);
  const middle = canvas.height / 2;
  const reach = middle - 2 * dpr;
  context.fillStyle = getComputedStyle(canvas).color;
  const fill = (top: (x: number) => number, bottom: (x: number) => number, alpha: number) => {
    context.globalAlpha = alpha;
    context.beginPath();
    for (let x = 0; x < canvas.width; x += 1) {
      const upper = middle - top(x) * reach;
      // Silence stays visible as a thin line.
      const height = Math.max(dpr, middle - bottom(x) * reach - upper);
      context.rect(x, upper - (height === dpr ? dpr / 2 : 0), 1, height);
    }
    context.fill();
  };
  const at = (values: Float32Array, x: number) => Math.min(1, Math.max(-1, values[x] ?? 0));
  fill(
    (x) => at(columns.max, x),
    (x) => at(columns.min, x),
    0.45,
  );
  fill(
    (x) => Math.min(at(columns.rms, x), at(columns.max, x)),
    (x) => Math.max(-at(columns.rms, x), at(columns.min, x)),
    1,
  );
}

export function Waveform({ peaks, duration, position, onSeek, onKeyDown }: WaveformProps) {
  const root = useRef<HTMLDivElement>(null);
  const restCanvas = useRef<HTMLCanvasElement>(null);
  const playedCanvas = useRef<HTMLCanvasElement>(null);
  const size = useElementSize(root);
  const theme = useThemeVersion();
  const [hover, setHover] = useState<number | null>(null);

  // Drawn once per size and theme: playback only moves the clip of the upper copy.
  useEffect(() => {
    if (!size) return;
    for (const canvas of [restCanvas.current, playedCanvas.current]) {
      if (canvas) drawPeaks(canvas, peaks, size);
    }
  }, [peaks, size, theme]);

  const ratioAt = (event: PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    return Math.min(1, Math.max(0, (event.clientX - box.left) / Math.max(1, box.width)));
  };
  const played = duration > 0 ? Math.min(1, position / duration) : 0;

  return (
    <div
      ref={root}
      className="fv-wave"
      role="slider"
      tabIndex={0}
      aria-label="Position de lecture"
      aria-valuemin={0}
      aria-valuemax={Math.round(duration * 10) / 10}
      aria-valuenow={Math.round(position * 10) / 10}
      aria-valuetext={`${describeTime(position)} sur ${describeTime(duration)}`}
      onKeyDown={onKeyDown}
      onPointerDown={(event) => {
        if (event.button !== 0) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        onSeek(ratioAt(event) * duration);
      }}
      onPointerMove={(event) => {
        const ratio = ratioAt(event);
        setHover(event.pointerType === 'mouse' ? ratio : null);
        if (event.currentTarget.hasPointerCapture(event.pointerId)) onSeek(ratio * duration);
      }}
      onPointerLeave={() => setHover(null)}
    >
      <canvas ref={restCanvas} className="fv-wave-rest" />
      <canvas
        ref={playedCanvas}
        className="fv-wave-played"
        style={{ clipPath: `inset(0 ${(1 - played) * 100}% 0 0)` }}
      />
      <span className="fv-wave-head" style={{ left: `${played * 100}%` }} />
      {hover !== null && (
        <span className="fv-wave-hover" style={{ left: `${hover * 100}%` }}>
          <span data-side={hover > 0.5 ? 'left' : 'right'}>
            {formatTime(hover * duration, duration < 60)}
          </span>
        </span>
      )}
    </div>
  );
}
