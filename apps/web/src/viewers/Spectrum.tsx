import { useEffect, useRef } from 'react';

import { spectrumBars } from './peaks';

const BARS = 28;

/** Small live spectrum, 40 Hz to 16 kHz. Decorative, so hidden from assistive technology. */
export function Spectrum({
  analyser,
  playing,
}: {
  analyser: AnalyserNode | null;
  playing: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  /** Kept across play and pause, so that the bars fall instead of vanishing. */
  const levelsRef = useRef<number[]>(new Array<number>(BARS).fill(0));
  useEffect(() => {
    const canvas = ref.current;
    const context = canvas?.getContext('2d');
    if (!canvas || !context || !analyser) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(canvas.clientWidth * dpr);
    canvas.height = Math.round(canvas.clientHeight * dpr);
    const bins = new Uint8Array(analyser.frequencyBinCount);
    const pitch = canvas.width / BARS;
    const levels = levelsRef.current;
    let frame = 0;
    const draw = () => {
      if (playing) analyser.getByteFrequencyData(bins);
      const target = playing ? spectrumBars(bins, analyser.context.sampleRate, BARS) : [];
      let moving = playing;
      context.clearRect(0, 0, canvas.width, canvas.height);
      context.fillStyle = getComputedStyle(canvas).color;
      for (let bar = 0; bar < BARS; bar += 1) {
        const level = Math.max(target[bar] ?? 0, (levels[bar] ?? 0) * 0.86);
        levels[bar] = level;
        if (level > 0.02) moving = true;
        const height = Math.max(2 * dpr, level * canvas.height);
        context.fillRect(bar * pitch, canvas.height - height, pitch * 0.66, height);
      }
      if (moving) frame = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, [analyser, playing]);
  return <canvas ref={ref} className="fv-spectrum" data-idle={!playing} aria-hidden="true" />;
}
