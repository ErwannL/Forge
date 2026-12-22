import { useEffect, useRef, useState, type KeyboardEvent } from 'react';

import { audioContext, ClipPlayer } from './clipPlayer';
import { Failure, Loading, ToolButton } from './controls';
import { AssetTooLargeError, describeError, fetchAsset } from './fetchAsset';
import { formatTime } from './format';
import { Icon } from './icons';
import { computePeaks, type Peaks } from './peaks';
import { releaseSoundFocus, takeSoundFocus } from './soundFocus';
import { Spectrum } from './Spectrum';
import { Waveform } from './Waveform';

interface AudioViewerProps {
  url: string;
  filename: string;
  durationMs: number | null;
}

type AudioState =
  | { status: 'loading' }
  | { status: 'error'; message: string }
  /** Played by the browser itself: too long to decode in memory, or not decodable. */
  | { status: 'stream'; notice: string }
  | { status: 'ready'; buffer: AudioBuffer; peaks: Peaks };

const PEAK_BUCKETS = 4096;
/** Ten minutes of decoded stereo sound is already 230 MB of memory. */
const MAX_DECODED_SECONDS = 600;
const MAX_ENCODED_BYTES = { wav: 200_000_000, compressed: 20_000_000 };
const LONG_NOTICE = 'Fichier long : lecture en continu, sans forme d’onde.';
const VOLUME_KEY = 'forge.volume';

function storedVolume(): number {
  try {
    const value = Number.parseFloat(localStorage.getItem(VOLUME_KEY) ?? '');
    return value >= 0 && value <= 1 ? value : 0.9;
  } catch {
    return 0.9;
  }
}

function storeVolume(volume: number): void {
  try {
    localStorage.setItem(VOLUME_KEY, String(volume));
  } catch {
    // Private browsing: the volume simply lasts as long as the page.
  }
}

async function decode(url: string, isWav: boolean, signal: AbortSignal): Promise<AudioState> {
  const limit = isWav ? MAX_ENCODED_BYTES.wav : MAX_ENCODED_BYTES.compressed;
  let data: ArrayBuffer;
  try {
    data = await fetchAsset(url, signal, limit);
  } catch (error) {
    if (error instanceof AssetTooLargeError) return { status: 'stream', notice: LONG_NOTICE };
    return {
      status: 'error',
      message: describeError(error, 'Ce son n’a pas pu être chargé.'),
    };
  }
  try {
    const buffer = await audioContext().decodeAudioData(data);
    const channels = Array.from({ length: buffer.numberOfChannels }, (_, index) =>
      buffer.getChannelData(index),
    );
    return { status: 'ready', buffer, peaks: await computePeaks(channels, PEAK_BUCKETS, signal) };
  } catch {
    return { status: 'stream', notice: 'Forme d’onde indisponible pour ce fichier.' };
  }
}

export function AudioViewer({ url, filename, durationMs }: AudioViewerProps) {
  const [attempt, setAttempt] = useState(0);
  const tooLong = durationMs !== null && durationMs > MAX_DECODED_SECONDS * 1000;
  const [state, setState] = useState<AudioState>(
    tooLong ? { status: 'stream', notice: LONG_NOTICE } : { status: 'loading' },
  );

  useEffect(() => {
    if (tooLong) return;
    const controller = new AbortController();
    void decode(url, /\.wav$/i.test(filename), controller.signal).then((next) => {
      if (!controller.signal.aborted) setState(next);
    });
    return () => controller.abort();
  }, [url, filename, tooLong, attempt]);

  if (state.status === 'ready') {
    return <WaveformPlayer buffer={state.buffer} peaks={state.peaks} filename={filename} />;
  }
  if (state.status === 'stream') {
    return <StreamPlayer url={url} filename={filename} notice={state.notice} />;
  }
  return (
    <div className="fv fv-audio fv-audio-empty">
      {state.status === 'loading' ? (
        <Loading>Analyse du son…</Loading>
      ) : (
        <Failure
          message={state.message}
          onRetry={() => {
            setState({ status: 'loading' });
            setAttempt((value) => value + 1);
          }}
        />
      )}
    </div>
  );
}

function StreamPlayer({
  url,
  filename,
  notice,
}: {
  url: string;
  filename: string;
  notice: string;
}) {
  const audio = useRef<HTMLAudioElement>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const element = audio.current;
    if (!element) return;
    const onPlay = () => takeSoundFocus(element);
    const onPause = () => releaseSoundFocus(element);
    element.addEventListener('play', onPlay);
    element.addEventListener('pause', onPause);
    return () => {
      element.pause();
      releaseSoundFocus(element);
      element.removeEventListener('play', onPlay);
      element.removeEventListener('pause', onPause);
    };
  }, [failed]);
  return (
    <div className={`fv fv-audio ${failed ? 'fv-audio-empty' : 'fv-audio-stream'}`}>
      {failed ? (
        <Failure
          message="Votre navigateur ne sait pas lire ce son."
          onRetry={() => setFailed(false)}
        />
      ) : (
        <>
          <audio
            ref={audio}
            src={url}
            controls
            preload="metadata"
            aria-label={filename}
            onError={() => setFailed(true)}
          />
          <p className="fv-muted">{notice}</p>
        </>
      )}
    </div>
  );
}

interface WaveformPlayerProps {
  buffer: AudioBuffer;
  peaks: Peaks;
  filename: string;
}

function WaveformPlayer({ buffer, peaks, filename }: WaveformPlayerProps) {
  const playerRef = useRef<ClipPlayer | null>(null);
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null);
  const [playing, setPlaying] = useState(false);
  const [position, setPosition] = useState(0);
  const [loop, setLoop] = useState(false);
  const [volume, setVolume] = useState(storedVolume);
  const [muted, setMuted] = useState(false);

  useEffect(() => {
    const player = new ClipPlayer(audioContext(), buffer, () => {
      setPlaying(player.playing);
      setPosition(player.position);
    });
    playerRef.current = player;
    setAnalyser(player.analyser);
    return () => {
      playerRef.current = null;
      player.dispose();
    };
  }, [buffer]);

  useEffect(() => playerRef.current?.setLoop(loop), [loop, analyser]);
  useEffect(() => playerRef.current?.setVolume(muted ? 0 : volume), [volume, muted, analyser]);

  useEffect(() => {
    if (!playing) return;
    let frame = requestAnimationFrame(function tick() {
      if (playerRef.current) setPosition(playerRef.current.position);
      frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }, [playing]);

  const toggle = () => {
    const player = playerRef.current;
    if (player?.playing) player.pause();
    else player?.play();
  };
  const seek = (seconds: number) => playerRef.current?.seek(seconds);

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const step = Math.min(5, Math.max(0.05, buffer.duration / 40));
    const now = playerRef.current?.position ?? position;
    const targets: Record<string, number> = {
      ArrowLeft: now - step,
      ArrowDown: now - step,
      ArrowRight: now + step,
      ArrowUp: now + step,
      PageDown: now - step * 4,
      PageUp: now + step * 4,
      Home: 0,
      End: buffer.duration,
    };
    const target = targets[event.key];
    if (target === undefined && event.key !== ' ' && event.key !== 'Enter') return;
    event.preventDefault();
    if (target === undefined) toggle();
    else seek(target);
  };

  const tenths = buffer.duration < 60;
  return (
    <div className="fv fv-audio" role="group" aria-label={`Lecteur audio, ${filename}`}>
      <Waveform
        peaks={peaks}
        duration={buffer.duration}
        position={position}
        onSeek={seek}
        onKeyDown={onKeyDown}
      />
      <div className="fv-toolbar">
        <button
          type="button"
          className="fv-play"
          aria-label={playing ? 'Pause' : 'Lecture'}
          title={playing ? 'Pause' : 'Lecture'}
          onClick={toggle}
        >
          <Icon name={playing ? 'pause' : 'play'} size={24} />
        </button>
        <span className="fv-time">
          <strong>{formatTime(position, tenths)}</strong> / {formatTime(buffer.duration, tenths)}
        </span>
        <ToolButton
          icon="loop"
          label="Lire en boucle"
          pressed={loop}
          onClick={() => setLoop(!loop)}
        />
        <Spectrum analyser={analyser} playing={playing} />
        <div className="fv-group fv-volume">
          <ToolButton
            icon={muted || volume === 0 ? 'muted' : 'volume'}
            label="Couper le son"
            pressed={muted}
            onClick={() => setMuted(!muted)}
          />
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={muted ? 0 : volume}
            aria-label="Volume"
            aria-valuetext={`${Math.round((muted ? 0 : volume) * 100)} %`}
            onChange={(event) => {
              const next = Number(event.target.value);
              setMuted(false);
              setVolume(next);
              storeVolume(next);
            }}
          />
        </div>
      </div>
    </div>
  );
}
