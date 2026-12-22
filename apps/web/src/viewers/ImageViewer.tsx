import {
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type PointerEvent,
  type SyntheticEvent,
} from 'react';

import { backgroundStyle, type Background } from './backgrounds';
import { BackgroundPicker, Failure, Loading, ToolButton } from './controls';
import { fileExtension } from './dispatch';
import { formatPercent } from './format';
import { useElementSize, useFullscreen } from './hooks';
import {
  clampPan,
  clampScale,
  fitScale,
  hasFewColours,
  isPixelArtSize,
  stepScale,
  zoomAt,
  type Size,
  type View,
} from './scale';

const BACKGROUNDS: readonly Background[] = ['checker', 'dark', 'light'];
const STAGE_PADDING = 24;
const PAN_STEP = 48;
const SAMPLE_SIDE = 256;
/** Pixel art rarely uses more; photos and renders pass this within a few rows. */
const PIXEL_ART_COLOURS = 96;

interface ImageProps {
  url: string;
  filename: string;
  width: number | null;
  height: number | null;
}

const sizeOf = (width: number | null, height: number | null): Size | null =>
  width && height ? { width, height } : null;

/** Larger images count as pixel art when their centre uses very few colours. */
function detectPixelArt(image: HTMLImageElement): boolean {
  const size = { width: image.naturalWidth, height: image.naturalHeight };
  if (isPixelArtSize(size)) return true;
  if (Math.max(size.width, size.height) > 2048) return false;
  const canvas = document.createElement('canvas');
  canvas.width = Math.min(SAMPLE_SIDE, size.width);
  canvas.height = Math.min(SAMPLE_SIDE, size.height);
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) return false;
  context.drawImage(
    image,
    -Math.floor((size.width - canvas.width) / 2),
    -Math.floor((size.height - canvas.height) / 2),
  );
  const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
  return hasFewColours(data, PIXEL_ART_COLOURS);
}

export function ImageThumb({ url, filename, width, height }: ImageProps) {
  const root = useRef<HTMLDivElement>(null);
  const stage = useElementSize(root);
  const [natural, setNatural] = useState(() => sizeOf(width, height));
  const [failed, setFailed] = useState(false);
  let style: CSSProperties | undefined;
  if (natural && stage) {
    const pixelArt = isPixelArtSize(natural);
    const scale = fitScale(natural, stage, window.devicePixelRatio || 1, pixelArt);
    style = {
      width: natural.width * scale,
      height: natural.height * scale,
      imageRendering: pixelArt && scale >= 1 ? 'pixelated' : 'auto',
    };
  }
  return (
    <div ref={root} className="fv fv-thumb">
      {failed ? (
        <span className="fv-muted">Image indisponible</span>
      ) : (
        <img
          src={url}
          alt={filename}
          loading="lazy"
          decoding="async"
          draggable={false}
          style={style}
          onLoad={({ currentTarget: image }) =>
            setNatural({ width: image.naturalWidth, height: image.naturalHeight })
          }
          onError={() => setFailed(true)}
        />
      )}
    </div>
  );
}

export function ImageViewer({ url, filename, width, height }: ImageProps) {
  const root = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  const stage = useElementSize(stageRef);
  const fullscreen = useFullscreen(root);

  const [natural, setNatural] = useState(() => sizeOf(width, height));
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [attempt, setAttempt] = useState(0);
  const [pixelArt, setPixelArt] = useState(natural !== null && isPixelArtSize(natural));
  const [tiled, setTiled] = useState(false);
  const [background, setBackground] = useState<Background>('checker');
  const [dragging, setDragging] = useState(false);
  /** null follows the stage: the image stays fitted when the window changes. */
  const [custom, setCustom] = useState<View | null>(null);

  const dpr = window.devicePixelRatio || 1;
  const repeat = tiled ? 3 : 1;
  const content: Size = {
    width: (natural?.width ?? 1) * repeat,
    height: (natural?.height ?? 1) * repeat,
  };
  const fitted: View = {
    scale: stage
      ? fitScale(
          content,
          { width: stage.width - STAGE_PADDING, height: stage.height - STAGE_PADDING },
          dpr,
          pixelArt,
        )
      : 1,
    x: 0,
    y: 0,
  };
  const view = custom ? (stage ? clampPan(custom, content, stage) : custom) : fitted;
  const overflows =
    stage !== null &&
    (content.width * view.scale > stage.width || content.height * view.scale > stage.height);

  const place = (next: View) => setCustom(stage ? clampPan(next, content, stage) : next);
  const zoomBy = (direction: 1 | -1, x = 0, y = 0) =>
    place(zoomAt(view, stepScale(view.scale, direction, dpr, pixelArt), x, y));

  const relative = (event: { clientX: number; clientY: number }) => {
    const box = stageRef.current?.getBoundingClientRect();
    if (!box) return { x: 0, y: 0 };
    return {
      x: event.clientX - box.left - box.width / 2,
      y: event.clientY - box.top - box.height / 2,
    };
  };

  // React listens to the wheel passively, so the page could not be kept still without this.
  const onWheel = useRef<(event: WheelEvent) => void>(() => undefined);
  const wheelTravel = useRef(0);
  useEffect(() => {
    onWheel.current = (event) => {
      // Until the image is selected, a plain wheel keeps scrolling the page.
      const selected = document.activeElement === stageRef.current || fullscreen.active;
      if (!event.ctrlKey && !event.metaKey && !selected) return;
      event.preventDefault();
      const { x, y } = relative(event);
      const lines = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 24 : 1;
      const delta = event.deltaY * lines * (event.ctrlKey ? 4 : 1);
      if (!pixelArt) {
        const factor = Math.exp(-Math.max(-300, Math.min(300, delta)) * 0.0018);
        place(zoomAt(view, clampScale(view.scale * factor, dpr, false), x, y));
        return;
      }
      wheelTravel.current += delta;
      if (Math.abs(wheelTravel.current) < 60) return;
      zoomBy(wheelTravel.current < 0 ? 1 : -1, x, y);
      wheelTravel.current = 0;
    };
  });
  useEffect(() => {
    const element = stageRef.current;
    const listener = (event: WheelEvent) => onWheel.current(event);
    element?.addEventListener('wheel', listener, { passive: false });
    return () => element?.removeEventListener('wheel', listener);
  }, []);

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    if (event.pointerType === 'mouse' && event.button > 1) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    pointers.current.set(event.pointerId, relative(event));
    setDragging(true);
  };
  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const previous = pointers.current.get(event.pointerId);
    if (!previous) return;
    const point = relative(event);
    pointers.current.set(event.pointerId, point);
    const other = [...pointers.current].find(([id]) => id !== event.pointerId)?.[1];
    if (!other) {
      place({ ...view, x: view.x + point.x - previous.x, y: view.y + point.y - previous.y });
      return;
    }
    const spread = Math.hypot(point.x - other.x, point.y - other.y);
    const before = Math.max(1, Math.hypot(previous.x - other.x, previous.y - other.y));
    const scale = clampScale((view.scale * spread) / before, dpr, false);
    const zoomed = zoomAt(view, scale, (point.x + other.x) / 2, (point.y + other.y) / 2);
    place({
      ...zoomed,
      x: zoomed.x + (point.x - previous.x) / 2,
      y: zoomed.y + (point.y - previous.y) / 2,
    });
  };
  const onPointerEnd = (event: PointerEvent<HTMLDivElement>) => {
    const pinched = pointers.current.size > 1;
    pointers.current.delete(event.pointerId);
    setDragging(pointers.current.size > 0);
    // A pinch moves freely; pixel art settles on whole pixels once it ends.
    if (pinched && pixelArt) {
      place(zoomAt(view, clampScale(view.scale, dpr, true), 0, 0));
    }
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const pan = (x: number, y: number) => place({ ...view, x: view.x + x, y: view.y + y });
    const actions: Record<string, () => void> = {
      '+': () => zoomBy(1),
      '=': () => zoomBy(1),
      '-': () => zoomBy(-1),
      '0': () => setCustom(null),
      ArrowLeft: () => pan(PAN_STEP, 0),
      ArrowRight: () => pan(-PAN_STEP, 0),
      ArrowUp: () => pan(0, PAN_STEP),
      ArrowDown: () => pan(0, -PAN_STEP),
    };
    const action = actions[event.key];
    // Arrows only belong to the viewer when there is something to pan.
    if (!action || (event.key.startsWith('Arrow') && !overflows)) return;
    event.preventDefault();
    action();
  };

  const onLoad = (event: SyntheticEvent<HTMLImageElement>) => {
    const image = event.currentTarget;
    setNatural({ width: image.naturalWidth, height: image.naturalHeight });
    setPixelArt(detectPixelArt(image));
    setStatus('ready');
  };

  const snap = (value: number) => Math.round(value * dpr) / dpr;
  const drawn = { width: content.width * view.scale, height: content.height * view.scale };
  const position: CSSProperties = {
    width: drawn.width,
    height: drawn.height,
    transform: stage
      ? `translate(${snap((stage.width - drawn.width) / 2 + view.x)}px, ${snap(
          (stage.height - drawn.height) / 2 + view.y,
        )}px)`
      : undefined,
    imageRendering: pixelArt && view.scale * dpr >= 1 ? 'pixelated' : 'auto',
  };
  const tile = natural && {
    backgroundImage: `url(${JSON.stringify(url)})`,
    backgroundSize: `${natural.width * view.scale}px ${natural.height * view.scale}px`,
  };

  return (
    <div ref={root} className="fv fv-viewer">
      <div
        ref={stageRef}
        className={`fv-stage fv-image-stage${background === 'checker' ? ' fv-checker' : ''}`}
        data-dragging={dragging}
        data-overflows={overflows}
        style={{ background: backgroundStyle(background) }}
        role="group"
        aria-label={`Aperçu de ${filename}. Touches plus et moins pour zoomer, flèches pour déplacer, zéro pour ajuster.`}
        aria-busy={status === 'loading'}
        tabIndex={0}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerEnd}
        onPointerCancel={onPointerEnd}
        onKeyDown={onKeyDown}
        onDoubleClick={(event) => {
          const { x, y } = relative(event);
          if (custom) setCustom(null);
          else place(zoomAt(view, clampScale(view.scale * 2, dpr, pixelArt), x, y));
        }}
      >
        {status !== 'error' && (
          <img
            key={attempt}
            className="fv-image"
            src={url}
            alt={filename}
            draggable={false}
            style={{ ...position, visibility: tiled || status !== 'ready' ? 'hidden' : undefined }}
            onLoad={onLoad}
            onError={() => setStatus('error')}
          />
        )}
        {tiled && status === 'ready' && (
          <div
            className="fv-image"
            role="img"
            aria-label={`${filename}, répétée trois fois sur trois`}
            style={{ ...position, ...tile }}
          />
        )}
        {status === 'loading' && <Loading>Chargement de l’image…</Loading>}
        {status === 'error' && (
          <Failure
            message="Cette image n’a pas pu être affichée."
            onRetry={() => {
              setAttempt((value) => value + 1);
              setStatus('loading');
            }}
          />
        )}
      </div>
      <div className="fv-toolbar" role="toolbar" aria-label="Affichage de l’image">
        <div className="fv-group">
          <ToolButton icon="minus" label="Zoom arrière" onClick={() => zoomBy(-1)} />
          <output className="fv-zoom" aria-label="Niveau de zoom">
            {formatPercent(view.scale)}
          </output>
          <ToolButton icon="plus" label="Zoom avant" onClick={() => zoomBy(1)} />
          <ToolButton icon="fit" label="Ajuster à la fenêtre" onClick={() => setCustom(null)} />
        </div>
        <div className="fv-group">
          <ToolButton
            icon="pixels"
            label="Pixels nets"
            pressed={pixelArt}
            onClick={() => {
              setPixelArt(!pixelArt);
              setCustom(null);
            }}
          />
          {fileExtension(filename) !== 'gif' && (
            <ToolButton
              icon="tiles"
              label="Répéter en mosaïque 3 × 3"
              pressed={tiled}
              onClick={() => {
                setTiled(!tiled);
                setCustom(null);
              }}
            />
          )}
        </div>
        <BackgroundPicker value={background} options={BACKGROUNDS} onChange={setBackground} />
        <span className="fv-facts">{natural && `${natural.width} × ${natural.height} px`}</span>
        {fullscreen.supported && (
          <ToolButton
            icon={fullscreen.active ? 'shrink' : 'fullscreen'}
            label={fullscreen.active ? 'Quitter le plein écran' : 'Plein écran'}
            onClick={fullscreen.toggle}
          />
        )}
      </div>
    </div>
  );
}
