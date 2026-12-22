import { useEffect, useRef, useState } from 'react';

import { backgroundStyle, type Background } from './backgrounds';
import { BackgroundPicker, Failure, Loading, Segmented, ToolButton } from './controls';
import { describeError, fetchAsset } from './fetchAsset';
import { formatCount, formatDimensions } from './format';
import { prefersReducedMotion, useFullscreen } from './hooks';
import { ModelStage, WebGLUnavailableError, type LoadedModel, type Shading } from './ModelStage';

const BACKGROUNDS: readonly Background[] = ['studio', 'dark', 'light', 'checker'];
const SHADINGS: readonly { value: Shading; label: string }[] = [
  { value: 'lit', label: 'Rendu' },
  { value: 'unlit', label: 'Couleurs' },
  { value: 'normals', label: 'Normales' },
];

type ModelState =
  | { status: 'loading' }
  | { status: 'error'; message: string; canRetry: boolean }
  | { status: 'ready'; stage: ModelStage; model: LoadedModel };

function download(blob: Blob, filename: string): void {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

export function ModelViewer({ url, filename }: { url: string; filename: string }) {
  const root = useRef<HTMLDivElement>(null);
  const host = useRef<HTMLDivElement>(null);
  const fullscreen = useFullscreen(root);
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState<ModelState>({ status: 'loading' });
  const [shading, setShading] = useState<Shading>('lit');
  const [wireframe, setWireframe] = useState(false);
  const [background, setBackground] = useState<Background>('studio');
  const [rotating, setRotating] = useState(() => !prefersReducedMotion());
  const [clip, setClip] = useState(0);
  const [animated, setAnimated] = useState(() => !prefersReducedMotion());

  useEffect(() => {
    if (!host.current) return;
    const controller = new AbortController();
    let stage: ModelStage;
    try {
      stage = new ModelStage(host.current, () =>
        setState({
          status: 'error',
          message: 'La carte graphique a interrompu l’affichage 3D.',
          canRetry: true,
        }),
      );
    } catch (error) {
      if (!(error instanceof WebGLUnavailableError)) throw error;
      setState({
        status: 'error',
        message:
          'L’affichage 3D (WebGL) n’est pas disponible dans ce navigateur. Activez l’accélération matérielle ou téléchargez le fichier.',
        canRetry: false,
      });
      return;
    }
    const current = stage;
    void (async () => {
      try {
        const model = await current.load(await fetchAsset(url, controller.signal));
        if (!controller.signal.aborted) setState({ status: 'ready', stage: current, model });
      } catch (error) {
        if (controller.signal.aborted) return;
        const message = describeError(error, 'Ce modèle 3D est illisible ou endommagé.');
        setState({ status: 'error', message, canRetry: true });
      }
    })();
    return () => {
      controller.abort();
      current.dispose();
    };
  }, [url, attempt]);

  const stage = state.status === 'ready' ? state.stage : null;
  const clips = state.status === 'ready' ? state.model.clips : [];
  useEffect(() => stage?.setShading(shading), [stage, shading]);
  useEffect(() => stage?.setWireframe(wireframe), [stage, wireframe]);
  useEffect(() => stage?.setBackground(background), [stage, background]);
  useEffect(() => stage?.setAutoRotate(rotating), [stage, rotating]);
  useEffect(() => stage?.setAnimation(clip, animated), [stage, clip, animated]);
  useEffect(() => {
    stage?.canvas.setAttribute('role', 'img');
    stage?.canvas.setAttribute(
      'aria-label',
      `Modèle 3D ${filename}. Flèches pour tourner, plus et moins pour zoomer, zéro pour recadrer.`,
    );
  }, [stage, filename]);

  const capture = async () => {
    const blob = await stage?.screenshot(background);
    if (blob) download(blob, `${filename.replace(/\.[^.]+$/, '')}-capture.png`);
  };

  return (
    <div ref={root} className="fv fv-viewer">
      <div
        className={`fv-stage fv-model-stage${background === 'checker' ? ' fv-checker' : ''}`}
        style={{ background: backgroundStyle(background) }}
        aria-busy={state.status === 'loading'}
      >
        <div ref={host} className="fv-model-host" hidden={state.status === 'error'} />
        {state.status === 'loading' && <Loading>Chargement du modèle…</Loading>}
        {state.status === 'error' && (
          <Failure
            message={state.message}
            onRetry={
              state.canRetry
                ? () => {
                    setState({ status: 'loading' });
                    setAttempt((value) => value + 1);
                  }
                : undefined
            }
          />
        )}
      </div>
      {state.status === 'ready' && (
        <>
          <div className="fv-toolbar" role="toolbar" aria-label="Affichage du modèle">
            <Segmented label="Ombrage" value={shading} options={SHADINGS} onChange={setShading} />
            <div className="fv-group">
              <ToolButton
                icon="wireframe"
                label="Fil de fer"
                pressed={wireframe}
                onClick={() => setWireframe(!wireframe)}
              />
              <ToolButton
                icon="rotate"
                label="Rotation automatique"
                pressed={rotating}
                onClick={() => setRotating(!rotating)}
              />
              <ToolButton icon="fit" label="Recadrer" onClick={() => state.stage.resetView()} />
            </div>
            {clips.length > 0 && (
              <div className="fv-group">
                <ToolButton
                  icon={animated ? 'pause' : 'play'}
                  label={animated ? 'Arrêter l’animation' : 'Jouer l’animation'}
                  onClick={() => setAnimated(!animated)}
                />
                <select
                  className="fv-select"
                  aria-label="Animation"
                  value={clip}
                  onChange={(event) => setClip(Number(event.target.value))}
                >
                  {clips.map((name, index) => (
                    <option key={index} value={index}>
                      {name}
                    </option>
                  ))}
                </select>
              </div>
            )}
            <BackgroundPicker value={background} options={BACKGROUNDS} onChange={setBackground} />
            <div className="fv-group fv-end">
              <ToolButton
                icon="camera"
                label="Enregistrer une image PNG"
                onClick={() => void capture()}
              />
              {fullscreen.supported && (
                <ToolButton
                  icon={fullscreen.active ? 'shrink' : 'fullscreen'}
                  label={fullscreen.active ? 'Quitter le plein écran' : 'Plein écran'}
                  onClick={fullscreen.toggle}
                />
              )}
            </div>
          </div>
          <Facts model={state.model} />
        </>
      )}
    </div>
  );
}

function Facts({ model: { stats } }: { model: LoadedModel }) {
  const facts: [string, string][] = [
    ['Triangles', formatCount(stats.triangles)],
    ['Sommets', formatCount(stats.vertices)],
    ['Dimensions', formatDimensions(stats.size)],
    ['Matériaux', formatCount(stats.materials)],
  ];
  if (stats.textureSize > 0) facts.push(['Texture', `${stats.textureSize} px`]);
  return (
    <dl className="fv-stats">
      {facts.map(([name, value]) => (
        <div key={name}>
          <dt>{name}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}
