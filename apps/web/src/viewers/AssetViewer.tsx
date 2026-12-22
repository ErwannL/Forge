import { Component, lazy, Suspense, useState, type ReactNode } from 'react';

import { AudioViewer } from './AudioViewer';
import { Failure, Loading } from './controls';
import { resolveFormat } from './dispatch';
import { FileCard, FileTile } from './FileCard';
import { ImageThumb, ImageViewer } from './ImageViewer';
import './viewers.css';

export interface AssetViewerProps {
  url: string;
  mimeType: string;
  filename: string;
  width: number | null;
  height: number | null;
  durationMs: number | null;
  variant: 'full' | 'thumb';
}

/** three.js lives in its own chunk, requested only when a 3D model is opened. */
const loadModelViewer = () =>
  lazy(async () => ({ default: (await import('./ModelViewer')).ModelViewer }));

interface BoundaryProps {
  children: ReactNode;
  onRetry: () => void;
}

/** A viewer that crashes, or a chunk that cannot be downloaded, must not take the page down. */
class ViewerBoundary extends Component<BoundaryProps, { failed: boolean }> {
  override state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  override render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="fv fv-stage fv-stage-empty">
        <Failure message="L’aperçu n’a pas pu s’afficher." onRetry={this.props.onRetry} />
      </div>
    );
  }
}

function LazyModelViewer({ url, filename }: { url: string; filename: string }) {
  // A failed lazy component keeps its error, so each mount gets a fresh one.
  const [ModelViewer] = useState(loadModelViewer);
  return (
    <Suspense
      fallback={
        <div className="fv fv-stage fv-stage-empty">
          <Loading>Chargement de la visionneuse 3D…</Loading>
        </div>
      }
    >
      <ModelViewer url={url} filename={filename} />
    </Suspense>
  );
}

function FullViewer(props: AssetViewerProps) {
  const { url, mimeType, filename, width, height, durationMs } = props;
  const format = resolveFormat(mimeType, filename);
  if (format.kind === 'image') {
    return <ImageViewer url={url} filename={filename} width={width} height={height} />;
  }
  if (format.kind === 'audio') {
    return <AudioViewer url={url} filename={filename} durationMs={durationMs} />;
  }
  if (format.kind === 'model') return <LazyModelViewer url={url} filename={filename} />;
  return <FileCard format={format} filename={filename} />;
}

export function AssetViewer(props: AssetViewerProps) {
  const [attempt, setAttempt] = useState(0);
  if (props.variant === 'thumb') {
    const format = resolveFormat(props.mimeType, props.filename);
    return format.kind === 'image' ? (
      <ImageThumb key={props.url} {...props} />
    ) : (
      <FileTile format={format} filename={props.filename} durationMs={props.durationMs} />
    );
  }
  return (
    <ViewerBoundary
      key={`${props.url}#${attempt}`}
      onRetry={() => setAttempt((value) => value + 1)}
    >
      <FullViewer {...props} />
    </ViewerBoundary>
  );
}
