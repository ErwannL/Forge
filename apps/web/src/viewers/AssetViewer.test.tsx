// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { AssetViewer, type AssetViewerProps } from './AssetViewer';

const loadModelViewer = vi.hoisted(() => vi.fn());
vi.mock('./ModelViewer', () => {
  loadModelViewer();
  return { ModelViewer: ({ filename }: { filename: string }) => <p>Vue 3D de {filename}</p> };
});

const show = (props: Partial<AssetViewerProps>) =>
  render(
    <AssetViewer
      url="/v1/assets/1/content"
      mimeType="image/png"
      filename="héros.png"
      width={32}
      height={32}
      durationMs={null}
      variant="full"
      {...props}
    />,
  );

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('AssetViewer', () => {
  it('shows an icon tile for a GLB thumbnail without loading the 3D viewer', () => {
    show({ mimeType: 'model/gltf-binary', filename: 'coffre.glb', variant: 'thumb' });
    expect(screen.getByRole('img', { name: 'Modèle 3D GLB, coffre.glb' })).toBeTruthy();
    expect(loadModelViewer).not.toHaveBeenCalled();
  });

  it('loads the 3D viewer on demand', async () => {
    show({ mimeType: 'model/gltf-binary', filename: 'coffre.glb' });
    expect(await screen.findByText('Vue 3D de coffre.glb')).toBeTruthy();
  });

  it('writes the duration on sound thumbnails', () => {
    show({ mimeType: 'audio/wav', filename: 'pas.wav', durationMs: 65_000, variant: 'thumb' });
    expect(screen.getByText('1:05')).toBeTruthy();
  });

  it('names files that have no viewer', () => {
    show({ mimeType: 'audio/midi', filename: 'theme.mid' });
    expect(screen.getByText('Partition MIDI')).toBeTruthy();
  });

  it('offers a retry when an image fails', () => {
    show({});
    fireEvent.error(screen.getByAltText('héros.png'));
    expect(screen.getByRole('alert').textContent).toContain('pas pu être affichée');
    fireEvent.click(screen.getByRole('button', { name: 'Réessayer' }));
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('zooms pixel art by whole factors', () => {
    show({});
    fireEvent.click(screen.getByRole('button', { name: 'Zoom avant' }));
    expect(screen.getByLabelText('Niveau de zoom').textContent).toBe('200\u202f%');
  });

  it('explains why a sound could not be loaded', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(null, { status: 404 })),
    );
    show({ mimeType: 'audio/wav', filename: 'pas.wav' });
    expect((await screen.findByRole('alert')).textContent).toContain('n’existe plus');
  });
});
