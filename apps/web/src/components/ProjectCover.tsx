import type { AssetDto } from '@forge/shared';
import { useEffect, useState } from 'react';
import { api } from '../api.js';
import { AssetThumb } from './AssetThumb.js';

const SHOWN = 4;

/** Latest creations of a project. Purely decorative: a failure leaves the strip empty. */
export function ProjectCover({ projectId }: { projectId: string }) {
  const [outputs, setOutputs] = useState<AssetDto[]>([]);
  useEffect(() => {
    let current = true;
    api.latestOutputs(projectId, 12).then(
      (page) => {
        const images = page.items.filter((a) => a.mimeType.startsWith('image/'));
        if (current) setOutputs(images.slice(0, SHOWN));
      },
      () => undefined,
    );
    return () => {
      current = false;
    };
  }, [projectId]);
  return (
    <span className="cover" aria-hidden="true">
      {Array.from({ length: SHOWN }, (_, i) => {
        const asset = outputs[i];
        return <span key={i}>{asset && <AssetThumb asset={asset} />}</span>;
      })}
    </span>
  );
}
