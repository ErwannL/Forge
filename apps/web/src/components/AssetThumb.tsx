import type { AssetDto } from '@forge/shared';
import { assetUrl } from '../api.js';
import { AssetViewer } from '../viewers/AssetViewer.js';

interface Props {
  asset: AssetDto;
  variant?: 'full' | 'thumb';
}

export function AssetThumb({ asset, variant = 'thumb' }: Props) {
  return (
    <span className={`asset ${variant}`}>
      <AssetViewer
        url={assetUrl(asset.id)}
        mimeType={asset.mimeType}
        filename={asset.filename}
        width={asset.width}
        height={asset.height}
        durationMs={asset.durationMs}
        variant={variant}
      />
    </span>
  );
}
