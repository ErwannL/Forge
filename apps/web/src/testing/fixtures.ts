import type { AssetDto, JobDto, ModelDto, ModelParamDto } from '@forge/shared';

export const seed: ModelParamDto = {
  name: 'seed',
  type: 'integer',
  label: 'Graine',
  description: '',
  default: 1,
  min: 0,
  max: 2_147_483_647,
  control: 'seed',
};

export function makeModel(over: Partial<ModelDto> = {}): ModelDto {
  return {
    id: 'forge/pixelate',
    version: '1.0.0',
    name: 'Pixel art',
    description: 'Algorithme déterministe.',
    kind: 'algorithmic',
    availability: 'available',
    studio: 'sprite',
    task: 'image-to-pixel-art',
    minInputs: 1,
    maxInputs: 1,
    inputMimeTypes: ['image/png', 'image/jpeg'],
    outputMimeTypes: ['image/png'],
    params: [
      {
        name: 'size',
        type: 'integer',
        label: 'Taille',
        description: 'Côté du sprite.',
        default: 64,
        min: 8,
        max: 256,
      },
      {
        name: 'palette',
        type: 'enum',
        label: 'Palette',
        description: '',
        default: 'auto',
        options: ['auto', 'gb'],
        optionLabels: ['De l’image', 'Console portable'],
      },
      {
        name: 'outline',
        type: 'boolean',
        label: 'Contour',
        description: '',
        default: false,
        advanced: true,
      },
      {
        name: 'title',
        type: 'text',
        label: 'Titre',
        description: '',
        default: '',
        maxLength: 40,
      },
      seed,
    ],
    presets: [{ name: 'Icône', params: { size: 32, palette: 'gb' } }],
    costUnits: 1,
    timeoutSeconds: 60,
    license: { code: 'Forge', weights: null, notes: '' },
    ...over,
  };
}

export function makeAsset(over: Partial<AssetDto> = {}): AssetDto {
  return {
    id: 'a1',
    projectId: 'p1',
    kind: 'input',
    filename: 'chat.png',
    mimeType: 'image/png',
    sizeBytes: 2048,
    sha256: 'x',
    width: 32,
    height: 32,
    durationMs: null,
    sourceJobId: null,
    parentAssetId: null,
    externalRef: null,
    createdAt: '2026-01-01T10:00:00.000Z',
    ...over,
  };
}

export function makeJob(over: Partial<JobDto> = {}): JobDto {
  return {
    id: 'j1',
    projectId: 'p1',
    modelId: 'forge/pixelate',
    modelVersion: '1.0.0',
    status: 'succeeded',
    stage: null,
    params: { size: 32, palette: 'gb', outline: false, title: '', seed: 7 },
    inputAssetIds: ['a1'],
    outputAssetIds: ['o1'],
    attempts: 1,
    maxAttempts: 3,
    cancelRequested: false,
    error: null,
    externalRef: null,
    costUnits: 1,
    createdAt: '2026-01-01T10:01:00.000Z',
    startedAt: '2026-01-01T10:01:01.000Z',
    finishedAt: '2026-01-01T10:01:03.000Z',
    ...over,
  };
}

export const assetMap = (...assets: AssetDto[]) => new Map(assets.map((a) => [a.id, a]));
