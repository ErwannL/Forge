import type { JobErrorCode, JobStage, JobStatus } from './jobs.js';

export interface UserDto {
  id: string;
  email: string;
  role: 'user' | 'admin';
  createdAt: string;
}

export interface ProjectDto {
  id: string;
  name: string;
  description: string | null;
  externalRef: string | null;
  createdAt: string;
  updatedAt: string;
}

export interface AssetDto {
  id: string;
  projectId: string;
  kind: 'input' | 'output';
  filename: string;
  mimeType: string;
  sizeBytes: number;
  sha256: string;
  width: number | null;
  height: number | null;
  /** Duration of audio assets, when it can be read from the file. */
  durationMs: number | null;
  sourceJobId: string | null;
  parentAssetId: string | null;
  externalRef: string | null;
  createdAt: string;
}

export interface JobDto {
  id: string;
  projectId: string;
  modelId: string;
  modelVersion: string;
  status: JobStatus;
  stage: JobStage | null;
  params: Record<string, unknown>;
  inputAssetIds: string[];
  outputAssetIds: string[];
  attempts: number;
  maxAttempts: number;
  cancelRequested: boolean;
  error: { code: JobErrorCode; message: string } | null;
  externalRef: string | null;
  costUnits: number;
  createdAt: string;
  startedAt: string | null;
  finishedAt: string | null;
}

export type ModelAvailability = 'available' | 'experimental' | 'planned';
export type ModelKind = 'algorithmic' | 'ai';

/** Creation studio a model belongs to; drives navigation in the web app. */
export const MODEL_STUDIOS = ['sprite', 'texture', 'model3d', 'music', 'sfx', 'voice'] as const;
export type ModelStudio = (typeof MODEL_STUDIOS)[number];

export interface ModelParamDto {
  name: string;
  type: 'integer' | 'boolean' | 'enum' | 'text';
  label: string;
  description: string;
  default: number | boolean | string;
  min?: number;
  max?: number;
  options?: string[];
  /** Human-readable option names, same order as `options`. */
  optionLabels?: string[];
  /** `text` only. */
  maxLength?: number;
  placeholder?: string;
  /** Rendering hint: `seed` shows a dice button, `multiline` a textarea. */
  control?: 'seed' | 'multiline';
  /** Shown under a collapsed "advanced" section. */
  advanced?: boolean;
}

/** One-click parameter set offered by the UI. Missing parameters keep their default. */
export interface ModelPresetDto {
  name: string;
  params: Record<string, number | boolean | string>;
}

export interface ModelDto {
  id: string;
  version: string;
  name: string;
  description: string;
  kind: ModelKind;
  availability: ModelAvailability;
  studio: ModelStudio;
  task: string;
  /** Number of input assets the model takes (0 for text- or parameter-driven models). */
  minInputs: number;
  maxInputs: number;
  inputMimeTypes: string[];
  outputMimeTypes: string[];
  params: ModelParamDto[];
  presets: ModelPresetDto[];
  costUnits: number;
  timeoutSeconds: number;
  license: { code: string; weights: string | null; notes: string };
}

export interface Page<T> {
  items: T[];
  nextCursor: string | null;
}

export interface UsageDto {
  periodStart: string;
  unitsUsed: number;
  unitsLimit: number;
  activeJobs: number;
  activeJobsLimit: number;
}

export interface ApiErrorBody {
  error: { code: string; message: string; details?: unknown };
}
