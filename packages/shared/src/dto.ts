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

export interface ModelParamDto {
  name: string;
  type: 'integer' | 'boolean' | 'enum';
  label: string;
  description: string;
  default: number | boolean | string;
  min?: number;
  max?: number;
  options?: string[];
}

export interface ModelDto {
  id: string;
  version: string;
  name: string;
  description: string;
  kind: ModelKind;
  availability: ModelAvailability;
  task: string;
  inputMimeTypes: string[];
  outputMimeTypes: string[];
  params: ModelParamDto[];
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
