import type {
  AssetDto,
  JobDto,
  JobErrorCode,
  JobStage,
  JobStatus,
  ProjectDto,
} from '@forge/shared';

export interface ProjectRow {
  id: string;
  owner_id: string;
  name: string;
  description: string | null;
  external_ref: string | null;
  created_at: Date;
  updated_at: Date;
}

export interface AssetRow {
  id: string;
  project_id: string;
  owner_id: string;
  kind: 'input' | 'output';
  storage_key: string;
  filename: string;
  mime_type: string;
  size_bytes: string;
  sha256: string;
  width: number | null;
  height: number | null;
  source_job_id: string | null;
  parent_asset_id: string | null;
  external_ref: string | null;
  metadata: { durationMs?: number };
  created_at: Date;
}

export interface JobRow {
  id: string;
  project_id: string;
  owner_id: string;
  model_id: string;
  model_version: string;
  status: JobStatus;
  stage: JobStage | null;
  params: Record<string, unknown>;
  input_asset_ids: string[];
  attempts: number;
  max_attempts: number;
  timeout_seconds: number;
  cost_units: number;
  idempotency_key: string | null;
  request_hash: string | null;
  external_ref: string | null;
  worker_id: string | null;
  lease_expires_at: Date | null;
  cancel_requested_at: Date | null;
  error_code: JobErrorCode | null;
  error_message: string | null;
  created_at: Date;
  started_at: Date | null;
  finished_at: Date | null;
  output_asset_ids?: string[] | null;
}

const iso = (d: Date | null) => (d ? d.toISOString() : null);

export function projectDto(r: ProjectRow): ProjectDto {
  return {
    id: r.id,
    name: r.name,
    description: r.description,
    externalRef: r.external_ref,
    createdAt: r.created_at.toISOString(),
    updatedAt: r.updated_at.toISOString(),
  };
}

export function assetDto(r: AssetRow): AssetDto {
  return {
    id: r.id,
    projectId: r.project_id,
    kind: r.kind,
    filename: r.filename,
    mimeType: r.mime_type,
    sizeBytes: Number(r.size_bytes),
    sha256: r.sha256,
    width: r.width,
    height: r.height,
    durationMs: r.metadata.durationMs ?? null,
    sourceJobId: r.source_job_id,
    parentAssetId: r.parent_asset_id,
    externalRef: r.external_ref,
    createdAt: r.created_at.toISOString(),
  };
}

export function jobDto(r: JobRow): JobDto {
  return {
    id: r.id,
    projectId: r.project_id,
    modelId: r.model_id,
    modelVersion: r.model_version,
    status: r.status,
    stage: r.stage,
    params: r.params,
    inputAssetIds: r.input_asset_ids,
    outputAssetIds: r.output_asset_ids ?? [],
    attempts: r.attempts,
    maxAttempts: r.max_attempts,
    cancelRequested: r.cancel_requested_at !== null,
    error: r.error_code ? { code: r.error_code, message: r.error_message ?? '' } : null,
    externalRef: r.external_ref,
    costUnits: r.cost_units,
    createdAt: r.created_at.toISOString(),
    startedAt: iso(r.started_at),
    finishedAt: iso(r.finished_at),
  };
}

/** SELECT list for jobs including their (non-deleted) output asset ids. */
export const JOB_SELECT = `j.*, COALESCE((SELECT array_agg(a.id ORDER BY a.created_at) FROM assets a
  WHERE a.source_job_id = j.id AND a.kind = 'output' AND a.deleted_at IS NULL), '{}') AS output_asset_ids`;
