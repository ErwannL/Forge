import { randomUUID } from 'node:crypto';
import type pg from 'pg';
import type { Config } from '../config.js';
import type { Db, DbClient } from '../db/pool.js';
import { extensionFor, inspectFile, InvalidFileError, safeFilename } from '../files/inspect.js';
import { AppError, notFound } from '../lib/errors.js';
import type { AssetRow } from '../lib/mappers.js';
import type { Storage } from '../storage/storage.js';

export interface NewAsset {
  projectId: string;
  ownerId: string;
  kind: 'input' | 'output';
  data: Buffer;
  originalName: string | undefined;
  sourceJobId?: string | null;
  parentAssetId?: string | null;
  externalRef?: string | null;
}

/**
 * Validates and stores a file, then records its metadata. The MIME type, size and checksum
 * are computed server-side; the client-declared type and name are never trusted.
 */
export async function storeAsset(
  db: DbClient,
  storage: Storage,
  config: Config,
  a: NewAsset,
): Promise<AssetRow> {
  if (a.data.length === 0) throw new AppError(400, 'empty_file', 'File is empty');
  const maxBytes = a.kind === 'output' ? config.OUTPUT_MAX_BYTES : config.UPLOAD_MAX_BYTES;
  if (a.data.length > maxBytes) {
    throw new AppError(413, 'file_too_large', `File exceeds ${maxBytes} bytes`);
  }
  let info;
  try {
    info = inspectFile(a.data, config.UPLOAD_MAX_PIXELS, a.kind);
  } catch (err) {
    if (err instanceof InvalidFileError) throw new AppError(415, 'unsupported_file', err.message);
    throw err;
  }
  const id = randomUUID();
  const ext = extensionFor(info.mime);
  const key = `projects/${a.projectId}/${a.kind}s/${id}.${ext}`;
  const stored = await storage.put(key, a.data);
  try {
    const { rows } = await db.query<AssetRow>(
      `INSERT INTO assets (id, project_id, owner_id, kind, storage_key, filename, mime_type, size_bytes,
         sha256, width, height, source_job_id, parent_asset_id, external_ref, metadata)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15) RETURNING *`,
      [
        id,
        a.projectId,
        a.ownerId,
        a.kind,
        key,
        safeFilename(a.originalName, ext),
        info.mime,
        stored.sizeBytes,
        stored.sha256,
        info.width,
        info.height,
        a.sourceJobId ?? null,
        a.parentAssetId ?? null,
        a.externalRef ?? null,
        info.durationMs === null ? {} : { durationMs: info.durationMs },
      ],
    );
    return rows[0] as AssetRow;
  } catch (err) {
    // Do not leave orphaned blobs when the metadata insert fails.
    await storage.delete(key);
    throw err;
  }
}

/** Loads an asset only if it belongs to `ownerId`; foreign assets are reported as not found. */
export async function getOwnedAsset(
  db: Db | pg.PoolClient,
  ownerId: string,
  assetId: string,
): Promise<AssetRow> {
  const { rows } = await db.query<AssetRow>(
    `SELECT a.* FROM assets a JOIN projects p ON p.id = a.project_id
      WHERE a.id = $1 AND a.owner_id = $2 AND a.deleted_at IS NULL AND p.deleted_at IS NULL`,
    [assetId, ownerId],
  );
  const row = rows[0];
  if (!row) throw notFound('Asset');
  return row;
}
