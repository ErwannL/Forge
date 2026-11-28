import type { FastifyPluginAsyncZod } from 'fastify-type-provider-zod';
import { z } from 'zod';
import { getOwnedAsset, storeImageAsset } from '../assets/assetService.js';
import { requireAuth } from '../auth/context.js';
import { AppError, notFound } from '../lib/errors.js';
import { assetDto, projectDto, type AssetRow, type ProjectRow } from '../lib/mappers.js';
import { decodeCursor, pageQuery, paginate } from '../lib/pagination.js';
import type { AppDeps } from './deps.js';

const idParams = z.object({ id: z.string().uuid() });
const externalRef = z.string().trim().min(1).max(200).nullable().optional();
const projectBody = z.object({
  name: z.string().trim().min(1).max(120),
  description: z.string().trim().max(2000).nullable().optional(),
  externalRef,
});

export const projectRoutes =
  (deps: AppDeps): FastifyPluginAsyncZod =>
  async (app) => {
    const { db, config, storage, audit } = deps;

    async function ownedProject(ownerId: string, id: string): Promise<ProjectRow> {
      const { rows } = await db.query<ProjectRow>(
        'SELECT * FROM projects WHERE id = $1 AND owner_id = $2 AND deleted_at IS NULL',
        [id, ownerId],
      );
      const row = rows[0];
      if (!row) throw notFound('Project');
      return row;
    }

    app.get('/v1/projects', { schema: { querystring: pageQuery } }, async (req) => {
      const p = requireAuth(req, 'projects:read');
      const cursor = decodeCursor(req.query.cursor);
      const { rows } = await db.query<ProjectRow>(
        `SELECT * FROM projects WHERE owner_id = $1 AND deleted_at IS NULL
         AND ($2::timestamptz IS NULL OR (created_at, id) < ($2, $3::uuid))
       ORDER BY created_at DESC, id DESC LIMIT $4`,
        [p.userId, cursor?.createdAt ?? null, cursor?.id ?? null, req.query.limit + 1],
      );
      const page = paginate(rows, req.query.limit);
      return { items: page.items.map(projectDto), nextCursor: page.nextCursor };
    });

    app.post('/v1/projects', { schema: { body: projectBody } }, async (req, reply) => {
      const p = requireAuth(req, 'projects:write');
      const { rows } = await db.query<ProjectRow>(
        'INSERT INTO projects (owner_id, name, description, external_ref) VALUES ($1,$2,$3,$4) RETURNING *',
        [p.userId, req.body.name, req.body.description ?? null, req.body.externalRef ?? null],
      );
      const row = rows[0] as ProjectRow;
      await audit(p.userId, 'project.create', row.id, req.ip);
      return reply.code(201).send(projectDto(row));
    });

    app.get('/v1/projects/:id', { schema: { params: idParams } }, async (req) => {
      const p = requireAuth(req, 'projects:read');
      return projectDto(await ownedProject(p.userId, req.params.id));
    });

    app.patch(
      '/v1/projects/:id',
      { schema: { params: idParams, body: projectBody.partial() } },
      async (req) => {
        const p = requireAuth(req, 'projects:write');
        const cur = await ownedProject(p.userId, req.params.id);
        const { rows } = await db.query<ProjectRow>(
          `UPDATE projects SET name = $2, description = $3, external_ref = $4, updated_at = now()
        WHERE id = $1 RETURNING *`,
          [
            cur.id,
            req.body.name ?? cur.name,
            req.body.description === undefined ? cur.description : req.body.description,
            req.body.externalRef === undefined ? cur.external_ref : req.body.externalRef,
          ],
        );
        return projectDto(rows[0] as ProjectRow);
      },
    );

    /** Soft delete; blobs are purged by the retention process documented in docs/storage.md. */
    app.delete('/v1/projects/:id', { schema: { params: idParams } }, async (req, reply) => {
      const p = requireAuth(req, 'projects:write');
      const cur = await ownedProject(p.userId, req.params.id);
      const active = await db.query(
        `SELECT 1 FROM jobs WHERE project_id = $1 AND status IN ('queued','running')`,
        [cur.id],
      );
      if ((active.rowCount ?? 0) > 0)
        throw new AppError(409, 'project_busy', 'Cancel active jobs before deleting');
      await db.query('UPDATE projects SET deleted_at = now() WHERE id = $1', [cur.id]);
      await audit(p.userId, 'project.delete', cur.id, req.ip);
      return reply.code(204).send();
    });

    app.post('/v1/projects/:id/assets', { schema: { params: idParams } }, async (req, reply) => {
      const p = requireAuth(req, 'assets:write');
      const project = await ownedProject(p.userId, req.params.id);
      const file = await req.file({ limits: { fileSize: config.UPLOAD_MAX_BYTES, files: 1 } });
      if (!file) throw new AppError(400, 'file_missing', 'Multipart field "file" is required');
      const data = await file.toBuffer();
      const row = await storeImageAsset(db, storage, config, {
        projectId: project.id,
        ownerId: p.userId,
        kind: 'input',
        data,
        originalName: file.filename,
      });
      await audit(p.userId, 'asset.upload', row.id, req.ip);
      return reply.code(201).send(assetDto(row));
    });

    app.get(
      '/v1/projects/:id/assets',
      {
        schema: {
          params: idParams,
          querystring: pageQuery.extend({ kind: z.enum(['input', 'output']).optional() }),
        },
      },
      async (req) => {
        const p = requireAuth(req, 'assets:read');
        await ownedProject(p.userId, req.params.id);
        const cursor = decodeCursor(req.query.cursor);
        const { rows } = await db.query<AssetRow>(
          `SELECT * FROM assets WHERE project_id = $1 AND deleted_at IS NULL AND ($2::text IS NULL OR kind = $2)
           AND ($3::timestamptz IS NULL OR (created_at, id) < ($3, $4::uuid))
         ORDER BY created_at DESC, id DESC LIMIT $5`,
          [
            req.params.id,
            req.query.kind ?? null,
            cursor?.createdAt ?? null,
            cursor?.id ?? null,
            req.query.limit + 1,
          ],
        );
        const page = paginate(rows, req.query.limit);
        return { items: page.items.map(assetDto), nextCursor: page.nextCursor };
      },
    );

    app.get('/v1/assets/:id', { schema: { params: idParams } }, async (req) => {
      const p = requireAuth(req, 'assets:read');
      return assetDto(await getOwnedAsset(db, p.userId, req.params.id));
    });

    app.get(
      '/v1/assets/:id/content',
      {
        schema: {
          params: idParams,
          querystring: z.object({ download: z.enum(['0', '1']).default('0') }),
        },
      },
      async (req, reply) => {
        const p = requireAuth(req, 'assets:read');
        const asset = await getOwnedAsset(db, p.userId, req.params.id);
        const disposition = req.query.download === '1' ? 'attachment' : 'inline';
        return reply
          .header('Content-Type', asset.mime_type)
          .header('Content-Length', String(asset.size_bytes))
          .header(
            'Content-Disposition',
            `${disposition}; filename*=UTF-8''${encodeURIComponent(asset.filename)}`,
          )
          .header('X-Content-Type-Options', 'nosniff')
          .header('Content-Security-Policy', "default-src 'none'; sandbox")
          .header('Cache-Control', 'private, max-age=300')
          .header('ETag', `"${asset.sha256}"`)
          .send(await storage.stream(asset.storage_key));
      },
    );

    app.delete('/v1/assets/:id', { schema: { params: idParams } }, async (req, reply) => {
      const p = requireAuth(req, 'assets:write');
      const asset = await getOwnedAsset(db, p.userId, req.params.id);
      await db.query('UPDATE assets SET deleted_at = now() WHERE id = $1', [asset.id]);
      await audit(p.userId, 'asset.delete', asset.id, req.ip);
      return reply.code(204).send();
    });
  };
