import { JOB_STATUSES } from '@forge/shared';
import type { FastifyPluginAsyncZod } from 'fastify-type-provider-zod';
import { z } from 'zod';
import { requireAuth } from '../auth/context.js';
import { CATALOG, toModelDto } from '../catalog/catalog.js';
import { cancelJob, createJob, getJob } from '../jobs/jobService.js';
import { notFound } from '../lib/errors.js';
import { JOB_SELECT, jobDto, type JobRow } from '../lib/mappers.js';
import { decodeCursor, pageQuery, paginate } from '../lib/pagination.js';
import { getUsage } from '../quotas/quotas.js';
import type { AppDeps } from './deps.js';

const idParams = z.object({ id: z.string().uuid() });

export const jobRoutes =
  (deps: AppDeps): FastifyPluginAsyncZod =>
  async (app) => {
    const { db, config, audit } = deps;

    app.get('/v1/models', async () => ({ items: CATALOG.map(toModelDto) }));

    app.get('/v1/usage', async (req) => {
      const p = requireAuth(req);
      return getUsage(db, config, p.userId);
    });

    app.post(
      '/v1/jobs',
      {
        schema: {
          headers: z
            .object({ 'idempotency-key': z.string().min(8).max(200).optional() })
            .passthrough(),
          body: z.object({
            projectId: z.string().uuid(),
            modelId: z.string().min(1).max(200),
            params: z.record(z.string(), z.unknown()).default({}),
            inputAssetIds: z.array(z.string().uuid()).max(8).default([]),
            externalRef: z.string().trim().min(1).max(200).nullable().optional(),
          }),
        },
      },
      async (req, reply) => {
        const p = requireAuth(req, 'jobs:write');
        const { job, replayed } = await createJob(db, config, {
          ownerId: p.userId,
          projectId: req.body.projectId,
          modelId: req.body.modelId,
          params: req.body.params,
          inputAssetIds: req.body.inputAssetIds,
          externalRef: req.body.externalRef ?? null,
          idempotencyKey: req.headers['idempotency-key'] ?? null,
        });
        if (!replayed) await audit(p.userId, 'job.create', job.id, req.ip);
        return reply
          .code(replayed ? 200 : 202)
          .header('Location', `/v1/jobs/${job.id}`)
          .send(jobDto(job));
      },
    );

    app.get(
      '/v1/projects/:id/jobs',
      {
        schema: {
          params: idParams,
          querystring: pageQuery.extend({ status: z.enum(JOB_STATUSES).optional() }),
        },
      },
      async (req) => {
        const p = requireAuth(req, 'jobs:read');
        const owned = await db.query(
          'SELECT 1 FROM projects WHERE id = $1 AND owner_id = $2 AND deleted_at IS NULL',
          [req.params.id, p.userId],
        );
        if (owned.rowCount === 0) throw notFound('Project');
        const cursor = decodeCursor(req.query.cursor);
        const { rows } = await db.query<JobRow>(
          `SELECT ${JOB_SELECT} FROM jobs j WHERE j.project_id = $1 AND ($2::text IS NULL OR j.status = $2)
           AND ($3::timestamptz IS NULL OR (j.created_at, j.id) < ($3, $4::uuid))
         ORDER BY j.created_at DESC, j.id DESC LIMIT $5`,
          [
            req.params.id,
            req.query.status ?? null,
            cursor?.createdAt ?? null,
            cursor?.id ?? null,
            req.query.limit + 1,
          ],
        );
        const page = paginate(rows, req.query.limit);
        return { items: page.items.map(jobDto), nextCursor: page.nextCursor };
      },
    );

    app.get('/v1/jobs/:id', { schema: { params: idParams } }, async (req) => {
      const p = requireAuth(req, 'jobs:read');
      return jobDto(await getJob(db, p.userId, req.params.id));
    });

    app.get('/v1/jobs/:id/events', { schema: { params: idParams } }, async (req) => {
      const p = requireAuth(req, 'jobs:read');
      await getJob(db, p.userId, req.params.id);
      const { rows } = await db.query(
        `SELECT from_status AS "from", to_status AS "to", detail, created_at AS "at"
         FROM job_events WHERE job_id = $1 ORDER BY id`,
        [req.params.id],
      );
      return { items: rows };
    });

    app.post('/v1/jobs/:id/cancel', { schema: { params: idParams } }, async (req) => {
      const p = requireAuth(req, 'jobs:write');
      const job = await cancelJob(db, p.userId, req.params.id);
      await audit(p.userId, 'job.cancel', job.id, req.ip);
      return jobDto(job);
    });
  };
