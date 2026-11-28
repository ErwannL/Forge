import { JOB_ERROR_CODES, JOB_STAGES } from '@forge/shared';
import type { FastifyPluginAsyncZod } from 'fastify-type-provider-zod';
import { z } from 'zod';
import { requireWorker } from '../auth/context.js';
import { findModel } from '../catalog/catalog.js';
import { AppError } from '../lib/errors.js';
import type { AppDeps } from './deps.js';

const workerId = z.string().regex(/^[A-Za-z0-9._:-]{1,100}$/);
const jobParams = z.object({ id: z.string().uuid() });
const workerBody = z.object({ workerId });

/**
 * Internal worker protocol (bearer WORKER_TOKEN). Not part of the public API surface and
 * hidden from the OpenAPI document; see docs/worker-protocol.md.
 */
export const workerRoutes =
  (deps: AppDeps): FastifyPluginAsyncZod =>
  async (app) => {
    const { config, storage, workers } = deps;

    app.addHook('onRequest', async (req) => requireWorker(config, req));

    app.post(
      '/claim',
      {
        schema: {
          hide: true,
          body: z.object({ workerId, models: z.array(z.string().max(200)).min(1).max(50) }),
        },
      },
      async (req, reply) => {
        const job = await workers.claim(req.body.workerId, req.body.models);
        if (!job) return reply.code(204).send();
        const model = findModel(job.model_id);
        return {
          id: job.id,
          modelId: job.model_id,
          modelVersion: job.model_version,
          params: job.params,
          inputAssetIds: job.input_asset_ids,
          attempt: job.attempts,
          timeoutSeconds: job.timeout_seconds,
          leaseSeconds: config.JOB_LEASE_SECONDS,
          outputMimeTypes: model?.outputMimeTypes ?? [],
        };
      },
    );

    app.post(
      '/jobs/:id/heartbeat',
      {
        schema: {
          hide: true,
          params: jobParams,
          body: workerBody.extend({ stage: z.enum(JOB_STAGES).nullable() }),
        },
      },
      async (req) => workers.heartbeat(req.params.id, req.body.workerId, req.body.stage),
    );

    app.get(
      '/jobs/:id/inputs/:assetId',
      {
        schema: {
          hide: true,
          params: jobParams.extend({ assetId: z.string().uuid() }),
          querystring: workerBody,
        },
      },
      async (req, reply) => {
        const asset = await workers.readInput(
          req.params.id,
          req.query.workerId,
          req.params.assetId,
        );
        return reply
          .header('Content-Type', asset.mime_type)
          .send(await storage.stream(asset.storage_key));
      },
    );

    app.post(
      '/jobs/:id/outputs',
      { schema: { hide: true, params: jobParams, querystring: workerBody } },
      async (req, reply) => {
        const file = await req.file({ limits: { fileSize: config.UPLOAD_MAX_BYTES, files: 1 } });
        if (!file) throw new AppError(400, 'file_missing', 'Multipart field "file" is required');
        const asset = await workers.addOutput(
          req.params.id,
          req.query.workerId,
          await file.toBuffer(),
          file.filename,
        );
        return reply.code(201).send({ id: asset.id });
      },
    );

    app.post(
      '/jobs/:id/complete',
      {
        schema: {
          hide: true,
          params: jobParams,
          body: workerBody.extend({ metrics: z.record(z.string(), z.unknown()).default({}) }),
        },
      },
      async (req) => {
        const job = await workers.complete(req.params.id, req.body.workerId, req.body.metrics);
        return { status: job.status };
      },
    );

    app.post(
      '/jobs/:id/fail',
      {
        schema: {
          hide: true,
          params: jobParams,
          body: workerBody.extend({
            error: z.object({
              code: z.enum(JOB_ERROR_CODES),
              message: z.string().max(4000),
              retryable: z.boolean(),
            }),
          }),
        },
      },
      async (req) => {
        const job = await workers.fail(req.params.id, req.body.workerId, req.body.error);
        return { status: job.status };
      },
    );

    app.post(
      '/jobs/:id/cancelled',
      { schema: { hide: true, params: jobParams, body: workerBody } },
      async (req) => {
        const job = await workers.acknowledgeCancel(req.params.id, req.body.workerId);
        return { status: job.status };
      },
    );
  };
