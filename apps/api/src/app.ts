import cookie from '@fastify/cookie';
import cors from '@fastify/cors';
import multipart from '@fastify/multipart';
import rateLimit from '@fastify/rate-limit';
import swagger from '@fastify/swagger';
import swaggerUi from '@fastify/swagger-ui';
import Fastify, { type FastifyError, type FastifyInstance } from 'fastify';
import {
  jsonSchemaTransform,
  serializerCompiler,
  validatorCompiler,
  type ZodTypeProvider,
} from 'fastify-type-provider-zod';
import { CSRF_HEADER, resolvePrincipal } from './auth/context.js';
import type { Config } from './config.js';
import type { Db } from './db/pool.js';
import { WorkerService } from './jobs/workerService.js';
import { AppError } from './lib/errors.js';
import { authRoutes } from './routes/auth.js';
import type { AppDeps } from './routes/deps.js';
import { jobRoutes } from './routes/jobs.js';
import { projectRoutes } from './routes/projects.js';
import { workerRoutes } from './routes/worker.js';
import type { Storage } from './storage/storage.js';

/** Header names whose values must never reach the logs. */
const REDACT = ['req.headers.authorization', 'req.headers.cookie', 'res.headers["set-cookie"]'];

export async function buildApp(config: Config, db: Db, storage: Storage): Promise<FastifyInstance> {
  const app = Fastify({
    logger: { level: config.LOG_LEVEL, redact: REDACT },
    trustProxy: config.NODE_ENV === 'production',
    bodyLimit: 1024 * 1024,
    genReqId: () => crypto.randomUUID(),
  }).withTypeProvider<ZodTypeProvider>();

  app.setValidatorCompiler(validatorCompiler);
  app.setSerializerCompiler(serializerCompiler);

  const deps: AppDeps = {
    db,
    config,
    storage,
    workers: new WorkerService(db, storage, config),
    audit: async (userId, action, target, ip) => {
      await db.query('INSERT INTO audit_log (user_id, action, target, ip) VALUES ($1,$2,$3,$4)', [
        userId,
        action,
        target,
        ip,
      ]);
    },
  };
  app.decorate('deps', deps);

  app.setErrorHandler((err: FastifyError | AppError, req, reply) => {
    if (err instanceof AppError) {
      return reply
        .code(err.statusCode)
        .send({ error: { code: err.code, message: err.message, details: err.details } });
    }
    if ('validation' in err && err.validation) {
      return reply.code(400).send({
        error: { code: 'validation_error', message: 'Invalid request', details: err.validation },
      });
    }
    const status = 'statusCode' in err && err.statusCode ? err.statusCode : 500;
    if (status < 500) {
      const code =
        status === 413 ? 'file_too_large' : status === 429 ? 'rate_limited' : 'bad_request';
      return reply.code(status).send({ error: { code, message: err.message } });
    }
    req.log.error({ err }, 'unhandled error');
    // Never leak internals: the request id lets operators correlate with logs.
    return reply
      .code(500)
      .send({ error: { code: 'internal', message: `Internal error (request ${req.id})` } });
  });

  await app.register(cookie);
  await app.register(multipart, {
    limits: { fileSize: config.UPLOAD_MAX_BYTES, files: 1, fields: 5 },
  });
  await app.register(cors, {
    origin: config.CORS_ORIGINS,
    credentials: true,
    allowedHeaders: ['content-type', 'authorization', 'idempotency-key', CSRF_HEADER],
  });
  await app.register(swagger, {
    openapi: {
      info: { title: 'Forge API', version: '1.0.0', description: 'Forge public HTTP API (v1).' },
      components: {
        securitySchemes: {
          apiKey: { type: 'http', scheme: 'bearer', description: 'API key `fk_...`' },
          session: { type: 'apiKey', in: 'cookie', name: 'forge_session' },
        },
      },
    },
    transform: jsonSchemaTransform,
  });
  await app.register(swaggerUi, { routePrefix: '/docs' });

  app.get('/healthz', { schema: { hide: true } }, async () => {
    await db.query('SELECT 1');
    return { status: 'ok' };
  });

  await app.register(async (pub) => {
    await pub.register(rateLimit, { max: config.RATE_LIMIT_PER_MINUTE, timeWindow: '1 minute' });
    pub.addHook('onRequest', async (req) => {
      req.principal = (await resolvePrincipal(db, req)) ?? undefined;
    });
    await pub.register(authRoutes(deps));
    await pub.register(projectRoutes(deps));
    await pub.register(jobRoutes(deps));
  });

  await app.register(workerRoutes(deps), { prefix: '/internal/v1/worker' });

  return app;
}

declare module 'fastify' {
  interface FastifyInstance {
    deps: AppDeps;
  }
}
