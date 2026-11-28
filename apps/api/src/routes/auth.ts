import type { FastifyPluginAsyncZod } from 'fastify-type-provider-zod';
import { z } from 'zod';
import { API_KEY_SCOPES, requireAuth, SESSION_COOKIE, setSessionCookie } from '../auth/context.js';
import { hashPassword, randomToken, sha256Hex, verifyPassword } from '../auth/crypto.js';
import { AppError, notFound, unauthorized } from '../lib/errors.js';
import type { AppDeps } from './deps.js';

const credentials = z.object({
  email: z.string().trim().toLowerCase().email().max(254),
  password: z.string().min(10).max(200),
});

// A fixed hash lets failed logins for unknown emails cost the same time as real ones.
const DUMMY_HASH_PROMISE = hashPassword('timing-equalization-only');

export const authRoutes =
  (deps: AppDeps): FastifyPluginAsyncZod =>
  async (app) => {
    const { db, config, audit } = deps;
    const strictLimit = {
      rateLimit: { max: config.AUTH_RATE_LIMIT_PER_MINUTE, timeWindow: '1 minute' },
    };

    async function startSession(userId: string): Promise<string> {
      const token = randomToken();
      await db.query(
        `INSERT INTO sessions (user_id, token_hash, expires_at) VALUES ($1, $2, now() + make_interval(hours => $3))`,
        [userId, sha256Hex(token), config.SESSION_TTL_HOURS],
      );
      return token;
    }

    app.post(
      '/v1/auth/register',
      { schema: { body: credentials }, config: strictLimit },
      async (req, reply) => {
        if (!config.ALLOW_REGISTRATION)
          throw new AppError(403, 'registration_closed', 'Registration is disabled');
        const hash = await hashPassword(req.body.password);
        const { rows } = await db.query<{
          id: string;
          email: string;
          role: 'user' | 'admin';
          created_at: Date;
        }>(
          `INSERT INTO users (email, password_hash) VALUES ($1, $2) ON CONFLICT (email) DO NOTHING
       RETURNING id, email, role, created_at`,
          [req.body.email, hash],
        );
        const user = rows[0];
        if (!user)
          throw new AppError(409, 'email_taken', 'An account already exists for this email');
        await audit(user.id, 'user.register', user.id, req.ip);
        setSessionCookie(reply, config, await startSession(user.id));
        return reply.code(201).send({
          id: user.id,
          email: user.email,
          role: user.role,
          createdAt: user.created_at.toISOString(),
        });
      },
    );

    app.post(
      '/v1/auth/login',
      { schema: { body: credentials }, config: strictLimit },
      async (req, reply) => {
        const { rows } = await db.query<{ id: string; password_hash: string }>(
          'SELECT id, password_hash FROM users WHERE email = $1',
          [req.body.email],
        );
        const user = rows[0];
        const ok = await verifyPassword(
          req.body.password,
          user?.password_hash ?? (await DUMMY_HASH_PROMISE),
        );
        if (!user || !ok) {
          await audit(null, 'user.login_failed', req.body.email, req.ip);
          throw new AppError(401, 'invalid_credentials', 'Invalid email or password');
        }
        await audit(user.id, 'user.login', user.id, req.ip);
        setSessionCookie(reply, config, await startSession(user.id));
        return reply.code(204).send();
      },
    );

    app.post('/v1/auth/logout', async (req, reply) => {
      const token = req.cookies[SESSION_COOKIE];
      if (token) await db.query('DELETE FROM sessions WHERE token_hash = $1', [sha256Hex(token)]);
      reply.clearCookie(SESSION_COOKIE, { path: '/' });
      return reply.code(204).send();
    });

    app.get('/v1/auth/me', async (req) => {
      const p = requireAuth(req);
      const { rows } = await db.query<{
        id: string;
        email: string;
        role: 'user' | 'admin';
        created_at: Date;
      }>('SELECT id, email, role, created_at FROM users WHERE id = $1', [p.userId]);
      const u = rows[0];
      if (!u) throw unauthorized();
      return { id: u.id, email: u.email, role: u.role, createdAt: u.created_at.toISOString() };
    });

    // API keys can only be managed from an interactive session, never by another API key.
    const sessionOnly = (req: Parameters<typeof requireAuth>[0]) => {
      const p = requireAuth(req);
      if (p.via !== 'session')
        throw new AppError(403, 'session_required', 'API keys are managed from a session');
      return p;
    };

    app.post(
      '/v1/api-keys',
      {
        schema: {
          body: z.object({
            name: z.string().trim().min(1).max(100),
            scopes: z.array(z.enum(API_KEY_SCOPES)).min(1),
          }),
        },
      },
      async (req, reply) => {
        const p = sessionOnly(req);
        const secret = `fk_${randomToken(32)}`;
        const { rows } = await db.query<{ id: string; created_at: Date }>(
          `INSERT INTO api_keys (user_id, name, prefix, key_hash, scopes) VALUES ($1,$2,$3,$4,$5) RETURNING id, created_at`,
          [
            p.userId,
            req.body.name,
            secret.slice(0, 10),
            sha256Hex(secret),
            [...new Set(req.body.scopes)],
          ],
        );
        const row = rows[0];
        if (!row) throw new Error('API key insert returned no row');
        await audit(p.userId, 'api_key.create', row.id, req.ip);
        // The secret is shown exactly once.
        return reply
          .code(201)
          .send({ id: row.id, name: req.body.name, scopes: req.body.scopes, key: secret });
      },
    );

    app.get('/v1/api-keys', async (req) => {
      const p = sessionOnly(req);
      const { rows } = await db.query(
        `SELECT id, name, prefix, scopes, created_at AS "createdAt", last_used_at AS "lastUsedAt"
         FROM api_keys WHERE user_id = $1 AND revoked_at IS NULL ORDER BY created_at DESC`,
        [p.userId],
      );
      return { items: rows };
    });

    app.delete(
      '/v1/api-keys/:id',
      { schema: { params: z.object({ id: z.string().uuid() }) } },
      async (req, reply) => {
        const p = sessionOnly(req);
        const res = await db.query(
          'UPDATE api_keys SET revoked_at = now() WHERE id = $1 AND user_id = $2 AND revoked_at IS NULL',
          [req.params.id, p.userId],
        );
        if (res.rowCount === 0) throw notFound('API key');
        await audit(p.userId, 'api_key.revoke', req.params.id, req.ip);
        return reply.code(204).send();
      },
    );
  };
