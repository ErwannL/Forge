import type { FastifyReply, FastifyRequest } from 'fastify';
import type { Config } from '../config.js';
import type { Db } from '../db/pool.js';
import { AppError, unauthorized } from '../lib/errors.js';
import { safeEqual, sha256Hex } from './crypto.js';

export const SESSION_COOKIE = 'forge_session';
export const API_KEY_SCOPES = [
  'projects:read',
  'projects:write',
  'jobs:read',
  'jobs:write',
  'assets:read',
  'assets:write',
] as const;
export type Scope = (typeof API_KEY_SCOPES)[number];

export interface Principal {
  userId: string;
  role: 'user' | 'admin';
  via: 'session' | 'api_key';
  /** null means full access (interactive session). */
  scopes: Scope[] | null;
}

declare module 'fastify' {
  interface FastifyRequest {
    principal?: Principal;
  }
}

const MUTATING = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);
export const CSRF_HEADER = 'x-forge-client';

/**
 * Resolves the caller from an `Authorization: Bearer fk_...` API key or the session cookie.
 * Cookie-authenticated mutations must carry the custom CSRF header, which cross-site forms cannot set.
 */
export async function resolvePrincipal(db: Db, req: FastifyRequest): Promise<Principal | null> {
  const auth = req.headers.authorization;
  if (auth?.startsWith('Bearer ')) {
    const key = auth.slice('Bearer '.length).trim();
    const { rows } = await db.query<{
      id: string;
      user_id: string;
      scopes: Scope[];
      role: 'user' | 'admin';
    }>(
      `UPDATE api_keys k SET last_used_at = now() FROM users u
        WHERE k.key_hash = $1 AND k.revoked_at IS NULL AND u.id = k.user_id
        RETURNING k.id, k.user_id, k.scopes, u.role`,
      [sha256Hex(key)],
    );
    const row = rows[0];
    if (!row) throw unauthorized();
    return { userId: row.user_id, role: row.role, via: 'api_key', scopes: row.scopes };
  }
  const token = req.cookies[SESSION_COOKIE];
  if (!token) return null;
  const { rows } = await db.query<{ user_id: string; role: 'user' | 'admin' }>(
    `SELECT s.user_id, u.role FROM sessions s JOIN users u ON u.id = s.user_id
      WHERE s.token_hash = $1 AND s.expires_at > now()`,
    [sha256Hex(token)],
  );
  const row = rows[0];
  if (!row) return null;
  if (MUTATING.has(req.method) && req.headers[CSRF_HEADER] !== 'web') {
    throw new AppError(403, 'csrf_header_missing', `Missing ${CSRF_HEADER} header`);
  }
  return { userId: row.user_id, role: row.role, via: 'session', scopes: null };
}

export function requireAuth(req: FastifyRequest, scope?: Scope): Principal {
  const p = req.principal;
  if (!p) throw unauthorized();
  if (scope && p.scopes && !p.scopes.includes(scope)) {
    throw new AppError(403, 'insufficient_scope', `API key lacks scope ${scope}`);
  }
  return p;
}

export function setSessionCookie(reply: FastifyReply, config: Config, token: string): void {
  reply.setCookie(SESSION_COOKIE, token, {
    httpOnly: true,
    sameSite: 'strict',
    secure: config.COOKIE_SECURE,
    path: '/',
    maxAge: config.SESSION_TTL_HOURS * 3600,
  });
}

export function requireWorker(config: Config, req: FastifyRequest): void {
  const auth = req.headers.authorization ?? '';
  const token = auth.startsWith('Bearer ') ? auth.slice(7) : '';
  if (!token || !safeEqual(token, config.WORKER_TOKEN)) throw unauthorized();
}
