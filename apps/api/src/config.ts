import { z } from 'zod';

/**
 * Environment configuration. Every variable is required and validated at startup:
 * there is intentionally no silent fallback. Missing or malformed values abort the process.
 */
const bool = z.enum(['true', 'false']).transform((v) => v === 'true');
const int = (min: number, max: number) => z.coerce.number().int().min(min).max(max);

const schema = z.object({
  NODE_ENV: z.enum(['development', 'test', 'production']),
  LOG_LEVEL: z.enum(['fatal', 'error', 'warn', 'info', 'debug', 'trace', 'silent']),
  API_HOST: z.string().min(1),
  API_PORT: int(1, 65535),
  DATABASE_URL: z.string().url(),
  STORAGE_DRIVER: z.literal('local'),
  STORAGE_LOCAL_DIR: z.string().min(1),
  CORS_ORIGINS: z
    .string()
    .transform((s) =>
      s
        .split(',')
        .map((o) => o.trim())
        .filter(Boolean),
    )
    .pipe(z.array(z.string().url()).min(1)),
  ALLOW_REGISTRATION: bool,
  SESSION_TTL_HOURS: int(1, 24 * 30),
  COOKIE_SECURE: bool,
  WORKER_TOKEN: z.string().min(32, 'WORKER_TOKEN must be at least 32 characters'),
  JOB_LEASE_SECONDS: int(10, 3600),
  JOB_MAX_ATTEMPTS: int(1, 10),
  JOB_REAPER_INTERVAL_SECONDS: int(1, 600),
  UPLOAD_MAX_BYTES: int(1024, 200 * 1024 * 1024),
  OUTPUT_MAX_BYTES: int(1024, 1024 * 1024 * 1024),
  UPLOAD_MAX_PIXELS: int(1, 100_000_000),
  QUOTA_DAILY_UNITS: int(0, 1_000_000),
  QUOTA_MAX_ACTIVE_JOBS: int(1, 1000),
  RATE_LIMIT_PER_MINUTE: int(1, 100_000),
  AUTH_RATE_LIMIT_PER_MINUTE: int(1, 100_000),
  SPENDING_KILL_SWITCH: bool,
});

export type Config = z.infer<typeof schema>;

export class ConfigError extends Error {}

export function loadConfig(env: NodeJS.ProcessEnv = process.env): Config {
  const parsed = schema.safeParse(env);
  if (!parsed.success) {
    const lines = parsed.error.issues.map((i) => `  - ${i.path.join('.')}: ${i.message}`);
    throw new ConfigError(`Invalid environment configuration:\n${lines.join('\n')}`);
  }
  if (parsed.data.NODE_ENV === 'production' && !parsed.data.COOKIE_SECURE) {
    throw new ConfigError('COOKIE_SECURE must be true in production');
  }
  return parsed.data;
}
