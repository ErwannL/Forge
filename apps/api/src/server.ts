import { buildApp } from './app.js';
import { loadConfig } from './config.js';
import { migrate } from './db/migrate.js';
import { createPool } from './db/pool.js';
import { LocalStorage } from './storage/localStorage.js';

const config = loadConfig();
const db = createPool(config.DATABASE_URL);
await migrate(db);
const app = await buildApp(config, db, new LocalStorage(config.STORAGE_LOCAL_DIR));

// The reaper recovers jobs whose worker vanished or exceeded their time limit.
const reaper = setInterval(() => {
  app.deps.workers
    .reap()
    .then((n) => n > 0 && app.log.warn({ recovered: n }, 'reaper recovered stuck jobs'))
    .catch((err: unknown) => app.log.error({ err }, 'reaper failed'));
}, config.JOB_REAPER_INTERVAL_SECONDS * 1000);

async function shutdown(signal: string): Promise<void> {
  app.log.info({ signal }, 'shutting down');
  clearInterval(reaper);
  await app.close();
  await db.end();
}
process.once('SIGINT', () => void shutdown('SIGINT'));
process.once('SIGTERM', () => void shutdown('SIGTERM'));

await app.listen({ host: config.API_HOST, port: config.API_PORT });
