import type { Config } from '../config.js';
import type { Db } from '../db/pool.js';
import type { WorkerService } from '../jobs/workerService.js';
import type { Storage } from '../storage/storage.js';

export type AuditFn = (
  userId: string | null,
  action: string,
  target: string | null,
  ip: string,
) => Promise<void>;

export interface AppDeps {
  db: Db;
  config: Config;
  storage: Storage;
  workers: WorkerService;
  audit: AuditFn;
}
