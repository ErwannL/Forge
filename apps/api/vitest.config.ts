import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    // Integration tests share one PostgreSQL database and reset it per file.
    fileParallelism: false,
    testTimeout: 20_000,
    hookTimeout: 30_000,
    coverage: { include: ['src/**'], exclude: ['src/server.ts', 'src/db/migrateCli.ts'] },
  },
});
