import type { JobDto } from '@forge/shared';
import { useCallback, useRef, useState } from 'react';
import { api, type JobRequest } from '../api.js';

/**
 * Sends jobs with one key per intended submission: repeating a request whose answer was lost
 * returns the original job, while any change of settings is a new intention with a new key.
 */
export function useSubmitJob() {
  const pending = useRef<{ body: string; key: string } | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = useCallback(async (request: JobRequest): Promise<JobDto> => {
    const body = JSON.stringify(request);
    if (pending.current?.body !== body) pending.current = { body, key: crypto.randomUUID() };
    setBusy(true);
    try {
      const job = await api.createJob(request, pending.current.key);
      pending.current = null;
      return job;
    } finally {
      setBusy(false);
    }
  }, []);

  return { submit, busy };
}
