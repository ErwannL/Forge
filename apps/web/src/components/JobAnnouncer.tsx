import { isTerminal, type JobDto, type JobStatus, type ModelDto } from '@forge/shared';
import { useEffect, useRef, useState } from 'react';
import { describeJob } from '../status.js';

/** Tells screen readers when a generation ends, without reading the whole history again. */
export function JobAnnouncer({ jobs, models }: { jobs: JobDto[]; models: ModelDto[] }) {
  const seen = useRef<Map<string, JobStatus> | null>(null);
  const [message, setMessage] = useState('');
  useEffect(() => {
    const before = seen.current;
    seen.current = new Map(jobs.map((j) => [j.id, j.status]));
    const ended = jobs.find((j) => {
      const old = before?.get(j.id);
      return old !== undefined && old !== j.status && isTerminal(j.status);
    });
    if (!ended) return;
    const name = models.find((m) => m.id === ended.modelId)?.name ?? ended.modelId;
    setMessage(`${name} : ${describeJob(ended).label.toLowerCase()}`);
  }, [jobs, models]);
  return (
    <p className="sr-only" role="status">
      {message}
    </p>
  );
}
