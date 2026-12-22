import type { JobDto } from '@forge/shared';

export type Tone = 'neutral' | 'active' | 'success' | 'danger';

/**
 * Human-readable job state. Workers report coarse stages, not percentages, so the UI never
 * shows a fabricated progress figure.
 */
export function describeJob(
  job: Pick<JobDto, 'status' | 'stage' | 'cancelRequested' | 'attempts' | 'error'>,
): {
  label: string;
  tone: Tone;
  hint: string | null;
} {
  switch (job.status) {
    case 'queued':
      return {
        label: job.attempts > 0 ? 'En attente (nouvelle tentative)' : 'En attente',
        tone: 'neutral',
        hint: job.attempts > 0 && job.error ? `Tentative précédente : ${job.error.message}` : null,
      };
    case 'running': {
      if (job.cancelRequested) return { label: 'Annulation en cours', tone: 'active', hint: null };
      const stage = {
        preparing: 'Préparation',
        processing: 'En cours',
        uploading: 'Envoi du résultat',
        finalizing: 'Finalisation',
      };
      return { label: job.stage ? stage[job.stage] : 'En cours', tone: 'active', hint: null };
    }
    case 'succeeded':
      return { label: 'Terminé', tone: 'success', hint: null };
    case 'cancelled':
      return { label: 'Annulé', tone: 'neutral', hint: null };
    case 'failed':
      return {
        label: 'Échec',
        tone: 'danger',
        hint: job.error ? adviceFor(job.error.code, job.error.message) : null,
      };
  }
}

function adviceFor(code: string, message: string): string {
  switch (code) {
    case 'invalid_input':
      return `Entrée refusée : ${message.replace(/\.$/, '')}. Essayez un autre fichier source ou d’autres réglages.`;
    case 'timeout':
      return 'Le traitement a dépassé sa durée maximale. Essayez une source plus petite ou une durée plus courte.';
    case 'lease_expired':
    case 'worker_error':
      return `Le worker a rencontré un problème après plusieurs tentatives. Réessayez plus tard. Détail : ${message}`;
    case 'no_output':
      return 'Le modèle n’a produit aucun fichier. Changez de graine ou de réglages, puis relancez.';
    default:
      return `${message.replace(/\.$/, '')}. Relancez avec une autre graine ou d’autres réglages.`;
  }
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} o`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1).replace('.', ',')} Ko`;
  return `${(n / 1024 / 1024).toFixed(1).replace('.', ',')} Mo`;
}
