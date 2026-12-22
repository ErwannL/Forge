import { ApiError } from '../api.js';

/** API messages are written in English for integrators; people get French and a way out. */
const BY_CODE: Record<string, string> = {
  spending_disabled:
    'Les modèles d’IA sont désactivés sur ce serveur : la demande n’a pas été lancée et rien n’a été débité.',
  model_unavailable: 'Ce modèle est planifié et ne peut pas encore être utilisé.',
  unknown_model: 'Ce modèle n’existe plus dans le catalogue. Rechargez la page.',
  invalid_params: 'Le serveur a refusé ces réglages. Réinitialisez-les, puis relancez.',
  invalid_inputs: 'Le nombre de fichiers sources ne convient pas à ce modèle.',
  unsupported_input: 'Ce modèle n’accepte pas ce format de fichier source.',
  too_many_active_jobs:
    'Trop de générations en parallèle. Attendez la fin de l’une d’elles ou annulez-la.',
  quota_exceeded: 'Votre quota du jour est épuisé. Il se renouvelle à minuit (UTC).',
  idempotency_key_reused:
    'Cette demande a déjà été envoyée avec d’autres réglages. Relancez-la une fois.',
  file_too_large: 'Ce fichier est trop lourd pour être importé.',
  unsupported_file: 'Ce fichier est illisible ou d’un format non pris en charge.',
  empty_file: 'Ce fichier est vide.',
  not_found: 'Élément introuvable : il a peut-être été supprimé.',
  job_finished: 'Cette génération est déjà terminée.',
  unauthorized: 'Votre session a expiré. Rechargez la page pour vous reconnecter.',
  invalid_credentials: 'Adresse e-mail ou mot de passe incorrect.',
  email_taken: 'Un compte existe déjà avec cette adresse. Connectez-vous.',
  registration_closed: 'Les inscriptions sont fermées sur ce serveur.',
};

export function describeError(err: unknown): string {
  if (!(err instanceof ApiError)) return 'Une erreur inattendue est survenue. Réessayez.';
  const known = BY_CODE[err.code];
  if (known) return known;
  if (err.status === 413) return 'Ce fichier est trop lourd pour être importé.';
  if (err.status === 429) return 'Trop de requêtes en peu de temps. Patientez une minute.';
  return err.message;
}

export const isSpendingDisabled = (err: unknown): boolean =>
  err instanceof ApiError && err.code === 'spending_disabled';
