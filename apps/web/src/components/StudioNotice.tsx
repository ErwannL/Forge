import type { ModelDto } from '@forge/shared';
import type { StudioInfo } from '../lib/studios.js';
import { Icon } from './icons.js';

interface Props {
  studio: StudioInfo;
  usable: ModelDto[];
  planned: ModelDto[];
  selected: ModelDto | undefined;
  /** True once the API has refused an AI job because paid inference is switched off. */
  spendingBlocked: boolean;
}

/** Explains why a studio cannot (or may not) produce anything, and what would change that. */
export function StudioNotice({ studio, usable, planned, selected, spendingBlocked }: Props) {
  if (usable.length === 0) {
    return (
      <div className="notice">
        <Icon name="info" />
        <div>
          <p className="notice-title">Aucun modèle utilisable pour {studio.noun}</p>
          <p>
            {planned.length > 0
              ? 'Les modèles prévus sont listés ci-dessous. Ils ne sont pas encore intégrés : rien ne peut être lancé pour l’instant.'
              : 'Le catalogue de ce serveur n’en propose pas encore. Les autres studios restent disponibles.'}
          </p>
        </div>
      </div>
    );
  }
  if (selected?.kind !== 'ai') return null;
  const alternative = usable.find((m) => m.kind === 'algorithmic');
  if (!spendingBlocked) {
    return (
      <div className="notice quiet">
        <Icon name="info" />
        <p>
          Ce modèle d’IA demande l’accord du serveur pour les traitements payants, puis un worker
          équipé. Sans worker, la demande reste en attente et vous pourrez l’annuler.
        </p>
      </div>
    );
  }
  return (
    <div className="notice warn" role="alert">
      <Icon name="alert" />
      <div>
        <p className="notice-title">L’IA est désactivée sur ce serveur</p>
        <p>
          Votre demande n’a pas été lancée et rien n’a été débité. Pour activer ce modèle, la
          personne qui gère Forge doit&nbsp;:
        </p>
        <ol>
          <li>
            autoriser les traitements payants, avec <code>SPENDING_KILL_SWITCH=false</code> dans la
            configuration de l’API&nbsp;;
          </li>
          <li>
            démarrer un worker qui annonce <code>{selected.id}</code>, avec les poids du modèle et
            le matériel qu’il demande.
          </li>
        </ol>
        <p>
          {alternative
            ? `En attendant, « ${alternative.name} » fonctionne sans IA.`
            : 'Vos réglages sont conservés : vous pourrez relancer dès que ce sera fait.'}
        </p>
      </div>
    </div>
  );
}
