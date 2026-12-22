import type { ModelDto } from '@forge/shared';
import { countNoun, promptHint, promptParam } from '../lib/inputs.js';
import type { StudioInfo } from '../lib/studios.js';
import { StudioIcon } from './icons.js';

function hint(model: ModelDto): string {
  if (model.minInputs > 0) {
    return `Ajoutez ${countNoun(model, model.minInputs)}, puis lancez « ${model.name} ».`;
  }
  if (promptParam(model)) return `${promptHint(model)}, puis générez.`;
  return 'Aucun fichier à fournir : choisissez un style ou gardez les réglages, puis générez.';
}

export function EmptyStage({ studio, model }: { studio: StudioInfo; model: ModelDto | undefined }) {
  return (
    <div className="stage empty-stage">
      <div className="well">
        <div className="outcome">
          <StudioIcon studio={studio.id} />
          <p className="outcome-title">
            {model
              ? 'Votre premier résultat s’affichera ici'
              : `Rien à créer dans ce studio pour l’instant`}
          </p>
          {model && <p className="muted">{hint(model)}</p>}
        </div>
      </div>
    </div>
  );
}
