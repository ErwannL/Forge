import type { ModelDto } from '@forge/shared';

/** States plainly what a model is: never let an algorithm pass for AI, or a plan for a feature. */
export function Badges({ model }: { model: ModelDto }) {
  return (
    <span className="badges">
      {model.kind === 'ai' ? (
        <span className="tag ai" title="Modèle d’apprentissage automatique">
          IA
        </span>
      ) : (
        <span className="tag" title="Algorithme déterministe, sans modèle d’IA">
          non-IA
        </span>
      )}
      {model.availability === 'experimental' && (
        <span className="tag warn" title="Résultats ou disponibilité non garantis">
          expérimental
        </span>
      )}
      {model.availability === 'planned' && <span className="tag">planifié</span>}
    </span>
  );
}
