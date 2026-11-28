# Sécurité

## Signaler une vulnérabilité

N'ouvrez pas d'issue publique. Contactez en privé le mainteneur du dépôt (fonction « Report a
vulnerability » de GitHub si activée). Indiquez la version, les étapes de reproduction et
l'impact. Accusé de réception visé : 72 h.

## Mesures en place (vérifiées par des tests)

| Exigence                 | Mise en œuvre                                                                                                                                                                                                                                 |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Authentification serveur | Sessions par cookie `httpOnly`, `SameSite=Strict`, `Secure` obligatoire en production ; jeton stocké haché (SHA-256).                                                                                                                         |
| Mots de passe            | scrypt (N=16384, r=8, p=1), comparaison à temps constant, coût équivalent pour les e-mails inconnus.                                                                                                                                          |
| CSRF                     | Toute mutation authentifiée par cookie exige l'en-tête `x-forge-client: web` (non envoyable par un formulaire cross-site) en plus de `SameSite=Strict`.                                                                                       |
| Clés API                 | `fk_…` affichée une seule fois, stockée hachée, scopes minimaux, révocables ; une clé ne peut pas créer de clé.                                                                                                                               |
| Isolation                | Chaque requête filtre par `owner_id` ; une ressource d'un autre utilisateur répond **404** (pas de fuite d'existence).                                                                                                                        |
| Fichiers non fiables     | Taille bornée, type déterminé par magic bytes (le type client est ignoré), nombre de pixels borné, nom de fichier assaini, clés de stockage générées serveur, garde anti-traversée dans `LocalStorage`. Les fichiers ne sont jamais exécutés. |
| Service des fichiers     | `X-Content-Type-Options: nosniff`, `Content-Security-Policy: default-src 'none'; sandbox`, `Content-Disposition` encodé.                                                                                                                      |
| Workers                  | Protocole interne séparé, jeton `WORKER_TOKEN` (≥ 32 car.) comparé à temps constant ; non exposé par le nginx public ; un worker n'agit que sur les jobs dont il détient le lease.                                                            |
| Décompression            | `Image.MAX_IMAGE_PIXELS` borné côté worker ; worker exécuté en utilisateur non-root dans Docker.                                                                                                                                              |
| Limites                  | Rate limit global par IP, limite renforcée sur login/inscription, quotas par utilisateur, jobs actifs bornés.                                                                                                                                 |
| Dépenses                 | `SPENDING_KILL_SWITCH=true` refuse toute soumission vers un modèle IA/GPU.                                                                                                                                                                    |
| CORS                     | Liste d'origines explicite, obligatoire.                                                                                                                                                                                                      |
| Erreurs                  | Codes stables ; les 500 ne renvoient qu'un identifiant de requête.                                                                                                                                                                            |
| Journalisation           | `audit_log` : inscription, connexions (réussies et échouées), clés API, projets, uploads, jobs. Secrets masqués dans les logs.                                                                                                                |
| Configuration            | Aucune valeur par défaut silencieuse ; aucun secret commité (`.env` ignoré).                                                                                                                                                                  |
| Dépendances              | `pnpm audit --prod --audit-level high` en CI (0 vulnérabilité connue au dernier audit).                                                                                                                                                       |

## Limites connues

- Les fichiers soft-deleted restent dans le stockage tant que la purge (planifiée) n'existe pas.
- Pas encore de rotation automatique du `WORKER_TOKEN` ni de jetons par worker.
- Le rate limit est en mémoire (une seule instance API). Plusieurs instances nécessiteront un
  stockage partagé pour le compteur.
- Pas de vérification d'e-mail ni de réinitialisation de mot de passe.
- Les outils de conversion lourds (Blender, etc.) devront tourner dans un conteneur isolé sans
  réseau ; non applicable tant qu'ils ne sont pas intégrés.
