# Intégration Orqea (contrat neutre)

Le dépôt Orqea n'est pas accessible depuis cet environnement : ce document définit un contrat
neutre, sans hypothèse sur le code interne d'Orqea. Forge n'importe rien d'Orqea et ne partage
pas sa base ; l'intégration se désactive en révoquant la clé API.

Principe : **Orqea décide et orchestre, Forge exécute.**

## Disponible aujourd'hui

| Besoin                   | Mécanisme                                                                                                                              |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| Authentification machine | Clé API `fk_…` à scopes minimaux (ex. `projects:write jobs:write jobs:read assets:read assets:write`).                                 |
| Rattachement à une carte | `externalRef` (≤ 200 car.) sur projets et jobs, recopié sur les assets produits.                                                       |
| Pas de double génération | `Idempotency-Key` sur `POST /v1/jobs` : même clé + même requête → même job, sans second débit ; même clé + requête différente → `409`. |
| Reprise                  | `GET /v1/jobs/:id` et `/events` après coupure ; les jobs sont durables.                                                                |
| Récupération du fichier  | `GET /v1/assets/:id/content` avec la clé API (`assets:read`).                                                                          |

## Planifié

- **Webhooks signés** pour `job.succeeded`, `job.failed`, `job.cancelled` :
  en-têtes `Forge-Signature: t=<unix>,v1=<hex HMAC-SHA256(secret, t + "." + body)>` et
  `Forge-Event-Id` ; le récepteur rejette un horodatage de plus de 5 min et un `Forge-Event-Id`
  déjà vu (anti-rejeu). Envoi au moins une fois, avec retries exponentiels.
- **URLs de téléchargement temporaires** signées (expiration courte) pour éviter de transmettre
  la clé API à des tiers.

Hypothèse documentée : Orqea sait stocker un identifiant de job Forge sur sa carte et appeler
une API HTTPS authentifiée par bearer token. À confirmer quand le dépôt Orqea sera accessible.
