# Architecture

Monolithe modulaire + workers séparés. Pas de microservices : un seul service API, une seule base,
et des workers qui ne parlent qu'à l'API.

```
 navigateur ──cookie──▶ ┌──────────────┐        ┌────────────┐
 client API ──fk_ key─▶ │ API (Fastify) │──SQL──▶│ PostgreSQL │  users, projects, assets (métadonnées),
                        │  + reaper     │        └────────────┘  jobs (= la file), job_events, usage_ledger
                        └──────┬───────┘
                               │ Storage (local FS ; S3 planifié) — originaux, résultats
                               │
              HTTP interne + WORKER_TOKEN (/internal/v1/worker)
                               │
                  ┌────────────┴────────────┐
                  │ worker Python (CPU)      │  providers: forge/pixelate
                  │ worker GPU loué (futur)  │  providers: modèles IA
                  └──────────────────────────┘
```

## Composants

| Dossier           | Rôle                                                                                              |
| ----------------- | ------------------------------------------------------------------------------------------------- |
| `packages/shared` | Contrats partagés TS : états et transitions de jobs, codes d'erreur, DTO.                         |
| `apps/api`        | API HTTP v1, authentification, validation (zod), file de jobs, quotas, stockage, reaper, OpenAPI. |
| `apps/web`        | SPA React (Vite) : projets, import, génération, suivi, aperçu, téléchargement.                    |
| `workers/python`  | Boucle claim → exécution → upload → complete ; adaptateurs de modèles (`providers/`).             |

## Flux d'une génération

1. `POST /v1/projects/:id/assets` — le fichier est lu, son type réel détecté par magic bytes,
   ses dimensions bornées, puis stocké sous une clé générée par le serveur.
2. `POST /v1/jobs` (+ `Idempotency-Key` facultatif) — dans **une transaction** verrouillée par
   utilisateur : contrôle d'accès au projet et aux entrées, validation des paramètres par le
   schéma du modèle, quotas, insertion du job `queued`, débit dans `usage_ledger`. Réponse `202`.
3. Le worker appelle `claim` : `SELECT … FOR UPDATE SKIP LOCKED` sur les jobs `queued` des
   modèles qu'il sait exécuter → `running` avec un lease.
4. Le worker télécharge l'entrée, exécute le provider, envoie des heartbeats (prolongent le
   lease, remontent l'étape, et signalent une demande d'annulation).
5. Le worker uploade le résultat (revalidé par l'API comme toute entrée) puis appelle `complete`.
6. Le client suit l'état par polling (`GET /v1/projects/:id/jobs`), puis prévisualise et
   télécharge via `GET /v1/assets/:id/content`.

## Cycle de vie d'un job

```
queued ──claim──▶ running ──complete──▶ succeeded
  │                 ├──fail (définitif)──────────▶ failed      (remboursé)
  │                 ├──fail retryable / lease expiré, essais restants──▶ queued
  │                 └──annulation acquittée / reaper──▶ cancelled (remboursé)
  └──annulation──▶ cancelled (remboursé)
```

- Toutes les transitions passent par `jobs/transitions.ts` : table des transitions autorisées
  (`packages/shared/src/jobs.ts`), `UPDATE … WHERE status = <attendu>` (pas de double gagnant)
  et journal append-only `job_events`.
- Le **reaper** (dans le process API) traite les leases expirés (re-file ou échec
  `lease_expired`), les dépassements de `timeout_seconds` (échec `timeout`) et les annulations
  dont le worker a disparu.
- Les sorties d'une tentative non réussie sont retirées (soft delete) : seules les sorties d'un
  job `succeeded` sont visibles.
- La progression affichée est une **étape** déclarée par le worker (`preparing`, `processing`,
  `uploading`, `finalizing`), jamais un pourcentage inventé.

## Décisions principales

- [ADR 0001](docs/adr/0001-stack.md) — TypeScript (API/web) + Python (workers IA).
- [ADR 0002](docs/adr/0002-postgres-queue.md) — la file de jobs est PostgreSQL, pas Redis.
- [ADR 0003](docs/adr/0003-http-worker-protocol.md) — les workers passent par l'API, sans accès BD/stockage.
- [ADR 0004](docs/adr/0004-mvp-workflow.md) — choix du premier workflow vertical.

## Observabilité

- Logs JSON structurés (pino côté API, formatter JSON côté worker) ; `authorization`, `cookie`
  et `set-cookie` sont masqués. Chaque réponse 500 porte un identifiant de requête corrélable.
- `job_events` donne la chronologie exacte de chaque job ; `usage_ledger` et `audit_log` sont
  auditables. Les métriques par job (durée) sont transmises au `complete`.
- Planifié : métriques Prometheus, suivi d'erreurs, coût GPU réel par job (voir ROADMAP).
