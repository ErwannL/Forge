# Protocole interne des workers

Base : `/internal/v1/worker`. Authentification : `Authorization: Bearer <WORKER_TOKEN>`.
Ces routes ne figurent pas dans l'OpenAPI public et ne doivent pas être exposées publiquement
(le nginx fourni renvoie 404 sur `/internal/`). Un `workerId` (`[A-Za-z0-9._:-]{1,100}`)
accompagne chaque appel ; seules les opérations du worker qui détient le lease sont acceptées.

| Méthode | Chemin                                | Corps / query                                                                   | Réponse                                                                                                                           |
| ------- | ------------------------------------- | ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| POST    | `/claim`                              | `{workerId, models: string[]}`                                                  | `204` si rien, sinon `{id, modelId, modelVersion, params, inputAssetIds, attempt, timeoutSeconds, leaseSeconds, outputMimeTypes}` |
| POST    | `/jobs/:id/heartbeat`                 | `{workerId, stage: "preparing"\|"processing"\|"uploading"\|"finalizing"\|null}` | `{cancelRequested: boolean}` — prolonge le lease                                                                                  |
| GET     | `/jobs/:id/inputs/:assetId?workerId=` | —                                                                               | octets de l'entrée                                                                                                                |
| POST    | `/jobs/:id/outputs?workerId=`         | multipart, champ `file`                                                         | `201 {id}` — revalidé comme un upload utilisateur                                                                                 |
| POST    | `/jobs/:id/complete`                  | `{workerId, metrics?}`                                                          | `{status: "succeeded"}` ; `409 no_output` sans sortie                                                                             |
| POST    | `/jobs/:id/fail`                      | `{workerId, error: {code, message, retryable}}`                                 | `{status: "queued"\|"failed"}`                                                                                                    |
| POST    | `/jobs/:id/cancelled`                 | `{workerId}`                                                                    | `{status: "cancelled"}` — acquitte une demande d'annulation                                                                       |

Codes d'erreur : `invalid_input`, `model_error`, `timeout`, `lease_expired`, `worker_error`,
`no_output`, `internal`. `retryable: true` re-file le job tant que `attempts < max_attempts`.

`409 lease_lost` signifie que le job a été repris par le reaper, annulé ou finalisé : le worker
doit abandonner sans rien signaler de plus.

Règles pour un worker :

- heartbeat toutes les `leaseSeconds / 3` secondes ;
- appeler `ctx.check()` entre les étapes pour respecter annulation et timeout ;
- travailler dans un répertoire temporaire supprimé à la fin du job ;
- ne jamais journaliser le jeton.
