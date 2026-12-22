# API publique v1

La référence complète (schémas générés depuis la validation zod) est servie par l'API :
`GET /docs` (interface) et `GET /docs/json` (OpenAPI 3).

## Authentification

- **Session** : `POST /v1/auth/register` ou `/v1/auth/login` pose un cookie `forge_session`
  (httpOnly). Les mutations doivent porter `x-forge-client: web`.
- **Clé API** : créée depuis une session via `POST /v1/api-keys {name, scopes}`, envoyée en
  `Authorization: Bearer fk_…`. Scopes : `projects:read|write`, `jobs:read|write`,
  `assets:read|write`.

## Ressources

| Méthode          | Chemin                                | Notes                                                                                                |
| ---------------- | ------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| GET/POST         | `/v1/projects`                        | pagination `?limit=&cursor=`                                                                         |
| GET/PATCH/DELETE | `/v1/projects/:id`                    | DELETE refusé (`409 project_busy`) si des jobs sont actifs                                           |
| POST             | `/v1/projects/:id/assets`             | multipart `file` ; PNG, JPEG, WEBP, GIF, WAV, MP3, OGG, GLB                                          |
| GET              | `/v1/projects/:id/assets`             | `?kind=input\|output`                                                                                |
| GET/DELETE       | `/v1/assets/:id`                      |                                                                                                      |
| GET              | `/v1/assets/:id/content`              | `?download=1` pour `Content-Disposition: attachment`                                                 |
| GET              | `/v1/models`                          | catalogue : `availability` = `available` / `experimental` / `planned`, `kind` = `algorithmic` / `ai` |
| POST             | `/v1/jobs`                            | `202` à la création, `200` si rejoué via `Idempotency-Key`                                           |
| GET              | `/v1/projects/:id/jobs`               | `?status=`                                                                                           |
| GET              | `/v1/jobs/:id`, `/v1/jobs/:id/events` | état et historique des transitions                                                                   |
| POST             | `/v1/jobs/:id/cancel`                 | immédiat si `queued`, coopératif si `running`                                                        |
| GET              | `/v1/usage`                           | consommation du jour et limites                                                                      |

## Exemple

```bash
curl -X POST http://localhost:3000/v1/jobs \
  -H "Authorization: Bearer $FORGE_KEY" -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: card-123-v1' \
  -d '{"projectId":"…","modelId":"forge/pixelate","params":{"spriteSize":64},"inputAssetIds":["…"]}'
```

Le nombre d'entrées accepté dépend du modèle (`minInputs`, `maxInputs` dans `/v1/models`) :
`forge/music` n'en prend aucune, `inputAssetIds` peut alors être omis. Un asset produit par un job peut
servir d'entrée au suivant.

## Erreurs

Format unique : `{"error": {"code": "…", "message": "…", "details": …}}`.
Codes notables : `validation_error` (400), `invalid_params` (400), `model_unavailable` (400),
`unauthorized` (401), `insufficient_scope` / `csrf_header_missing` (403), `not_found` (404),
`idempotency_key_reused` / `invalid_transition` (409), `file_too_large` (413),
`unsupported_file` (415), `quota_exceeded` / `too_many_active_jobs` / `rate_limited` (429),
`spending_disabled` (503), `internal` (500, avec identifiant de requête).
