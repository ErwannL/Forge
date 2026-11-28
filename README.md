# Forge

Forge est une plateforme de création d'assets 2D/3D. Elle reçoit une demande (une image de
référence et des paramètres), l'exécute de façon asynchrone sur des workers interchangeables,
puis stocke, versionne et sert le résultat. Elle fonctionne seule ; l'intégration avec Orqea est
facultative (voir [docs/integration-orqea.md](docs/integration-orqea.md)).

## État réel (MVP)

| Capacité                                                                              | État                                                             |
| ------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| Comptes, sessions, clés API à scopes                                                  | ✅ disponible                                                    |
| Projets, import d'images (type vérifié côté serveur), bibliothèque d'assets           | ✅ disponible                                                    |
| Jobs asynchrones : file PostgreSQL, leases, heartbeats, retries, annulation, reaper   | ✅ disponible                                                    |
| Idempotence (`Idempotency-Key`), quotas journaliers, ledger d'usage sans double débit | ✅ disponible                                                    |
| Worker Python + provider **`forge/pixelate`** (image → sprite pixel art)              | ✅ disponible — **algorithmique, ce n'est pas de l'IA**          |
| Interface web : projets, import, génération, suivi, aperçu, téléchargement            | ✅ disponible                                                    |
| OpenAPI (`/docs`)                                                                     | ✅ disponible                                                    |
| Modèles IA (TripoSR, Stable Fast 3D…)                                                 | 🗓️ planifiés — listés dans le catalogue, refusés à la soumission |
| Stockage S3, webhooks signés, workers GPU loués, viewer 3D                            | 🗓️ planifiés ([ROADMAP.md](ROADMAP.md))                          |

**Aucune génération IA n'est faite aujourd'hui.** L'environnement de développement n'a ni GPU ni
accès à HuggingFace ; le seul provider exécutable est un traitement d'image déterministe,
présenté comme tel dans l'API (`kind: "algorithmic"`) et dans l'interface (badge « non-IA »).

## Prérequis

- Node.js ≥ 20.11 (testé avec 22) et pnpm 10 (`corepack enable`)
- PostgreSQL ≥ 14 (testé avec 16)
- Python ≥ 3.11 pour le worker (testé avec 3.13)

## Démarrage local

```bash
pnpm install
```

```bash
cp .env.example .env   # puis remplacer chaque CHANGE_ME (ex. WORKER_TOKEN: openssl rand -hex 32)
```

Créer la base référencée par `DATABASE_URL`, puis :

```bash
pnpm --filter @forge/shared build && pnpm migrate
```

```bash
pnpm dev:api           # API sur http://127.0.0.1:3000 (OpenAPI: /docs)
```

```bash
pnpm dev:web           # interface sur http://localhost:5173 (proxy /v1 → API)
```

```bash
cd workers/python && python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
```

```bash
cd workers/python && set -a && . ../../.env && set +a && .venv/bin/python -m forge_worker
```

Toutes les variables sont **obligatoires** et validées au démarrage : l'API et le worker refusent
de démarrer avec un message listant chaque variable manquante ou invalide.

### Docker (composants non-GPU)

`docker-compose.yml` décrit postgres + api + worker CPU + web (nginx, port 8080). Ajouter
`POSTGRES_PASSWORD` dans `.env`, puis `docker compose up --build`. ⚠️ Ces images n'ont **pas
encore été construites** : l'environnement de développement initial n'avait pas de démon Docker.

## Vérifications

```bash
pnpm lint && pnpm typecheck && pnpm format:check
```

```bash
TEST_DATABASE_URL=postgres://forge:…@localhost:5432/forge_test pnpm test
```

```bash
cd workers/python && .venv/bin/ruff check . && .venv/bin/mypy && .venv/bin/pytest -q
```

Les tests de l'API sont des tests d'intégration sur un vrai PostgreSQL : la base de test est
**entièrement réinitialisée** (`DROP SCHEMA public`) — ne pointez jamais `TEST_DATABASE_URL`
vers une base contenant des données.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — composants, flux, décisions
- [ROADMAP.md](ROADMAP.md) — étapes et critères d'acceptation
- [SECURITY.md](SECURITY.md) — règles et signalement
- [docs/api.md](docs/api.md) — API publique v1
- [docs/worker-protocol.md](docs/worker-protocol.md) — protocole interne des workers
- [docs/models.md](docs/models.md) — modèles étudiés, licences vérifiées
- [docs/storage.md](docs/storage.md) — stockage et rétention
- [docs/integration-orqea.md](docs/integration-orqea.md) — contrat d'intégration (planifié)
- [docs/adr/](docs/adr) — décisions d'architecture
- [PROMPT.md](PROMPT.md) — cahier des charges d'origine
